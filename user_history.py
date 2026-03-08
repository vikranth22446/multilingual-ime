"""
User history and personalization for IME candidate ranking.

Combines two proven approaches from production IMEs:
  - RIME's exponential decay model (dee/commits/tick)
  - Mozc's LRU-based bigram fingerprinting (next_entries)

Features:
  - Tracks selection frequency per (reading, candidate) pair
  - Applies exponential decay so recent selections matter more
  - Records bigram chains (what word follows what)
  - Gradual warmup: user history influence grows from 0 to full
  - Persistence: save/load to JSON file
  - Privacy: clear history, incognito mode
"""

import hashlib
import json
import math
import os
import time

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


class UserHistoryEntry:
    """Single entry tracking usage of a (reading, candidate) pair."""
    __slots__ = ["commits", "dee", "tick", "last_access"]

    def __init__(self):
        self.commits = 0        # total times selected
        self.dee = 0.0          # decayed frequency (RIME-style)
        self.tick = 0           # monotonic counter at last update
        self.last_access = 0.0  # wall-clock timestamp

    def to_dict(self) -> dict:
        return {
            "commits": self.commits,
            "dee": self.dee,
            "tick": self.tick,
            "last_access": self.last_access,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "UserHistoryEntry":
        entry = cls()
        entry.commits = d.get("commits", 0)
        entry.dee = d.get("dee", 0.0)
        entry.tick = d.get("tick", 0)
        entry.last_access = d.get("last_access", 0.0)
        return entry


class UserHistory:
    """Manages user selection history with exponential decay and bigram tracking."""

    DECAY_HALF_LIFE = 200       # ticks until dee decays to ~37%
    MAX_ENTRIES = 10000         # max history entries (LRU eviction beyond this)
    WARMUP_THRESHOLD = 100      # total commits before user history reaches full weight
    MAX_BIGRAM_SUCCESSORS = 6   # max next-entries per bigram (Mozc uses 6)

    def __init__(self, history_file: str | None = None):
        self.entries: dict[str, UserHistoryEntry] = {}  # "reading\tcandidate" -> entry
        self.bigrams: dict[str, list[str]] = {}  # fingerprint(prev) -> [fingerprint(next), ...]
        self.global_tick = 0
        self.total_commits = 0
        self.incognito = False

        self._history_file = history_file or os.path.join(DATA_DIR, "user_history.json")
        self._load()

    def _make_key(self, reading: str, candidate: str) -> str:
        return f"{reading}\t{candidate}"

    def _fingerprint(self, text: str) -> str:
        return hashlib.md5(text.encode("utf-8")).hexdigest()[:8]

    # ─── Core API ───────────────────────────────────────────────────────

    def record_selection(self, reading: str, candidate: str,
                         prev_candidate: str | None = None):
        """Record that the user selected a candidate.

        Args:
            reading: the input text (romaji/pinyin/english)
            candidate: the selected candidate text
            prev_candidate: the previously committed candidate (for bigram)
        """
        if self.incognito:
            return

        self.global_tick += 1
        self.total_commits += 1
        key = self._make_key(reading, candidate)

        if key not in self.entries:
            self._evict_if_needed()
            self.entries[key] = UserHistoryEntry()

        entry = self.entries[key]

        # RIME-style exponential decay update
        if entry.tick > 0:
            decay = math.exp((entry.tick - self.global_tick) / self.DECAY_HALF_LIFE)
            entry.dee = 1.0 + entry.dee * decay
        else:
            entry.dee = 1.0

        entry.commits += 1
        entry.tick = self.global_tick
        entry.last_access = time.time()

        # Bigram tracking (Mozc-style)
        if prev_candidate:
            prev_fp = self._fingerprint(prev_candidate)
            curr_fp = self._fingerprint(candidate)

            if prev_fp not in self.bigrams:
                self.bigrams[prev_fp] = []

            successors = self.bigrams[prev_fp]
            # Move to end (most recent)
            if curr_fp in successors:
                successors.remove(curr_fp)
            successors.append(curr_fp)

            # Evict oldest if over limit
            if len(successors) > self.MAX_BIGRAM_SUCCESSORS:
                successors.pop(0)

    def get_user_score(self, reading: str, candidate: str) -> float:
        """Get the user-history-based score for a candidate.

        Returns a decayed frequency value (higher = more recently/frequently used).
        """
        key = self._make_key(reading, candidate)
        entry = self.entries.get(key)
        if entry is None:
            return 0.0

        # Decay dee to current tick
        decay = math.exp((entry.tick - self.global_tick) / self.DECAY_HALF_LIFE)
        return entry.dee * decay

    def get_bigram_boost(self, candidate: str, prev_candidate: str) -> float:
        """Get a boost score if this candidate commonly follows prev_candidate."""
        prev_fp = self._fingerprint(prev_candidate)
        curr_fp = self._fingerprint(candidate)

        successors = self.bigrams.get(prev_fp, [])
        if curr_fp in successors:
            # Higher boost for more recent position in the list
            pos = successors.index(curr_fp)
            recency = (pos + 1) / len(successors)
            return 2.0 * recency  # max boost of 2.0
        return 0.0

    def rank_candidates(self, reading: str, candidates: list[dict],
                        prev_candidate: str | None = None) -> list[dict]:
        """Re-rank candidates by blending corpus frequency with user history.

        Uses gradual warmup: user weight grows from 0 to 1 as history accumulates.
        """
        if not self.entries or self.total_commits == 0:
            return candidates  # no history yet, use corpus ranking

        user_weight = min(1.0, self.total_commits / self.WARMUP_THRESHOLD)

        scored = []
        for cand in candidates:
            corpus_score = math.log(cand.get("frequency", 1) + 1)
            user_score = self.get_user_score(reading, cand["text"])

            # Bigram boost from previous selection
            bigram_boost = 0.0
            if prev_candidate:
                bigram_boost = self.get_bigram_boost(cand["text"], prev_candidate)

            # Blend scores
            final = (1 - user_weight) * corpus_score + user_weight * (
                corpus_score + user_score * 3.0 + bigram_boost
            )
            scored.append((final, cand))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [c for _, c in scored]

    # ─── State management ──────────────────────────────────────────────

    def set_incognito(self, enabled: bool):
        """Enable/disable incognito mode (no history recording)."""
        self.incognito = enabled

    def clear(self):
        """Clear all user history."""
        self.entries.clear()
        self.bigrams.clear()
        self.global_tick = 0
        self.total_commits = 0
        self._save()

    def stats(self) -> dict:
        return {
            "entries": len(self.entries),
            "bigrams": len(self.bigrams),
            "total_commits": self.total_commits,
            "global_tick": self.global_tick,
            "incognito": self.incognito,
            "user_weight": min(1.0, self.total_commits / self.WARMUP_THRESHOLD),
        }

    # ─── Persistence ───────────────────────────────────────────────────

    def save(self):
        """Persist history to disk."""
        self._save()

    def _save(self):
        data = {
            "global_tick": self.global_tick,
            "total_commits": self.total_commits,
            "entries": {k: v.to_dict() for k, v in self.entries.items()},
            "bigrams": self.bigrams,
        }
        with open(self._history_file, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

    def _load(self):
        if not os.path.exists(self._history_file):
            return
        try:
            with open(self._history_file, encoding="utf-8") as f:
                data = json.load(f)
            self.global_tick = data.get("global_tick", 0)
            self.total_commits = data.get("total_commits", 0)
            self.entries = {
                k: UserHistoryEntry.from_dict(v)
                for k, v in data.get("entries", {}).items()
            }
            self.bigrams = data.get("bigrams", {})
        except (json.JSONDecodeError, KeyError):
            pass  # corrupted file, start fresh

    def _evict_if_needed(self):
        """Evict oldest entries if over MAX_ENTRIES (LRU eviction)."""
        if len(self.entries) <= self.MAX_ENTRIES:
            return
        # Sort by last_access, evict oldest
        sorted_keys = sorted(
            self.entries.keys(),
            key=lambda k: self.entries[k].last_access
        )
        to_remove = len(self.entries) - self.MAX_ENTRIES
        for key in sorted_keys[:to_remove]:
            del self.entries[key]
