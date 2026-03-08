"""
N-gram language model with stupid backoff smoothing.

Used for context-aware candidate ranking: given the previous word(s),
score how likely the next word is.

Architecture follows Mozc/libpinyin patterns:
  - Unigram: P(w) from corpus frequency
  - Bigram: P(w | w_prev) from co-occurrence counts
  - Smoothing: stupid backoff (alpha=0.4) — simple, effective at scale
"""

import json
import math
import os

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


class NgramModel:
    BACKOFF_ALPHA = 0.4  # stupid backoff discount factor

    def __init__(self):
        self.unigrams = {}       # word -> count
        self.bigrams = {}        # (w_prev, w) -> count
        self.bigram_context = {} # w_prev -> total_count (for normalization)
        self.total_unigram = 0

        self._load_data()

    def _load_data(self):
        """Load unigram and bigram data from files."""
        # Load bigrams
        bigram_path = os.path.join(DATA_DIR, "bigrams.json")
        if os.path.exists(bigram_path):
            with open(bigram_path, encoding="utf-8") as f:
                data = json.load(f)
            self.unigrams = data.get("unigrams", {})
            self.total_unigram = sum(self.unigrams.values())

            for key, count in data.get("bigrams", {}).items():
                # Keys stored as "w1\tw2"
                parts = key.split("\t")
                if len(parts) == 2:
                    self.bigrams[(parts[0], parts[1])] = count
                    self.bigram_context[parts[0]] = (
                        self.bigram_context.get(parts[0], 0) + count
                    )

    def unigram_score(self, word: str) -> float:
        """P(word) — unigram probability."""
        count = self.unigrams.get(word, 0)
        if count == 0 or self.total_unigram == 0:
            return 1e-10  # small non-zero for unseen words
        return count / self.total_unigram

    def bigram_score(self, word: str, prev_word: str) -> float:
        """Score(word | prev_word) using stupid backoff.

        If bigram exists: count(prev, word) / count(prev)
        Otherwise: alpha * P_unigram(word)
        """
        bigram_count = self.bigrams.get((prev_word, word), 0)
        context_count = self.bigram_context.get(prev_word, 0)

        if bigram_count > 0 and context_count > 0:
            return bigram_count / context_count
        else:
            return self.BACKOFF_ALPHA * self.unigram_score(word)

    def score_candidate(self, candidate: str, context: list[str] | None = None) -> float:
        """Score a candidate word given optional context (previous words).

        Returns a log-probability score (higher = better).
        """
        if not context:
            return math.log(self.unigram_score(candidate) + 1e-20)

        # Use the most recent context word for bigram
        prev_word = context[-1]
        return math.log(self.bigram_score(candidate, prev_word) + 1e-20)

    def rank_candidates(self, candidates: list[dict],
                        context: list[str] | None = None) -> list[dict]:
        """Re-rank candidates using n-gram context.

        Each candidate dict must have 'text' and 'frequency' keys.
        The final score blends corpus frequency with n-gram context.
        """
        if not self.bigrams or not context:
            # No bigram data or no context — fall back to frequency ranking
            return sorted(candidates, key=lambda c: c.get("frequency", 0), reverse=True)

        scored = []
        for cand in candidates:
            freq_score = math.log(cand.get("frequency", 1) + 1)
            ngram_score = self.score_candidate(cand["text"], context)
            # Blend: frequency provides base ranking, n-gram adjusts with context
            combined = freq_score + ngram_score * 5.0  # weight n-gram signal
            scored.append((combined, cand))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [c for _, c in scored]

    @property
    def has_bigrams(self) -> bool:
        return len(self.bigrams) > 0

    def stats(self) -> dict:
        return {
            "unigrams": len(self.unigrams),
            "bigrams": len(self.bigrams),
            "total_unigram_count": self.total_unigram,
        }
