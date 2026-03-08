"""Shared IME logic used by both terminal_ime.py and terminal_inline.py.

Centralizes context bias, candidate ranking, punctuation mapping,
casing, and display width — the logic that was duplicated across TUIs.
"""

import unicodedata

from japanese_ime import JapaneseIME
from chinese_ime import ChineseIME
from english_module import EnglishModule
from language_detector import LanguageDetector
from ngram_model import NgramModel
from user_history import UserHistory


# ── Context bias constants ──────────────────────────────────────────────

CONTEXT_THRESHOLD = 0.7        # don't apply bias when detection is already confident
CONTEXT_SHORT_BOOST = 0.25     # base boost for short words (≤3 chars)
CONTEXT_LONG_BOOST = 0.12      # base boost for longer words
CONFIDENCE_FLOOR = 0.40        # min confidence before any bias applies
CONFIDENCE_RANGE = 0.25        # confidence range for scaling (floor to floor+range = full)
MERGE_MAX_LEN = 6              # merge candidates from other languages up to this input length
MERGE_PER_LANG = 3             # how many candidates to pull from each other language

SENTENCE_ENDINGS = set(".!?。！？")

# ── Punctuation mappings ────────────────────────────────────────────────

PUNCTUATION = {
    ".": {"japanese": "。", "chinese": "。", "english": "."},
    ",": {"japanese": "、", "chinese": "，", "english": ","},
    "!": {"japanese": "！", "chinese": "！", "english": "!"},
    "?": {"japanese": "？", "chinese": "？", "english": "?"},
    "(": {"japanese": "（", "chinese": "（", "english": "("},
    ")": {"japanese": "）", "chinese": "）", "english": ")"},
    ":": {"japanese": "：", "chinese": "：", "english": ":"},
    ";": {"japanese": "；", "chinese": "；", "english": ";"},
    "~": {"japanese": "〜", "chinese": "～", "english": "~"},
}


# ── Display helpers ─────────────────────────────────────────────────────

def display_width(text: str) -> int:
    """Return terminal column width, accounting for wide CJK characters."""
    w = 0
    for ch in text:
        eaw = unicodedata.east_asian_width(ch)
        w += 2 if eaw in ("F", "W") else 1
    return w


def apply_casing(original: str, text: str) -> str:
    """Transfer casing pattern from original typed input to candidate text.

    Only applies to ASCII candidates (not kana/hanzi).
    Examples: ("Hello","hello") → "Hello", ("I","i") → "I", ("ALL","all") → "ALL"
    """
    if not original or not text or not text.isascii():
        return text
    if original.isupper():
        return text.upper()
    if original[0].isupper():
        return text[0].upper() + text[1:]
    return text


def map_punctuation(ch: str, lang: str) -> str:
    """Convert ASCII punctuation to language-appropriate form."""
    mapping = PUNCTUATION.get(ch)
    if mapping:
        return mapping.get(lang, ch)
    return ch


def is_sentence_boundary(text: str) -> bool:
    """Check if text contains sentence-ending punctuation."""
    return any(ch in text for ch in SENTENCE_ENDINGS)


# ── Context bias ────────────────────────────────────────────────────────

def apply_context_bias(
    probs: dict[str, float],
    last_lang: str,
    last_confidence: float,
    input_len: int,
) -> dict[str, float]:
    """Nudge detection probabilities toward the previous language.

    Only applies when the current detection is uncertain (top prob < threshold).
    Scales the boost by the confidence of the previous detection to prevent
    cascade from barely-confident results (e.g., "ta" at 39% JP vs 37% CN).
    """
    if not last_lang:
        return probs

    top_prob = max(probs.values()) if probs else 0
    if top_prob >= CONTEXT_THRESHOLD:
        return probs

    confidence_scale = max(0.0, min(1.0, (last_confidence - CONFIDENCE_FLOOR) / CONFIDENCE_RANGE))
    base_boost = CONTEXT_SHORT_BOOST if input_len <= 3 else CONTEXT_LONG_BOOST
    boost = base_boost * confidence_scale

    adjusted = {}
    for k, v in probs.items():
        if k == last_lang:
            adjusted[k] = min(1.0, v + boost)
        else:
            adjusted[k] = max(0.0, v - boost / 2)

    total = sum(adjusted.values())
    if total > 0:
        adjusted = {k: round(v / total, 2) for k, v in adjusted.items()}
    return adjusted


# ── Candidate management ───────────────────────────────────────────────

def get_candidates_for_lang(jp: JapaneseIME, cn: ChineseIME, en: EnglishModule,
                            text: str, lang: str) -> list[dict]:
    """Fetch candidates from the appropriate language module."""
    if lang == "japanese":
        return jp.get_candidates(text)
    elif lang == "chinese":
        return cn.get_candidates(text)
    return en.get_candidates(text)


def build_candidate_list(
    jp: JapaneseIME, cn: ChineseIME, en: EnglishModule,
    history: UserHistory,
    text: str, lang: str, force_lang: str | None,
    prev_committed: str | None,
) -> list[dict]:
    """Build a ranked candidate list with cross-language merging and history re-ranking.

    Steps:
      1. Get primary candidates from the detected language
      2. Add raw input as fallback if not already present
      3. Merge top candidates from other languages (for short/ambiguous input)
      4. Re-rank using user history
      5. Boost exact ASCII matches to top (English mode only)
    """
    candidates = get_candidates_for_lang(jp, cn, en, text, lang)

    # Raw input fallback
    if text and not any(c["text"] == text for c in candidates):
        candidates.append({"text": text, "frequency": 0})

    # Cross-language merge for short/ambiguous input.
    # Merged candidates are appended AFTER primary candidates to preserve
    # the primary language's ranking. Their frequencies are capped below the
    # primary top candidate so they never outrank the detected language.
    if len(text) <= MERGE_MAX_LEN and not force_lang:
        primary_top_freq = candidates[0].get("frequency", 0) if candidates else 0
        seen = {c["text"] for c in candidates}
        merged = []
        for other in ("japanese", "chinese", "english"):
            if other == lang:
                continue
            for c in get_candidates_for_lang(jp, cn, en, text, other)[:MERGE_PER_LANG]:
                if c["text"] not in seen:
                    seen.add(c["text"])
                    c["frequency"] = min(c.get("frequency", 0), max(primary_top_freq // 2, 1))
                    merged.append(c)
        merged.sort(key=lambda c: c.get("frequency", 0), reverse=True)
        candidates.extend(merged)

    # User history re-ranking
    if history.total_commits > 0:
        candidates = history.rank_candidates(text, candidates, prev_committed)

    # Exact-match boost (English mode only)
    effective_lang = force_lang or lang
    if effective_lang == "english" or not effective_lang:
        exact = text.lower()
        candidates.sort(key=lambda c: (c["text"].lower() != exact, -c.get("frequency", 0)))

    return candidates


# ── Shared IME state ────────────────────────────────────────────────────

class IMEState:
    """Shared state and logic for both TUI frontends.

    Holds language modules, detection state, context tracking, and
    provides methods for candidate updates and commits.
    """

    def __init__(self, shared_modules=None):
        if shared_modules:
            self.ngram, self.jp, self.cn, self.en, self.det = shared_modules
        else:
            self.ngram = NgramModel()
            self.jp = JapaneseIME()
            self.cn = ChineseIME(ngram_model=self.ngram)
            self.en = EnglishModule()
            self.det = LanguageDetector(self.jp, self.cn, self.en)
        self.history = UserHistory()

        self.probs: dict[str, float] = {}
        self.detected_lang: str = ""
        self.force_lang: str | None = None
        self.candidates: list[dict] = []
        self.prev_committed: str | None = None
        self.last_committed_lang: str = ""
        self.last_committed_confidence: float = 0.0

    def update_candidates(self, composing: str):
        """Recompute detection and candidates for the current composing text."""
        if not composing:
            self.candidates = []
            self.probs = {"japanese": 0.33, "chinese": 0.33, "english": 0.34}
            self.detected_lang = ""
            return

        self.probs = self.det.detect(composing)
        self.probs = apply_context_bias(
            self.probs, self.last_committed_lang,
            self.last_committed_confidence, len(composing),
        )

        lang = self.force_lang or max(self.probs, key=self.probs.get)
        self.detected_lang = lang
        self.candidates = build_candidate_list(
            self.jp, self.cn, self.en, self.history,
            composing, lang, self.force_lang, self.prev_committed,
        )

    def commit(self, reading: str, text: str):
        """Record a commit and update context tracking."""
        text = apply_casing(reading, text)
        self.history.record_selection(reading, text, self.prev_committed)
        self.prev_committed = text

        if self.detected_lang:
            self.last_committed_lang = self.detected_lang
            self.last_committed_confidence = max(self.probs.values()) if self.probs else 0.5

        if is_sentence_boundary(text):
            self.reset_context()

        return text

    def reset_context(self):
        """Clear language context (e.g., at sentence boundaries)."""
        self.last_committed_lang = ""
        self.last_committed_confidence = 0.0

    def cycle_forced_lang(self) -> str:
        """Cycle through forced language options. Returns status message."""
        langs = [None, "japanese", "chinese", "english"]
        idx = langs.index(self.force_lang) if self.force_lang in langs else 0
        self.force_lang = langs[(idx + 1) % len(langs)]
        return f"Forced: {self.force_lang}" if self.force_lang else "Auto-detect"

    def get_punctuation_lang(self) -> str:
        """Return the language to use for punctuation mapping."""
        return self.force_lang or self.detected_lang or self.last_committed_lang or "english"
