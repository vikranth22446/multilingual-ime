"""Language detector: computes P(language | typed_text) using multiple signals.

Signals:
  1. Phonetic patterns — substring matches for JP romaji, CN pinyin, EN clusters
  2. Dictionary coverage — log-normalized prefix match counts + exact match boosts
  3. Syllable structure — JP consonant-vowel alternation, CN valid pinyin splits
  4. Orthographic cues — capitalization, uppercase acronyms, English suffixes
"""

import math

# ── Tuning constants ────────────────────────────────────────────────────
# Weights control how much each signal contributes to the final score.
# Adjust these to shift detection bias between languages.

PATTERN_WEIGHT = 3.0       # per-character weight for phonetic pattern matches
CONJUGATION_WEIGHT = 2.0   # per-character weight for JP verb ending matches
SUFFIX_WEIGHT = 2.0        # per-character weight for EN suffix matches
DICT_PREFIX_WEIGHT = 5.0   # weight for log-normalized dictionary prefix coverage
CV_ALTERNATION_WEIGHT = 2.0  # weight for JP consonant-vowel alternation score
PINYIN_SPLIT_BONUS = 2.0   # flat bonus for valid CN pinyin segmentation
COMMON_SYLLABLE_BONUS = 1.5  # per-syllable bonus for common CN syllables
EN_PREFIX_BONUS = 1.0      # flat bonus when EN has any prefix matches

# Exact-match boosts — how much to reward a word found in a language's dictionary
EXACT_MATCH_STRONG = 5.0   # exact match with strong supporting evidence
EXACT_MATCH_MEDIUM = 4.0   # exact match, moderate evidence
EXACT_MATCH_WEAK = 1.0     # exact match but conflicting signals
EXACT_MATCH_SHORT_HIGH_FREQ = 3.0  # short word, very high EN frequency
EXACT_MATCH_SHORT_LOW_FREQ = 1.5   # short word, lower EN frequency
EN_LENGTH_SCALE = 0.3      # per-char bonus for long EN dictionary words

# Capitalization boosts
ALL_CAPS_BOOST = 12.0      # all-uppercase words (API, RDMA, GPU)
SINGLE_CAP_BOOST = 6.0     # single uppercase letter (I, A)
INITIAL_CAP_BOOST = 2.0    # first-letter capitalized (Hello, Tokyo)

# Cross-language penalties
EXCLUSIVE_PATTERN_BOOST = 5.0   # CN-exclusive patterns (zh, q, x)
EXCLUSIVE_PATTERN_PENALTY = 2.0  # penalty to JP when CN-exclusive found
EN_CLUSTER_PENALTY_SCALE = 1.5   # penalty to JP/CN when EN clusters found
CONJUGATION_CN_PENALTY = 1.0     # penalty to CN when JP conjugation found
SUFFIX_CJK_PENALTY = 0.5        # penalty to JP/CN when EN suffix found

# Frequency threshold for "very common" short EN words (i, a, is, it, in, etc.)
HIGH_FREQ_EN_THRESHOLD = 1_000_000_000


# ── Phonetic pattern lists ──────────────────────────────────────────────

JAPANESE_PATTERNS = [
    "shi", "tsu", "chi", "ryo", "kyo", "nai", "desu", "masu",
    "sho", "sha", "shu", "cha", "cho", "chu", "nya", "nyu",
    "ryu", "gya", "gyu", "gyo", "bya", "pya",
    "tte", "kka", "sshi",
]

JAPANESE_CONJUGATION_ENDINGS = [
    "nakatta", "mashita", "masen", "mashou",
    "natta", "katta", "seta", "reta", "rareta",
    "shimau", "shimatta", "nakereba",
    "rashii", "mitai", "deshou",
    "kunai", "kunatta", "yokunai",
    "datta", "kaetta", "tsuite",
]

CHINESE_PATTERNS = [
    "zh", "zhe", "zhi", "zhu", "zha", "zhong", "zhang",
    "iang",
    "xue", "xie", "xia", "xiao", "xin",
    "qing", "qian", "que",
    "shi", "shuo", "shui", "shua",
    "chi", "chifan", "che",
    "cai", "cui", "zai", "zuo",
    "hao", "mei", "dui", "guo",
    "ren", "hen", "wen", "men",
    "tian", "nian", "dian", "jian",
]

CHINESE_EXCLUSIVE = ["zh", "q", "x"]

CHINESE_COMMON_SYLLABLES = {
    "ni", "hao", "wo", "shi", "de", "ma", "men", "zhe", "ge",
    "ren", "zai", "you", "da", "jia", "xue", "sheng", "zhong",
    "guo", "xie", "chi", "he", "kan", "shuo", "ai", "dui",
    "bu", "le", "ba", "ne", "la", "ya", "bei", "mei",
    "tai", "hen", "dou", "hui", "neng", "yao", "ke", "yi",
}

# Consonant clusters exclusive to English.
# Note: n+consonant (nk, nd, nt, mp) IS valid in JP romaji (ん + consonant).
ENGLISH_CLUSTERS = [
    "th", "str", "pr", "tr", "bl", "cl", "fl", "gl", "pl", "sl",
    "br", "cr", "dr", "fr", "gr", "wr", "sc", "sk", "sw", "tw",
    "wh", "ght", "tion", "sion",
    "ly", "ful", "ness", "ment", "ble", "ous", "ive", "ical",
    "ph", "ck", "wn", "lk", "rk", "rl", "lm",
    "ld", "ct", "pt", "ft",
]

# Checked via endswith() to avoid false positives (e.g., "qing" matching "ing").
ENGLISH_SUFFIXES = [
    "ing", "tion", "sion", "ment", "ness", "ship", "ful", "less",
    "able", "ible", "ous", "ive", "ity", "ery", "ary", "ory",
    "ence", "ance", "ling", "ting", "ring", "ning",
    "ster", "ward", "wise", "like",
    "ized", "ised", "izer", "iser",
    "one", "ine", "ure", "age", "ade",
]


# ── Detector ────────────────────────────────────────────────────────────

class LanguageDetector:
    def __init__(self, japanese_ime, chinese_ime, english_module):
        self.japanese_ime = japanese_ime
        self.chinese_ime = chinese_ime
        self.english_module = english_module

    def detect(self, text: str) -> dict[str, float]:
        """Return normalized probability scores {language: float} for the input."""
        original = text
        text = text.lower()
        if not text:
            return {"japanese": 0.33, "chinese": 0.33, "english": 0.34}

        scores = {"japanese": 0.0, "chinese": 0.0, "english": 0.0}

        self._score_casing(scores, original)
        en_pattern = self._score_phonetic_patterns(scores, text)
        self._score_dictionary(scores, text, en_pattern)
        self._score_syllable_structure(scores, text)

        return self._normalize(scores)

    def detect_language(self, text: str) -> str:
        """Return the most likely language as a string."""
        probs = self.detect(text)
        return max(probs, key=probs.get)

    # ── Signal: Capitalization ──────────────────────────────────────────

    def _score_casing(self, scores: dict, original: str):
        """Boost English for capitalized input (acronyms, proper nouns)."""
        is_alpha = original.isalpha()
        if len(original) >= 2 and original.isupper() and is_alpha:
            scores["english"] += ALL_CAPS_BOOST
        elif len(original) == 1 and original.isupper():
            scores["english"] += SINGLE_CAP_BOOST
        elif len(original) >= 2 and original[0].isupper() and is_alpha:
            scores["english"] += INITIAL_CAP_BOOST

    # ── Signal: Phonetic patterns ───────────────────────────────────────

    def _score_phonetic_patterns(self, scores: dict, text: str) -> float:
        """Score based on substring and suffix pattern matches. Returns EN pattern score."""
        jp_score = self._pattern_score(text, JAPANESE_PATTERNS)
        cn_score = self._pattern_score(text, CHINESE_PATTERNS)
        en_score = self._pattern_score(text, ENGLISH_CLUSTERS)

        jp_conj = self._conjugation_score(text)
        en_suffix = self._suffix_score(text)

        scores["japanese"] += jp_score * PATTERN_WEIGHT
        scores["chinese"] += cn_score * PATTERN_WEIGHT
        scores["english"] += en_score * PATTERN_WEIGHT

        if jp_conj > 0:
            scores["japanese"] += jp_conj * CONJUGATION_WEIGHT
            scores["chinese"] -= jp_conj * CONJUGATION_CN_PENALTY

        if en_suffix > 0:
            scores["english"] += en_suffix * SUFFIX_WEIGHT
            scores["japanese"] -= en_suffix * SUFFIX_CJK_PENALTY
            scores["chinese"] -= en_suffix * SUFFIX_CJK_PENALTY

        for pat in CHINESE_EXCLUSIVE:
            if pat in text:
                scores["chinese"] += EXCLUSIVE_PATTERN_BOOST
                scores["japanese"] -= EXCLUSIVE_PATTERN_PENALTY

        if en_score > 0:
            scores["japanese"] -= en_score * EN_CLUSTER_PENALTY_SCALE
            scores["chinese"] -= en_score * EN_CLUSTER_PENALTY_SCALE

        return en_score

    # ── Signal: Dictionary matches ──────────────────────────────────────

    def _score_dictionary(self, scores: dict, text: str, en_pattern_score: float):
        """Score based on dictionary prefix counts and exact matches."""
        jp_matches = self.japanese_ime.get_prefix_match_count(text)
        cn_matches = self.chinese_ime.get_prefix_match_count(text)
        en_matches = self.english_module.get_prefix_match_count(text)

        self._score_prefix_coverage(scores, jp_matches, cn_matches, en_matches)
        self._score_en_exact(scores, text, en_pattern_score)
        self._score_jp_exact(scores, text, en_pattern_score)
        self._score_cn_exact(scores, text, en_pattern_score)

        if en_matches > 0:
            scores["english"] += EN_PREFIX_BONUS

    def _score_prefix_coverage(self, scores: dict, jp: int, cn: int, en: int):
        """Distribute points proportional to log-normalized prefix match counts."""
        jp_log = math.log1p(jp)
        cn_log = math.log1p(cn)
        en_log = math.log1p(en)
        total = jp_log + cn_log + en_log + 0.01

        scores["japanese"] += (jp_log / total) * DICT_PREFIX_WEIGHT
        scores["chinese"] += (cn_log / total) * DICT_PREFIX_WEIGHT
        scores["english"] += (en_log / total) * DICT_PREFIX_WEIGHT

    def _score_en_exact(self, scores: dict, text: str, en_pattern_score: float):
        """Boost English if the word exists in the English dictionary."""
        exact = self.english_module.trie.search_exact(text)
        if not exact:
            return

        jp_pat = self._pattern_score(text, JAPANESE_PATTERNS)
        cn_pat = self._pattern_score(text, CHINESE_PATTERNS)
        has_cjk_patterns = jp_pat > 0 or cn_pat > 0

        if en_pattern_score > 0:
            scores["english"] += EXACT_MATCH_STRONG
        elif len(text) <= 3:
            freq = exact[0].get("frequency", 0)
            if freq > HIGH_FREQ_EN_THRESHOLD:
                scores["english"] += EXACT_MATCH_SHORT_HIGH_FREQ
            else:
                scores["english"] += EXACT_MATCH_SHORT_LOW_FREQ
        elif not has_cjk_patterns:
            scores["english"] += EXACT_MATCH_STRONG
        elif len(text) >= 6:
            scores["english"] += EXACT_MATCH_MEDIUM - 1.0 + len(text) * EN_LENGTH_SCALE
        else:
            scores["english"] += EXACT_MATCH_WEAK

    def _score_jp_exact(self, scores: dict, text: str, en_pattern_score: float):
        """Boost Japanese if the word exists in the Japanese dictionary."""
        exact = self.japanese_ime.trie.search_exact(text)
        if not exact:
            return
        if en_pattern_score == 0:
            scores["japanese"] += EXACT_MATCH_STRONG if len(text) > 3 else EXACT_MATCH_SHORT_HIGH_FREQ
        else:
            scores["japanese"] += EXACT_MATCH_WEAK

    def _score_cn_exact(self, scores: dict, text: str, en_pattern_score: float):
        """Boost Chinese if pinyin produces an exact (non-partial) phrase match."""
        candidates = self.chinese_ime.get_candidates(text)
        has_exact = any(not c.get("partial") for c in candidates[:3])
        if not has_exact:
            return
        if en_pattern_score == 0:
            scores["chinese"] += EXACT_MATCH_STRONG if len(text) > 3 else EXACT_MATCH_SHORT_HIGH_FREQ
        else:
            scores["chinese"] += EXACT_MATCH_WEAK

    # ── Signal: Syllable structure ──────────────────────────────────────

    def _score_syllable_structure(self, scores: dict, text: str):
        """Score based on syllable-level structure analysis."""
        scores["japanese"] += self._cv_alternation_score(text) * CV_ALTERNATION_WEIGHT

        syllables = self.chinese_ime.split_pinyin(text)
        if syllables is not None:
            scores["chinese"] += PINYIN_SPLIT_BONUS
            common = sum(1 for s in syllables if s in CHINESE_COMMON_SYLLABLES)
            scores["chinese"] += common * COMMON_SYLLABLE_BONUS

    # ── Helpers ─────────────────────────────────────────────────────────

    @staticmethod
    def _pattern_score(text: str, patterns: list[str]) -> float:
        """Sum of pattern lengths for all patterns found as substrings."""
        return sum(len(p) for p in patterns if p in text)

    @staticmethod
    def _conjugation_score(text: str) -> float:
        """Length of the longest JP conjugation ending matched."""
        return max((len(e) for e in JAPANESE_CONJUGATION_ENDINGS if text.endswith(e)), default=0.0)

    @staticmethod
    def _suffix_score(text: str) -> float:
        """Length of the longest EN suffix matched (requires word longer than suffix + 1)."""
        return max(
            (len(s) for s in ENGLISH_SUFFIXES if len(text) > len(s) + 1 and text.endswith(s)),
            default=0.0,
        )

    @staticmethod
    def _cv_alternation_score(text: str) -> float:
        """Ratio of consonant-vowel transitions (high for Japanese romaji)."""
        if len(text) <= 1:
            return 0.0
        vowels = set("aiueo")
        transitions = sum(
            1 for i in range(len(text) - 1)
            if (text[i] in vowels) != (text[i + 1] in vowels)
        )
        return transitions / (len(text) - 1)

    @staticmethod
    def _normalize(scores: dict) -> dict[str, float]:
        """Clamp negatives to zero and normalize to probabilities."""
        for lang in scores:
            if scores[lang] < 0:
                scores[lang] = 0.0
        total = sum(scores.values())
        if total == 0:
            return {"japanese": 0.33, "chinese": 0.33, "english": 0.34}
        return {lang: round(score / total, 2) for lang, score in scores.items()}
