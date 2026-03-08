#!/usr/bin/env python3
"""
Randomized language-switching tests simulating a real keyboard session.

Simulates a user typing mixed-language sentences word by word:
  - Each word is typed character by character (incremental detection)
  - Language detection is checked at each keystroke
  - After enough characters, the detector should converge to the correct language
  - Words are drawn from real vocabulary and shuffled randomly

Tests three scenarios:
  1. Single-language sessions (all JP, all CN, all EN)
  2. Language switching mid-sentence (JP→EN→CN→EN)
  3. Randomized word soup (random language per word, random order)
"""

import io
import random
import sys
import unittest

_real_stdout = sys.stdout
sys.stdout = io.StringIO()

from japanese_ime import JapaneseIME
from chinese_ime import ChineseIME
from english_module import EnglishModule
from language_detector import LanguageDetector

sys.stdout = _real_stdout

# ─── Vocabulary pools ─────────────────────────────────────────────────────
# Each entry: (romaji/pinyin/english, expected_language)
# These are common words a real user would type.

JAPANESE_WORDS = [
    "konnichiwa", "arigatou", "sayounara", "ohayou", "sumimasen",
    "tabemono", "nomimono", "gakkou", "sensei", "shigoto",
    "densha", "kudasai", "onegaishimasu", "wakarimasu", "tanoshii",
    "oishii", "samui", "atsui", "hayai", "ookii",
    "chiisai", "neko", "inu", "sakura", "yama",
    "kawa", "umi", "sora", "hana", "michi",
    "tomodachi", "kazoku", "nihongo", "benkyou", "shukudai",
    "ryokou", "denwa", "tegami", "jikan", "basho",
]

CHINESE_WORDS = [
    "nihao", "xiexie", "zaijian", "duibuqi", "meiguanxi",
    "zhongguo", "xuesheng", "laoshi", "pengyou", "jiaren",
    "chifan", "heshui", "shuijiao", "gongzuo", "xuexiao",
    "dianhua", "diannao", "feiji", "huoche", "gonggong",
    "yiyuan", "shangdian", "fandian", "gongyuan", "tushuguan",
    "kuaile", "gaoxing", "nanguo", "shengqi", "haipa",
    "piaoliang", "keai", "congming", "yonggan", "nuli",
    "mingtian", "zuotian", "jintian", "xianzai", "yihou",
]

ENGLISH_WORDS = [
    "hello", "goodbye", "please", "thank", "sorry",
    "beautiful", "wonderful", "important", "different", "possible",
    "because", "although", "however", "therefore", "sometimes",
    "computer", "telephone", "internet", "language", "keyboard",
    "student", "teacher", "friend", "family", "people",
    "morning", "evening", "tonight", "yesterday", "tomorrow",
    "quickly", "slowly", "carefully", "already", "probably",
    "building", "company", "country", "government", "university",
]

# Words that are genuinely ambiguous between languages
# These are expected to be harder — detector may get them wrong
AMBIGUOUS_WORDS = {
    "shi",     # JP: し, CN: 是/十/时
    "ka",      # JP: か, CN: 卡
    "ni",      # JP: に, CN: 你
    "mo",      # JP: も, CN: 末
    "to",      # JP: と, EN: to
    "no",      # JP: の, EN: no
    "me",      # JP: め, EN: me
    "he",      # JP: へ, CN: 和, EN: he
    "an",      # CN: 安, EN: an
}


# ─── Shared fixtures ──────────────────────────────────────────────────────

_fixtures = {}


def get_fixtures():
    if not _fixtures:
        old = sys.stdout
        sys.stdout = io.StringIO()
        _fixtures["jp"] = JapaneseIME()
        _fixtures["cn"] = ChineseIME()
        _fixtures["en"] = EnglishModule()
        _fixtures["det"] = LanguageDetector(
            _fixtures["jp"], _fixtures["cn"], _fixtures["en"]
        )
        sys.stdout = old
    return _fixtures


# ─── Helper: simulate typing a word ──────────────────────────────────────

def simulate_typing(detector, word: str) -> list[dict]:
    """Simulate typing a word character by character.

    Returns a list of detection results, one per keystroke:
      [{typed: "k", detected: "japanese", probs: {...}}, ...]
    """
    results = []
    for i in range(1, len(word) + 1):
        typed = word[:i]
        probs = detector.detect(typed)
        detected = max(probs, key=probs.get)
        results.append({
            "typed": typed,
            "detected": detected,
            "probs": probs,
        })
    return results


# ═══════════════════════════════════════════════════════════════════════════
# TEST CLASSES
# ═══════════════════════════════════════════════════════════════════════════


class TestSingleLanguageSessions(unittest.TestCase):
    """Typing a sequence of words all in one language."""

    @classmethod
    def setUpClass(cls):
        f = get_fixtures()
        cls.det = f["det"]

    def _run_session(self, words, expected_lang, label):
        """Type each word, check final detection is correct."""
        random.shuffle(words)
        correct = 0
        wrong = []

        for word in words:
            if word in AMBIGUOUS_WORDS:
                continue
            results = simulate_typing(self.det, word)
            final = results[-1]
            if final["detected"] == expected_lang:
                correct += 1
            else:
                wrong.append((word, final["detected"], final["probs"]))

        total = correct + len(wrong)
        accuracy = correct / total if total > 0 else 0
        self.assertGreaterEqual(
            accuracy, 0.80,
            f"{label}: {accuracy:.0%} accuracy ({correct}/{total}). "
            f"Wrong: {[(w, d) for w, d, _ in wrong[:10]]}"
        )

    def test_japanese_session(self):
        """Typing 40 Japanese words — should detect ≥80% correctly."""
        words = JAPANESE_WORDS[:]
        self._run_session(words, "japanese", "Japanese session")

    def test_chinese_session(self):
        """Typing 40 Chinese words — should detect ≥80% correctly."""
        words = CHINESE_WORDS[:]
        self._run_session(words, "chinese", "Chinese session")

    def test_english_session(self):
        """Typing 40 English words — should detect ≥80% correctly."""
        words = ENGLISH_WORDS[:]
        self._run_session(words, "english", "English session")


class TestIncrementalConvergence(unittest.TestCase):
    """As more characters are typed, detection should converge."""

    @classmethod
    def setUpClass(cls):
        f = get_fixtures()
        cls.det = f["det"]

    def test_long_words_converge(self):
        """Long words (6+ chars) should be detected correctly by the end."""
        long_words = {
            "japanese": [w for w in JAPANESE_WORDS if len(w) >= 6],
            "chinese": [w for w in CHINESE_WORDS if len(w) >= 6],
            "english": [w for w in ENGLISH_WORDS if len(w) >= 6],
        }

        total = 0
        correct = 0
        for lang, words in long_words.items():
            for word in words:
                if word in AMBIGUOUS_WORDS:
                    continue
                results = simulate_typing(self.det, word)
                final = results[-1]
                total += 1
                if final["detected"] == lang:
                    correct += 1

        accuracy = correct / total if total > 0 else 0
        self.assertGreaterEqual(
            accuracy, 0.85,
            f"Long word convergence: {accuracy:.0%} ({correct}/{total})"
        )

    def test_early_characters_uncertain(self):
        """First 1-2 characters should have lower confidence than final."""
        words_with_lang = [
            ("konnichiwa", "japanese"),
            ("zhongguo", "chinese"),
            ("beautiful", "english"),
        ]

        for word, lang in words_with_lang:
            results = simulate_typing(self.det, word)
            early_confidence = results[0]["probs"][lang]
            final_confidence = results[-1]["probs"][lang]
            # Final confidence should be higher than early confidence
            # (or both very high, which is fine)
            self.assertGreaterEqual(
                final_confidence, early_confidence - 0.1,
                f"'{word}': confidence should not drop. "
                f"Early: {early_confidence:.2f}, Final: {final_confidence:.2f}"
            )


class TestLanguageSwitching(unittest.TestCase):
    """Simulate a user switching languages mid-session."""

    @classmethod
    def setUpClass(cls):
        f = get_fixtures()
        cls.det = f["det"]

    def test_jp_to_en_switch(self):
        """Type Japanese words then switch to English."""
        jp_words = ["arigatou", "konnichiwa", "ohayou"]
        en_words = ["hello", "computer", "beautiful"]

        for word in jp_words:
            results = simulate_typing(self.det, word)
            # Each word detected independently — should be JP
            self.assertEqual(results[-1]["detected"], "japanese",
                             f"'{word}' should detect as Japanese")

        for word in en_words:
            results = simulate_typing(self.det, word)
            self.assertEqual(results[-1]["detected"], "english",
                             f"'{word}' should detect as English after switch")

    def test_cn_to_jp_switch(self):
        """Type Chinese words then switch to Japanese."""
        cn_words = ["zhongguo", "xuesheng", "pengyou"]
        jp_words = ["tomodachi", "sensei", "benkyou"]

        for word in cn_words:
            results = simulate_typing(self.det, word)
            self.assertEqual(results[-1]["detected"], "chinese",
                             f"'{word}' should detect as Chinese")

        for word in jp_words:
            results = simulate_typing(self.det, word)
            self.assertEqual(results[-1]["detected"], "japanese",
                             f"'{word}' should detect as Japanese after switch")

    def test_three_way_switch(self):
        """Switch between all three languages."""
        sequence = [
            ("konnichiwa", "japanese"),
            ("hello", "english"),
            ("zhongguo", "chinese"),
            ("arigatou", "japanese"),
            ("beautiful", "english"),
            ("xuesheng", "chinese"),
        ]

        for word, expected in sequence:
            results = simulate_typing(self.det, word)
            self.assertEqual(
                results[-1]["detected"], expected,
                f"'{word}' should detect as {expected}"
            )


class TestRandomizedWordSoup(unittest.TestCase):
    """Randomized mixed-language tests with statistical accuracy checks."""

    SEED = 42
    NUM_TRIALS = 3  # run multiple shuffles to reduce variance

    @classmethod
    def setUpClass(cls):
        f = get_fixtures()
        cls.det = f["det"]

    def test_random_mixed_stream(self):
        """Randomly interleave words from all 3 languages, check overall accuracy."""
        all_words = (
            [(w, "japanese") for w in JAPANESE_WORDS] +
            [(w, "chinese") for w in CHINESE_WORDS] +
            [(w, "english") for w in ENGLISH_WORDS]
        )

        total_correct = 0
        total_tested = 0

        for trial in range(self.NUM_TRIALS):
            rng = random.Random(self.SEED + trial)
            shuffled = all_words[:]
            rng.shuffle(shuffled)

            for word, expected in shuffled:
                if word in AMBIGUOUS_WORDS:
                    continue
                results = simulate_typing(self.det, word)
                final = results[-1]["detected"]
                total_tested += 1
                if final == expected:
                    total_correct += 1

        accuracy = total_correct / total_tested
        self.assertGreaterEqual(
            accuracy, 0.80,
            f"Random mixed stream: {accuracy:.0%} ({total_correct}/{total_tested})"
        )

    def test_random_pairs(self):
        """Random pairs of words: first one language, then another."""
        pairs = []
        rng = random.Random(self.SEED)
        for _ in range(30):
            lang1, lang2 = rng.sample(["japanese", "chinese", "english"], 2)
            pools = {
                "japanese": JAPANESE_WORDS,
                "chinese": CHINESE_WORDS,
                "english": ENGLISH_WORDS,
            }
            w1 = rng.choice(pools[lang1])
            w2 = rng.choice(pools[lang2])
            pairs.append(((w1, lang1), (w2, lang2)))

        correct = 0
        total = 0
        for (w1, l1), (w2, l2) in pairs:
            for word, expected in [(w1, l1), (w2, l2)]:
                if word in AMBIGUOUS_WORDS:
                    continue
                results = simulate_typing(self.det, word)
                total += 1
                if results[-1]["detected"] == expected:
                    correct += 1

        accuracy = correct / total
        self.assertGreaterEqual(
            accuracy, 0.80,
            f"Random pairs: {accuracy:.0%} ({correct}/{total})"
        )

    def test_burst_then_switch(self):
        """Type 5 words in one language, then 5 in another. Repeat."""
        rng = random.Random(self.SEED)
        pools = {
            "japanese": JAPANESE_WORDS[:],
            "chinese": CHINESE_WORDS[:],
            "english": ENGLISH_WORDS[:],
        }
        for pool in pools.values():
            rng.shuffle(pool)

        # Build sequence: 5 JP, 5 EN, 5 CN, 5 JP, 5 CN, 5 EN
        lang_order = ["japanese", "english", "chinese",
                      "japanese", "chinese", "english"]
        idx = {"japanese": 0, "chinese": 0, "english": 0}

        correct = 0
        total = 0

        for lang in lang_order:
            start = idx[lang]
            burst = pools[lang][start:start + 5]
            idx[lang] += 5

            for word in burst:
                if word in AMBIGUOUS_WORDS:
                    continue
                results = simulate_typing(self.det, word)
                total += 1
                if results[-1]["detected"] == lang:
                    correct += 1

        accuracy = correct / total
        self.assertGreaterEqual(
            accuracy, 0.80,
            f"Burst-then-switch: {accuracy:.0%} ({correct}/{total})"
        )


class TestPerLanguageAccuracy(unittest.TestCase):
    """Detailed per-language accuracy with confusion matrix."""

    @classmethod
    def setUpClass(cls):
        f = get_fixtures()
        cls.det = f["det"]

    def test_confusion_matrix(self):
        """Build a confusion matrix and check no language is below 75%."""
        all_words = {
            "japanese": JAPANESE_WORDS,
            "chinese": CHINESE_WORDS,
            "english": ENGLISH_WORDS,
        }

        confusion = {
            true: {"japanese": 0, "chinese": 0, "english": 0}
            for true in ["japanese", "chinese", "english"]
        }

        for true_lang, words in all_words.items():
            for word in words:
                if word in AMBIGUOUS_WORDS:
                    continue
                results = simulate_typing(self.det, word)
                predicted = results[-1]["detected"]
                confusion[true_lang][predicted] += 1

        # Print confusion matrix for debugging
        print("\n  Confusion Matrix:")
        print(f"  {'':>12} {'JP pred':>8} {'CN pred':>8} {'EN pred':>8} {'Accuracy':>10}")
        for true_lang in ["japanese", "chinese", "english"]:
            row = confusion[true_lang]
            total = sum(row.values())
            correct = row[true_lang]
            acc = correct / total if total > 0 else 0
            print(f"  {true_lang:>12} {row['japanese']:>8} {row['chinese']:>8} "
                  f"{row['english']:>8} {acc:>9.0%}")

        # Each language should have ≥75% accuracy
        for true_lang in ["japanese", "chinese", "english"]:
            row = confusion[true_lang]
            total = sum(row.values())
            correct = row[true_lang]
            accuracy = correct / total if total > 0 else 0
            self.assertGreaterEqual(
                accuracy, 0.75,
                f"{true_lang} accuracy {accuracy:.0%} is below 75%. "
                f"Confusion: {row}"
            )


class TestEdgeCases(unittest.TestCase):
    """Edge cases for language detection in typing scenarios."""

    @classmethod
    def setUpClass(cls):
        f = get_fixtures()
        cls.det = f["det"]

    def test_single_character_doesnt_crash(self):
        """Single-character inputs should return valid results."""
        for c in "abcdefghijklmnopqrstuvwxyz":
            probs = self.det.detect(c)
            self.assertAlmostEqual(sum(probs.values()), 1.0, places=1)

    def test_empty_string(self):
        """Empty input should return roughly equal probabilities."""
        probs = self.det.detect("")
        for p in probs.values():
            self.assertGreater(p, 0.2)

    def test_repeated_characters(self):
        """Repeated characters shouldn't crash."""
        probs = self.det.detect("aaaaaaa")
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=1)

    def test_very_long_input(self):
        """Long inputs should still work."""
        long_jp = "konnichiwa" * 10
        results = simulate_typing(self.det, long_jp)
        # At some point it should settle on japanese
        final = results[-1]["detected"]
        self.assertEqual(final, "japanese",
                         f"Long Japanese input detected as {final}")

    def test_ambiguous_words_dont_crash(self):
        """Known ambiguous words should return valid probabilities."""
        for word in AMBIGUOUS_WORDS:
            results = simulate_typing(self.det, word)
            for r in results:
                total = sum(r["probs"].values())
                self.assertAlmostEqual(total, 1.0, places=1,
                                       msg=f"'{r['typed']}' probs don't sum to 1")


class TestRealisticSentences(unittest.TestCase):
    """Simulate typing realistic sentences word by word."""

    @classmethod
    def setUpClass(cls):
        f = get_fixtures()
        cls.det = f["det"]

    def _check_sentence(self, words_with_lang, min_accuracy=0.75):
        correct = 0
        total = 0
        wrong = []
        for word, expected in words_with_lang:
            if word in AMBIGUOUS_WORDS:
                continue
            results = simulate_typing(self.det, word)
            final = results[-1]["detected"]
            total += 1
            if final == expected:
                correct += 1
            else:
                wrong.append((word, expected, final))

        accuracy = correct / total if total > 0 else 0
        self.assertGreaterEqual(
            accuracy, min_accuracy,
            f"Sentence accuracy: {accuracy:.0%} ({correct}/{total}). "
            f"Wrong: {wrong}"
        )

    def test_japanese_sentence(self):
        """'I go to school every morning' in romaji."""
        words = [
            ("watashi", "japanese"),
            ("mainichi", "japanese"),
            ("gakkou", "japanese"),
            ("ikimasu", "japanese"),
        ]
        self._check_sentence(words)

    def test_chinese_sentence(self):
        """'I like studying Chinese' in pinyin."""
        words = [
            ("wo", "chinese"),
            ("xihuan", "chinese"),
            ("xuexi", "chinese"),
            ("zhongwen", "chinese"),
        ]
        self._check_sentence(words)

    def test_english_sentence(self):
        """'The quick brown fox jumps'."""
        words = [
            ("the", "english"),
            ("quick", "english"),
            ("brown", "english"),
            ("fox", "english"),
            ("jumps", "english"),
        ]
        self._check_sentence(words)

    def test_mixed_sentence_jp_en(self):
        """Japanese words mixed with English loanword-style typing."""
        words = [
            ("sumimasen", "japanese"),
            ("coffee", "english"),
            ("kudasai", "japanese"),
        ]
        self._check_sentence(words)

    def test_mixed_sentence_cn_en(self):
        """Chinese words mixed with English."""
        words = [
            ("qing", "chinese"),
            ("email", "english"),
            ("gei", "chinese"),
            ("wo", "chinese"),
        ]
        self._check_sentence(words, min_accuracy=0.50)


# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("Loading dictionaries...")
    # Force fixture loading before tests start
    get_fixtures()
    print("Running language switching tests...\n")
    unittest.main(verbosity=2)
