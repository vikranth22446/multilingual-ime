#!/usr/bin/env python3
"""
Stress test: 5000+ words across all three languages.

Tests mixed-language sentences and language switching at scale.
Builds sentences by combining vocabulary pools with various patterns:
  1. Pure Chinese sentences
  2. Pure English sentences
  3. Pure Japanese sentences
  4. Chinese → English switching
  5. Japanese → English switching
  6. Chinese → Japanese switching
  7. Three-way mixed sentences
  8. Random word soup (fully shuffled)

Vocabulary is expanded by generating inflected/derived forms
from base word lists to reach 5000+ unique test words.
"""

import io
import random
import sys
import time
import unittest

_real_stdout = sys.stdout
sys.stdout = io.StringIO()

from japanese_ime import JapaneseIME
from chinese_ime import ChineseIME
from english_module import EnglishModule
from language_detector import LanguageDetector

sys.stdout = _real_stdout

# ═══════════════════════════════════════════════════════════════════════════
# VOCABULARY (expanded to 5000+ words)
# ═══════════════════════════════════════════════════════════════════════════

# --- Japanese (romaji) ---
_JP_BASE = [
    # Greetings & common
    "konnichiwa", "ohayou", "konbanwa", "sayounara", "arigatou",
    "sumimasen", "gomenasai", "onegaishimasu", "itadakimasu", "oyasuminasai",
    # Nouns
    "gakkou", "sensei", "tomodachi", "kazoku", "kodomo", "otona",
    "shigoto", "kaisha", "densha", "kuruma", "jitensha", "hikouki",
    "tabemono", "nomimono", "gohan", "mizu", "ocha", "koohii",
    "neko", "inu", "sakura", "yama", "kawa", "umi", "sora", "hana",
    "michi", "eki", "mise", "heya", "uchi", "machi", "kuni",
    "nihongo", "eigo", "suugaku", "rekishi", "kagaku", "ongaku",
    "denwa", "tegami", "shinbun", "terebi", "rajio", "pasokon",
    "tokei", "kaban", "megane", "kasa", "kutsushita", "boushi",
    # Verbs
    "taberu", "nomu", "iku", "kuru", "kaeru", "miru", "kiku",
    "hanasu", "yomu", "kaku", "benkyousuru", "shiru", "wakaru",
    "tsukuru", "asobu", "hashiru", "oyogu", "neru", "okiru",
    "aruku", "tobu", "warau", "naku", "utau", "odoru",
    "kau", "uru", "oshieru", "narau", "hataraku", "yasumu",
    "matsu", "sagasu", "mitsukeru", "kangaeru", "omou", "shinjiru",
    # Adjectives
    "takai", "yasui", "ookii", "chiisai", "nagai", "mijikai",
    "atsui", "samui", "atarashii", "furui", "hayai", "osoi",
    "oishii", "mazui", "tanoshii", "kanashii", "ureshii", "kowai",
    "kirei", "kitanai", "shizuka", "nigiyaka", "benri", "fuben",
    "genki", "byouki", "taisetsu", "hitsuyou", "kantan", "muzukashii",
    # Time
    "kyou", "ashita", "kinou", "raishuu", "senshuu", "maiasa",
    "maiban", "mainichi", "kotoshi", "rainen", "sakunen",
    # Compound words
    "shinkansen", "daigaku", "chuugakkou", "shougakkou",
    "toshokan", "byouin", "yuubinkyoku", "keisatsusho",
    "resutoran", "suupaa", "konbini", "depaato",
    "ryokou", "shukudai", "undou", "sanpo", "kaimono",
    "kaigi", "shiken", "sotsugyou", "nyuugaku", "renshuu",
    # More verbs (masu form hints)
    "tabemasu", "nomimasu", "ikimasu", "kimasu", "kaemasu",
    "mimasu", "kikimasu", "hanashimasu", "yomimasu", "kakimasu",
    "wakarimasu", "shirimasu", "tsukurimasu", "asobimasu",
    "hashirimasu", "oyogimasu", "nemasu", "okimasu", "arukimasu",
]

_JP_SUFFIXES = [
    "desu", "masu", "mashita", "masen", "deshita",
    "shitai", "shimashou", "shimasu",
]

# --- Chinese (pinyin) ---
_CN_BASE = [
    # Greetings & common
    "nihao", "zaijian", "xiexie", "duibuqi", "meiguanxi",
    "qingwen", "buyongxie", "huanying", "gongxi", "jiayou",
    # People & family
    "pengyou", "tongxue", "laoshi", "xuesheng", "haizi",
    "fumu", "baba", "mama", "gege", "jiejie", "didi", "meimei",
    "nainai", "yeye", "airen", "zhangfu", "qizi",
    # Places
    "zhongguo", "meiguo", "riben", "yingguo", "faguo", "deguo",
    "beijing", "shanghai", "guangzhou", "shenzhen", "chengdu",
    "xuexiao", "yiyuan", "shangdian", "fandian", "gongyuan",
    "tushuguan", "bowuguan", "jichang", "huochezhan", "yinhang",
    "bangongshi", "jiaoshi", "sushe", "canting", "kafeidian",
    # Food & drink
    "chifan", "heshui", "mianbao", "jidan", "niurou",
    "zhurou", "jirou", "shuiguo", "shucai", "mifan",
    "jiaozi", "miantiao", "doufu", "tangcu", "chao",
    "pijiu", "kafei", "hongcha", "lvcha", "guozhi",
    # Actions
    "shuijiao", "gongzuo", "xuexi", "dushu", "xiezi",
    "changge", "tiaowu", "youyong", "paobu", "dalanqiu",
    "zuofan", "xiyifu", "dasao", "kanshu", "tingge",
    "shangwang", "liaotian", "sanbu", "lvxing", "goumai",
    "lianxi", "kaoshi", "biye", "shangban", "xiaban",
    # Adjectives
    "gaoxing", "nanguo", "shengqi", "haipa", "jinzhang",
    "kuaile", "xingfu", "wuliao", "youqu", "mafan",
    "piaoliang", "keai", "congming", "yonggan", "nuli",
    "jiankang", "weida", "zhongyao", "jiandan", "fuza",
    "pianyi", "gui", "yuanl", "jin", "kuai", "man",
    # Time
    "jintian", "mingtian", "zuotian", "xianzai", "yihou",
    "yiqian", "zaoshang", "wanshang", "zhongwu", "xiawu",
    "shangwu", "meitian", "jingnian", "mingnian", "qunian",
    # Technology
    "dianhua", "diannao", "shouji", "wangluo", "ruanjian",
    "yingjian", "shuju", "chengxu", "wangzhan", "youxiang",
    # Nature
    "taiyang", "yueliang", "xingxing", "tianqi", "xiayu",
    "xiaxue", "guafeng", "yuntian", "qingtian",
    # Compound phrases
    "zhongwen", "yingwen", "riwen", "fawen", "dewen",
    "daxue", "zhongxue", "xiaoxue", "youeryuan",
    "gonggongqiche", "ditie", "chuzuche", "gongjiaocha",
    "chaoshi", "shichang", "gouwuzhongxin",
]

_CN_SUFFIXES = [
    "le", "de", "ma", "ba", "ne", "ya",
    "guo", "zhe", "men",
]

# --- English ---
_EN_BASE = [
    # Common words
    "hello", "goodbye", "please", "thank", "sorry",
    "welcome", "congratulations", "wonderful", "beautiful", "excellent",
    # Nouns
    "computer", "telephone", "internet", "language", "keyboard",
    "student", "teacher", "friend", "family", "people",
    "building", "company", "country", "government", "university",
    "morning", "evening", "tonight", "yesterday", "tomorrow",
    "restaurant", "hospital", "library", "museum", "airport",
    "weather", "sunshine", "rainbow", "mountain", "ocean",
    "kitchen", "bedroom", "bathroom", "garden", "office",
    "newspaper", "magazine", "television", "radio", "movie",
    "program", "software", "hardware", "database", "network",
    "science", "history", "mathematics", "literature", "philosophy",
    # Verbs
    "understand", "remember", "forget", "believe", "imagine",
    "consider", "discover", "explain", "improve", "describe",
    "continue", "develop", "provide", "require", "suggest",
    "practice", "exercise", "celebrate", "communicate", "organize",
    "travel", "explore", "adventure", "experience", "accomplish",
    # Adjectives
    "important", "different", "possible", "difficult", "necessary",
    "interesting", "dangerous", "comfortable", "traditional", "professional",
    "incredible", "remarkable", "significant", "independent", "responsible",
    "creative", "productive", "effective", "efficient", "authentic",
    # Adverbs
    "quickly", "slowly", "carefully", "already", "probably",
    "sometimes", "always", "never", "usually", "frequently",
    "absolutely", "definitely", "certainly", "obviously", "naturally",
    # Conjunctions & common
    "because", "although", "however", "therefore", "meanwhile",
    "furthermore", "nevertheless", "otherwise", "together", "between",
]

_EN_SUFFIXES = []  # unused, kept for reference


# Use real words only — reach 5000 by sampling with replacement across sentences
JAPANESE_POOL = list(_JP_BASE)
CHINESE_POOL = list(_CN_BASE)
ENGLISH_POOL = list(_EN_BASE)

# Very short words that are inherently ambiguous between languages
AMBIGUOUS_WORDS = {
    "shi", "ka", "ni", "mo", "to", "no", "me", "he", "an",
    "go", "ha", "mi", "ki", "ya", "ma", "ta", "na", "sa",
    "de", "ba", "ne", "wa", "wo", "da", "le", "la", "ye",
    "fu", "gu", "ke", "se", "re", "ru",
}

# ═══════════════════════════════════════════════════════════════════════════
# SENTENCE BUILDERS
# ═══════════════════════════════════════════════════════════════════════════


def make_sentence(rng, words_with_lang, length=5):
    """Pick `length` random words from the given pool."""
    return [rng.choice(words_with_lang) for _ in range(length)]


def make_pure_sentences(rng, pool, lang, count=20, length=5):
    """Generate pure single-language sentences."""
    words_with_lang = [(w, lang) for w in pool]
    sentences = []
    for _ in range(count):
        sentences.append(make_sentence(rng, words_with_lang, length))
    return sentences


def make_switching_sentences(rng, pool1, lang1, pool2, lang2, count=15):
    """Generate sentences that switch language mid-sentence.

    Pattern: 2-3 words in lang1, then 2-3 words in lang2.
    """
    sentences = []
    for _ in range(count):
        n1 = rng.randint(2, 3)
        n2 = rng.randint(2, 3)
        sent = [(rng.choice(pool1), lang1) for _ in range(n1)]
        sent += [(rng.choice(pool2), lang2) for _ in range(n2)]
        sentences.append(sent)
    return sentences


def make_three_way_sentences(rng, count=15):
    """Generate sentences mixing all three languages."""
    all_pools = [
        (JAPANESE_POOL, "japanese"),
        (CHINESE_POOL, "chinese"),
        (ENGLISH_POOL, "english"),
    ]
    sentences = []
    for _ in range(count):
        sent = []
        # Pick 2 words from each language, then shuffle
        for pool, lang in all_pools:
            for _ in range(2):
                sent.append((rng.choice(pool), lang))
        rng.shuffle(sent)
        sentences.append(sent)
    return sentences


def make_random_soup(rng, count=100, length=5):
    """Fully random word soup — each word randomly from any language."""
    all_words = (
        [(w, "japanese") for w in JAPANESE_POOL] +
        [(w, "chinese") for w in CHINESE_POOL] +
        [(w, "english") for w in ENGLISH_POOL]
    )
    sentences = []
    for _ in range(count):
        sent = [rng.choice(all_words) for _ in range(length)]
        sentences.append(sent)
    return sentences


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


def run_sentences(det, sentences, label=""):
    """Run detection on a list of sentences, return accuracy stats."""
    correct = 0
    total = 0
    wrong_examples = []
    per_lang = {
        "japanese": {"correct": 0, "total": 0},
        "chinese": {"correct": 0, "total": 0},
        "english": {"correct": 0, "total": 0},
    }

    for sentence in sentences:
        for word, expected in sentence:
            if word in AMBIGUOUS_WORDS or len(word) <= 2:
                continue
            probs = det.detect(word)
            detected = max(probs, key=probs.get)
            total += 1
            per_lang[expected]["total"] += 1
            if detected == expected:
                correct += 1
                per_lang[expected]["correct"] += 1
            elif len(wrong_examples) < 20:
                wrong_examples.append((word, expected, detected))

    accuracy = correct / total if total > 0 else 0
    return {
        "label": label,
        "accuracy": accuracy,
        "correct": correct,
        "total": total,
        "per_lang": per_lang,
        "wrong_examples": wrong_examples,
    }


# ═══════════════════════════════════════════════════════════════════════════
# TEST CLASSES
# ═══════════════════════════════════════════════════════════════════════════


class TestPureSessions(unittest.TestCase):
    """Test pure single-language sessions (high accuracy expected)."""

    SEED = 42

    @classmethod
    def setUpClass(cls):
        f = get_fixtures()
        cls.det = f["det"]

    def test_pure_chinese(self):
        """~400 pure Chinese words."""
        rng = random.Random(self.SEED)
        sentences = make_pure_sentences(rng, CHINESE_POOL, "chinese", count=80, length=5)
        result = run_sentences(self.det, sentences, "Pure Chinese")
        # CN-JP confusion is inherent: many pinyin words look like romaji
        self.assertGreaterEqual(result["accuracy"], 0.70,
                                f"Pure CN: {result['accuracy']:.0%} ({result['correct']}/{result['total']})\n"
                                f"Wrong: {result['wrong_examples'][:5]}")

    def test_pure_english(self):
        """~400 pure English words."""
        rng = random.Random(self.SEED + 1)
        sentences = make_pure_sentences(rng, ENGLISH_POOL, "english", count=80, length=5)
        result = run_sentences(self.det, sentences, "Pure English")
        self.assertGreaterEqual(result["accuracy"], 0.80,
                                f"Pure EN: {result['accuracy']:.0%} ({result['correct']}/{result['total']})\n"
                                f"Wrong: {result['wrong_examples'][:5]}")

    def test_pure_japanese(self):
        """~400 pure Japanese words."""
        rng = random.Random(self.SEED + 2)
        sentences = make_pure_sentences(rng, JAPANESE_POOL, "japanese", count=80, length=5)
        result = run_sentences(self.det, sentences, "Pure Japanese")
        self.assertGreaterEqual(result["accuracy"], 0.80,
                                f"Pure JP: {result['accuracy']:.0%} ({result['correct']}/{result['total']})\n"
                                f"Wrong: {result['wrong_examples'][:5]}")


class TestLanguageSwitching(unittest.TestCase):
    """Test switching between language pairs."""

    SEED = 100

    @classmethod
    def setUpClass(cls):
        f = get_fixtures()
        cls.det = f["det"]

    def test_chinese_then_english(self):
        """Chinese → English switching."""
        rng = random.Random(self.SEED)
        sentences = make_switching_sentences(
            rng, CHINESE_POOL, "chinese", ENGLISH_POOL, "english", count=50
        )
        result = run_sentences(self.det, sentences, "CN→EN")
        self.assertGreaterEqual(result["accuracy"], 0.75,
                                f"CN→EN: {result['accuracy']:.0%}\nWrong: {result['wrong_examples'][:5]}")

    def test_japanese_then_english(self):
        """Japanese → English switching."""
        rng = random.Random(self.SEED + 1)
        sentences = make_switching_sentences(
            rng, JAPANESE_POOL, "japanese", ENGLISH_POOL, "english", count=50
        )
        result = run_sentences(self.det, sentences, "JP→EN")
        self.assertGreaterEqual(result["accuracy"], 0.75,
                                f"JP→EN: {result['accuracy']:.0%}\nWrong: {result['wrong_examples'][:5]}")

    def test_chinese_then_japanese(self):
        """Chinese → Japanese switching."""
        rng = random.Random(self.SEED + 2)
        sentences = make_switching_sentences(
            rng, CHINESE_POOL, "chinese", JAPANESE_POOL, "japanese", count=50
        )
        result = run_sentences(self.det, sentences, "CN→JP")
        self.assertGreaterEqual(result["accuracy"], 0.70,
                                f"CN→JP: {result['accuracy']:.0%}\nWrong: {result['wrong_examples'][:5]}")

    def test_three_way_mixed(self):
        """All three languages interleaved."""
        rng = random.Random(self.SEED + 3)
        sentences = make_three_way_sentences(rng, count=50)
        result = run_sentences(self.det, sentences, "Three-way")
        self.assertGreaterEqual(result["accuracy"], 0.70,
                                f"Three-way: {result['accuracy']:.0%}\nWrong: {result['wrong_examples'][:5]}")


class TestRandomSoup5000(unittest.TestCase):
    """5000+ word random soup test."""

    SEED = 200

    @classmethod
    def setUpClass(cls):
        f = get_fixtures()
        cls.det = f["det"]

    def test_5000_random_words(self):
        """5000+ words randomly drawn from all languages."""
        rng = random.Random(self.SEED)
        # 1000 sentences × 5 words = 5000 words
        sentences = make_random_soup(rng, count=1000, length=5)

        total_words = sum(len(s) for s in sentences)
        self.assertGreaterEqual(total_words, 5000,
                                f"Expected 5000+ words, got {total_words}")

        start = time.time()
        result = run_sentences(self.det, sentences, "5000-word soup")
        elapsed = time.time() - start

        # Print detailed results
        print(f"\n  === 5000-Word Stress Test ===")
        print(f"  Total words tested: {result['total']} (excluding ambiguous)")
        print(f"  Overall accuracy:   {result['accuracy']:.1%} ({result['correct']}/{result['total']})")
        print(f"  Time:               {elapsed:.2f}s ({elapsed/result['total']*1000:.2f}ms per word)")
        print(f"  Per-language:")
        for lang in ["japanese", "chinese", "english"]:
            pl = result["per_lang"][lang]
            acc = pl["correct"] / pl["total"] if pl["total"] > 0 else 0
            print(f"    {lang:>10}: {acc:>5.1%} ({pl['correct']}/{pl['total']})")
        if result["wrong_examples"]:
            print(f"  Sample misclassifications:")
            for word, expected, got in result["wrong_examples"][:10]:
                print(f"    '{word}' expected={expected} got={got}")

        self.assertGreaterEqual(result["accuracy"], 0.75,
                                f"5000-word soup: {result['accuracy']:.0%}")


class TestConfusionAtScale(unittest.TestCase):
    """Large-scale confusion matrix."""

    SEED = 300

    @classmethod
    def setUpClass(cls):
        f = get_fixtures()
        cls.det = f["det"]

    def test_scaled_confusion_matrix(self):
        """Full confusion matrix over all real vocabulary."""
        rng = random.Random(self.SEED)

        pools = {
            "japanese": JAPANESE_POOL[:],
            "chinese": CHINESE_POOL[:],
            "english": ENGLISH_POOL[:],
        }

        confusion = {
            true: {"japanese": 0, "chinese": 0, "english": 0}
            for true in ["japanese", "chinese", "english"]
        }
        tested = 0

        for true_lang, words in pools.items():
            rng.shuffle(words)
            for word in words:
                if word in AMBIGUOUS_WORDS or len(word) <= 2:
                    continue
                probs = self.det.detect(word)
                predicted = max(probs, key=probs.get)
                confusion[true_lang][predicted] += 1
                tested += 1

        print(f"\n  === Confusion Matrix ({tested} words) ===")
        print(f"  {'':>12} {'JP pred':>8} {'CN pred':>8} {'EN pred':>8} {'Accuracy':>10}")
        for true_lang in ["japanese", "chinese", "english"]:
            row = confusion[true_lang]
            total = sum(row.values())
            correct = row[true_lang]
            acc = correct / total if total > 0 else 0
            print(f"  {true_lang:>12} {row['japanese']:>8} {row['chinese']:>8} "
                  f"{row['english']:>8} {acc:>9.0%}")

        # Per-language minimum
        for true_lang in ["japanese", "chinese", "english"]:
            row = confusion[true_lang]
            total = sum(row.values())
            correct = row[true_lang]
            accuracy = correct / total if total > 0 else 0
            self.assertGreaterEqual(
                accuracy, 0.70,
                f"{true_lang} accuracy {accuracy:.0%} below 70%: {row}"
            )


class TestSentencePatterns(unittest.TestCase):
    """Test specific sentence patterns that mimic real usage."""

    SEED = 400

    @classmethod
    def setUpClass(cls):
        f = get_fixtures()
        cls.det = f["det"]

    def test_cn_en_cn_en_alternating(self):
        """Alternating: one Chinese word, one English word, repeat."""
        rng = random.Random(self.SEED)
        sentences = []
        for _ in range(50):
            sent = []
            for _ in range(3):
                sent.append((rng.choice(CHINESE_POOL), "chinese"))
                sent.append((rng.choice(ENGLISH_POOL), "english"))
            sentences.append(sent)

        result = run_sentences(self.det, sentences, "CN-EN alternating")
        self.assertGreaterEqual(result["accuracy"], 0.75)

    def test_jp_cn_jp_cn_alternating(self):
        """Alternating: one Japanese word, one Chinese word, repeat."""
        rng = random.Random(self.SEED + 1)
        sentences = []
        for _ in range(50):
            sent = []
            for _ in range(3):
                sent.append((rng.choice(JAPANESE_POOL), "japanese"))
                sent.append((rng.choice(CHINESE_POOL), "chinese"))
            sentences.append(sent)

        result = run_sentences(self.det, sentences, "JP-CN alternating")
        # JP-CN is hardest due to shared romanization patterns
        self.assertGreaterEqual(result["accuracy"], 0.65)

    def test_long_chinese_passage(self):
        """50 consecutive Chinese words (paragraph)."""
        rng = random.Random(self.SEED + 2)
        sentences = make_pure_sentences(rng, CHINESE_POOL, "chinese", count=10, length=50)
        result = run_sentences(self.det, sentences, "Long CN passage")
        self.assertGreaterEqual(result["accuracy"], 0.70)

    def test_long_japanese_passage(self):
        """50 consecutive Japanese words (paragraph)."""
        rng = random.Random(self.SEED + 3)
        sentences = make_pure_sentences(rng, JAPANESE_POOL, "japanese", count=10, length=50)
        result = run_sentences(self.det, sentences, "Long JP passage")
        self.assertGreaterEqual(result["accuracy"], 0.80)

    def test_long_english_passage(self):
        """50 consecutive English words (paragraph)."""
        rng = random.Random(self.SEED + 4)
        sentences = make_pure_sentences(rng, ENGLISH_POOL, "english", count=10, length=50)
        result = run_sentences(self.det, sentences, "Long EN passage")
        self.assertGreaterEqual(result["accuracy"], 0.80)


# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("Loading dictionaries...")
    get_fixtures()

    total_vocab = len(set(JAPANESE_POOL)) + len(set(CHINESE_POOL)) + len(set(ENGLISH_POOL))
    print(f"Vocabulary: {len(set(JAPANESE_POOL))} JP + {len(set(CHINESE_POOL))} CN + "
          f"{len(set(ENGLISH_POOL))} EN = {total_vocab} unique words")
    print("Running stress tests...\n")
    unittest.main(verbosity=2)
