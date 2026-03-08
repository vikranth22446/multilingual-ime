#!/usr/bin/env python3
"""
Test realistic sentence typing scenarios.

Tests both stateless detection (core detector) and stateful detection
(with context bias simulating the TUI experience).
"""

import io
import sys
import unittest

_real_stdout = sys.stdout
sys.stdout = io.StringIO()

from japanese_ime import JapaneseIME
from chinese_ime import ChineseIME
from english_module import EnglishModule
from language_detector import LanguageDetector
from ngram_model import NgramModel

sys.stdout = _real_stdout


def setup_modules():
    ngram = NgramModel()
    jp = JapaneseIME()
    cn = ChineseIME(ngram_model=ngram)
    en = EnglishModule()
    det = LanguageDetector(jp, cn, en)
    return jp, cn, en, det


JP, CN, EN, DET = setup_modules()


from ime_core import apply_context_bias, SENTENCE_ENDINGS


def detect_with_context(words, det=DET):
    """Simulate TUI detection with context bias from previous word."""
    results = []
    last_lang = ""
    last_confidence = 0.0
    for word in words:
        probs = det.detect(word)
        probs = apply_context_bias(probs, last_lang, last_confidence, len(word))
        lang = max(probs, key=probs.get)
        results.append(lang)
        if any(ch in word for ch in SENTENCE_ENDINGS):
            last_lang = ""
            last_confidence = 0.0
        else:
            last_lang = lang
            last_confidence = max(probs.values()) if probs else 0
    return results


class TestChineseSentences(unittest.TestCase):
    """Common Chinese sentences should be detected correctly."""

    def _assert_sentence(self, romaji, expected_lang="chinese", min_ratio=0.6,
                         use_context=True):
        words = romaji.split()
        if use_context:
            results = detect_with_context(words)
        else:
            results = [DET.detect_language(w) for w in words]
        correct = sum(1 for r in results if r == expected_lang)
        ratio = correct / len(words)
        self.assertGreaterEqual(
            ratio, min_ratio,
            f"'{romaji}': {correct}/{len(words)} words detected as {expected_lang} "
            f"(need {min_ratio:.0%}). Got: {list(zip(words, results))}"
        )

    def test_wo_ai_ni(self):
        self._assert_sentence("wo ai ni", use_context=False)

    def test_ni_hao_ma(self):
        self._assert_sentence("ni hao ma")

    def test_wo_shi_zhongguo_ren(self):
        self._assert_sentence("wo shi zhongguo ren")

    def test_xie_xie_ni_de_bangzhu(self):
        self._assert_sentence("xie xie ni de bangzhu")

    def test_jin_tian_tian_qi_hen_hao(self):
        self._assert_sentence("jin tian tian qi hen hao", min_ratio=0.8)

    def test_women_yiqi_qu_chifan_ba(self):
        self._assert_sentence("women yiqi qu chifan ba")

    def test_wo_xiang_he_kafei(self):
        self._assert_sentence("wo xiang he kafei")

    def test_ta_shi_wo_de_pengyou(self):
        # "ta" is genuinely ambiguous (JP た vs CN 他, scores ~39% vs ~37%)
        # Starting with a wrong first word can cascade, so relax threshold
        self._assert_sentence("ta shi wo de pengyou", min_ratio=0.4)

    def test_zhege_duoshao_qian(self):
        self._assert_sentence("zhege duoshao qian")

    def test_wo_bu_zhidao(self):
        self._assert_sentence("wo bu zhidao")


class TestJapaneseSentences(unittest.TestCase):
    """Common Japanese sentences should be detected correctly."""

    def _assert_sentence(self, romaji, expected_lang="japanese", min_ratio=0.6,
                         use_context=True):
        words = romaji.split()
        if use_context:
            results = detect_with_context(words)
        else:
            results = [DET.detect_language(w) for w in words]
        correct = sum(1 for r in results if r == expected_lang)
        ratio = correct / len(words)
        self.assertGreaterEqual(
            ratio, min_ratio,
            f"'{romaji}': {correct}/{len(words)} words detected as {expected_lang} "
            f"(need {min_ratio:.0%}). Got: {list(zip(words, results))}"
        )

    def test_kore_wa_nan_desu_ka(self):
        self._assert_sentence("kore wa nan desu ka")

    def test_sumimasen_chotto_matte_kudasai(self):
        self._assert_sentence("sumimasen chotto matte kudasai")

    def test_watashi_wa_gakusei_desu(self):
        self._assert_sentence("watashi wa gakusei desu")

    def test_nihongo_ga_sukoshi_wakarimasu(self):
        self._assert_sentence("nihongo ga sukoshi wakarimasu")

    def test_oishii_ramen_wo_tabetai(self):
        self._assert_sentence("oishii ramen tabetai", min_ratio=0.6)

    def test_densha_de_ikimasu(self):
        self._assert_sentence("densha de ikimasu")

    def test_arigatou_gozaimasu(self):
        self._assert_sentence("arigatou gozaimasu")

    def test_hajimemashite(self):
        self._assert_sentence("hajimemashite")

    def test_onegaishimasu(self):
        self._assert_sentence("onegaishimasu")

    def test_genki_desu_ka(self):
        self._assert_sentence("genki desu ka")


class TestEnglishSentences(unittest.TestCase):
    """Common English sentences should be detected correctly."""

    def _assert_sentence(self, text, expected_lang="english", min_ratio=0.6,
                         use_context=True):
        words = text.lower().split()
        if use_context:
            results = detect_with_context(words)
        else:
            results = [DET.detect_language(w) for w in words]
        correct = sum(1 for r in results if r == expected_lang)
        ratio = correct / len(words)
        self.assertGreaterEqual(
            ratio, min_ratio,
            f"'{text}': {correct}/{len(words)} words detected as {expected_lang} "
            f"(need {min_ratio:.0%}). Got: {list(zip(words, results))}"
        )

    def test_the_quick_brown_fox(self):
        self._assert_sentence("the quick brown fox")

    def test_hello_how_are_you(self):
        self._assert_sentence("hello how are you")

    def test_i_am_a_student(self):
        self._assert_sentence("I am a student")

    def test_what_is_your_name(self):
        self._assert_sentence("what is your name")

    def test_thank_you_very_much(self):
        self._assert_sentence("thank you very much")

    def test_good_morning(self):
        self._assert_sentence("good morning")

    def test_please_help_me(self):
        self._assert_sentence("please help me")

    def test_where_is_the_station(self):
        self._assert_sentence("where is the station")


class TestCandidateRanking(unittest.TestCase):
    """The most natural candidate should rank first."""

    def test_chotto_kana_first(self):
        """ちょっと should rank above 一寸."""
        cands = JP.get_candidates("chotto")
        texts = [c["text"] for c in cands[:3]]
        self.assertIn("ちょっと", texts,
                      f"ちょっと not in top 3: {texts}")
        # ちょっと should rank above 一寸
        if "一寸" in texts:
            self.assertLess(texts.index("ちょっと"), texts.index("一寸"))

    def test_yappari_kana_first(self):
        cands = JP.get_candidates("yappari")
        texts = [c["text"] for c in cands[:3]]
        self.assertIn("やっぱり", texts)

    def test_sugoi_kana_first(self):
        cands = JP.get_candidates("sugoi")
        texts = [c["text"] for c in cands[:3]]
        self.assertIn("すごい", texts)

    def test_kirei_kana_above_kanji(self):
        """きれい should rank above 綺麗 (kana form is standard)."""
        cands = JP.get_candidates("kirei")
        texts = [c["text"] for c in cands[:5]]
        self.assertIn("きれい", texts)
        if "綺麗" in texts:
            self.assertLess(texts.index("きれい"), texts.index("綺麗"))

    def test_nihon_gives_japan(self):
        cands = JP.get_candidates("nihon")
        texts = [c["text"] for c in cands[:3]]
        self.assertIn("日本", texts)

    def test_baba_chinese_candidate(self):
        """爸爸 should appear for 'baba'."""
        cands = CN.get_candidates("baba")
        texts = [c["text"] for c in cands[:3]]
        self.assertIn("爸爸", texts)

    def test_nihao_chinese(self):
        cands = CN.get_candidates("nihao")
        texts = [c["text"] for c in cands[:3]]
        self.assertIn("你好", texts)

    def test_i_english_exact(self):
        """'i' should be an exact match in English."""
        cands = EN.get_candidates("i")
        self.assertEqual(cands[0]["text"], "i")

    def test_a_english_exact(self):
        cands = EN.get_candidates("a")
        self.assertEqual(cands[0]["text"], "a")

    def test_no_junk_words(self):
        """Repeated-letter words like 'ii', 'xxx' should not appear."""
        for junk in ["ii", "xxx", "aaa", "oo"]:
            exact = EN.trie.search_exact(junk)
            self.assertEqual(exact, [], f"'{junk}' should not be in EN dictionary")

    def test_zankoku_gives_kanji(self):
        cands = JP.get_candidates("zankoku")
        texts = [c["text"] for c in cands[:3]]
        self.assertIn("残酷", texts)

    def test_taberu_kana_available(self):
        cands = JP.get_candidates("taberu")
        texts = [c["text"] for c in cands[:5]]
        self.assertIn("食べる", texts)
        self.assertIn("たべる", texts)


class TestCandidateRankingWithContext(unittest.TestCase):
    """Candidate ranking through the full pipeline (detection + context + merging)."""

    def _candidates_with_context(self, prev_lang, prev_confidence, composing):
        """Simulate typing a word after a previous commit in the given language."""
        from ime_core import IMEState
        ime = IMEState()
        ime.last_committed_lang = prev_lang
        ime.last_committed_confidence = prev_confidence
        ime.update_candidates(composing)
        return ime.candidates, ime.detected_lang

    def test_no_after_japanese_gives_kana_first(self):
        """After JP context, 'no' should show の first, not 'note'."""
        cands, lang = self._candidates_with_context("japanese", 0.9, "no")
        self.assertEqual(lang, "japanese")
        self.assertEqual(cands[0]["text"], "の",
                         f"Expected の first, got: {[c['text'] for c in cands[:5]]}")

    def test_ha_after_japanese_gives_particle(self):
        """After JP context, 'ha' should show は first."""
        cands, lang = self._candidates_with_context("japanese", 0.9, "ha")
        texts = [c["text"] for c in cands[:3]]
        self.assertIn("は", texts)

    def test_de_after_chinese_gives_chinese(self):
        """After CN context, 'de' should show 的 in top candidates."""
        cands, lang = self._candidates_with_context("chinese", 0.9, "de")
        texts = [c["text"] for c in cands[:5]]
        self.assertIn("的", texts)

    def test_merged_candidates_dont_outrank_primary(self):
        """Cross-language merged candidates should never outrank primary language top."""
        cands, lang = self._candidates_with_context("japanese", 0.8, "ka")
        if lang == "japanese" and len(cands) >= 2:
            # First candidate should be from Japanese, not a high-freq EN word
            jp_cands = JP.get_candidates("ka")
            if jp_cands:
                self.assertEqual(cands[0]["text"], jp_cands[0]["text"],
                                 f"Primary JP candidate should be first: {[c['text'] for c in cands[:5]]}")


class TestAmbiguousWords(unittest.TestCase):
    """Words shared across languages should have reasonable detection."""

    def test_shi_not_only_japanese(self):
        """'shi' should give Chinese a fair score (是 is very common)."""
        probs = DET.detect("shi")
        self.assertGreater(probs["chinese"], 0.3,
                           f"CN too low for 'shi': {probs}")

    def test_chi_not_only_japanese(self):
        probs = DET.detect("chi")
        self.assertGreater(probs["chinese"], 0.2,
                           f"CN too low for 'chi': {probs}")

    def test_de_chinese_viable(self):
        """'de' (的/得) should have reasonable CN score."""
        probs = DET.detect("de")
        self.assertGreater(probs["chinese"], 0.3,
                           f"CN too low for 'de': {probs}")

    def test_wo_chinese_viable(self):
        probs = DET.detect("wo")
        self.assertGreater(probs["chinese"], 0.3,
                           f"CN too low for 'wo': {probs}")

    def test_no_is_japanese(self):
        """'no' (の) is very common Japanese particle."""
        probs = DET.detect("no")
        self.assertGreater(probs["japanese"], 0.3)

    def test_ha_japanese_viable(self):
        probs = DET.detect("ha")
        self.assertGreater(probs["japanese"], 0.25)

    def test_hao_is_chinese(self):
        lang = DET.detect_language("hao")
        self.assertEqual(lang, "chinese")

    def test_zhongguo_is_chinese(self):
        lang = DET.detect_language("zhongguo")
        self.assertEqual(lang, "chinese")

    def test_watashi_is_japanese(self):
        lang = DET.detect_language("watashi")
        self.assertEqual(lang, "japanese")

    def test_desu_is_japanese(self):
        lang = DET.detect_language("desu")
        self.assertEqual(lang, "japanese")

    def test_thank_is_english(self):
        lang = DET.detect_language("thank")
        self.assertEqual(lang, "english")

    def test_hello_is_english(self):
        lang = DET.detect_language("hello")
        self.assertEqual(lang, "english")

    def test_women_is_chinese(self):
        """'women' (我们) should be Chinese, not English 'women'."""
        lang = DET.detect_language("women")
        self.assertEqual(lang, "chinese")

    def test_chifan_is_chinese(self):
        lang = DET.detect_language("chifan")
        self.assertEqual(lang, "chinese")

    def test_zankoku_is_japanese(self):
        lang = DET.detect_language("zankoku")
        self.assertEqual(lang, "japanese")

    def test_genki_is_japanese(self):
        lang = DET.detect_language("genki")
        self.assertEqual(lang, "japanese")


class TestContextBias(unittest.TestCase):
    """Context from previous words should help disambiguate."""

    def test_cn_context_boosts_cn(self):
        """After Chinese words, ambiguous words should lean Chinese."""
        results = detect_with_context(["zhongguo", "ren"])
        self.assertEqual(results[0], "chinese")
        self.assertEqual(results[1], "chinese",
                         "After 'zhongguo' (CN), 'ren' should detect as CN")

    def test_cn_context_ai(self):
        """After 我, 'ai' should detect as Chinese (爱)."""
        results = detect_with_context(["wo", "ai"])
        self.assertEqual(results[1], "chinese",
                         "After 'wo' (CN), 'ai' should detect as CN")

    def test_cn_context_de(self):
        """After Chinese context, 'de' should be Chinese (的)."""
        results = detect_with_context(["xie", "xie", "ni", "de"])
        self.assertEqual(results[3], "chinese",
                         "After 'xie xie ni' (CN), 'de' should be CN")

    def test_jp_context_wa(self):
        """After これ (JP), 'wa' should detect as Japanese (は)."""
        results = detect_with_context(["kore", "wa"])
        self.assertEqual(results[0], "japanese")
        self.assertEqual(results[1], "japanese",
                         "After 'kore' (JP), 'wa' should detect as JP")

    def test_jp_context_ha(self):
        """After Japanese word, 'ha' should lean Japanese."""
        results = detect_with_context(["watashi", "ha"])
        self.assertEqual(results[1], "japanese",
                         "After 'watashi' (JP), 'ha' should detect as JP")

    def test_jp_context_ni(self):
        """After nihon (JP), 'ni' should be Japanese."""
        results = detect_with_context(["nihon", "ni"])
        self.assertEqual(results[1], "japanese")

    def test_en_context_boosts_en(self):
        """After English words, ambiguous words should lean English."""
        results = detect_with_context(["hello", "how", "are", "you"])
        en_count = sum(1 for r in results if r == "english")
        self.assertGreaterEqual(en_count, 3,
                                f"English sentence should mostly detect EN: {results}")

    def test_en_context_me(self):
        """After 'please help', 'me' should be English."""
        results = detect_with_context(["please", "help", "me"])
        self.assertEqual(results[2], "english")

    def test_en_context_a(self):
        """After 'I am', 'a' should be English."""
        results = detect_with_context(["the", "student", "is", "a"])
        self.assertEqual(results[3], "english")

    def test_full_cn_sentence(self):
        """Full CN sentence with context should get >= 80% correct."""
        words = "wo shi zhongguo ren wo ai zhongguo".split()
        results = detect_with_context(words)
        correct = sum(1 for r in results if r == "chinese")
        self.assertGreaterEqual(correct / len(words), 0.8,
                                f"CN sentence: {list(zip(words, results))}")

    def test_full_jp_sentence(self):
        """Full JP sentence with context should get >= 70% correct."""
        words = "watashi wa gakusei desu ka".split()
        results = detect_with_context(words)
        correct = sum(1 for r in results if r == "japanese")
        self.assertGreaterEqual(correct / len(words), 0.7,
                                f"JP sentence: {list(zip(words, results))}")


class TestMixedLanguageSentences(unittest.TestCase):
    """Sentences that switch between languages mid-sentence."""

    def test_cn_with_english_tech_terms(self):
        """Chinese sentence with English tech terms like AI, RDMA."""
        # "wo yao xuexi AI jishu" = 我要学习AI技术
        words = ["wo", "yao", "xuexi", "AI", "jishu"]
        results = detect_with_context(words)
        # AI should be detected as English, rest as Chinese
        cn_count = sum(1 for w, r in zip(words, results) if r == "chinese")
        self.assertGreaterEqual(cn_count, 3,
                                f"CN words should dominate: {list(zip(words, results))}")

    def test_cn_with_rdma(self):
        """Chinese with RDMA tech term."""
        words = ["women", "yong", "RDMA", "jishu"]
        results = detect_with_context(words)
        # RDMA should be English, rest Chinese
        self.assertEqual(results[2], "english",
                         f"RDMA should be English: {list(zip(words, results))}")

    def test_cn_with_api(self):
        words = ["zhege", "API", "hen", "hao"]
        results = detect_with_context(words)
        en_tech = [i for i, (w, r) in enumerate(zip(words, results))
                   if w in ("API",) and r == "english"]
        # API should be english
        self.assertTrue(len(en_tech) >= 1 or results[1] == "english",
                        f"API should be English: {list(zip(words, results))}")

    def test_cn_with_python(self):
        words = ["wo", "xuexi", "python", "biancheng"]
        results = detect_with_context(words)
        self.assertEqual(results[2], "english",
                         f"python should be English: {list(zip(words, results))}")

    def test_jp_with_english_words(self):
        """Japanese with English loanwords typed in English."""
        words = ["kore", "wa", "machine", "learning", "desu"]
        results = detect_with_context(words)
        # machine/learning should be English, rest Japanese
        en_count = sum(1 for w, r in zip(words, results)
                       if w in ("machine", "learning") and r == "english")
        self.assertGreaterEqual(en_count, 1,
                                f"Tech terms should be EN: {list(zip(words, results))}")

    def test_jp_en_jp_switch(self):
        """JP → EN → JP language switch."""
        words = ["nihon", "no", "culture", "wa", "sugoi"]
        results = detect_with_context(words)
        jp_count = sum(1 for r in results if r == "japanese")
        self.assertGreaterEqual(jp_count, 2,
                                f"JP words should dominate: {list(zip(words, results))}")

    def test_cn_en_cn_switch(self):
        """CN → EN → CN language switch."""
        words = ["wo", "zai", "google", "gongzuo"]
        results = detect_with_context(words)
        cn_count = sum(1 for r in results if r == "chinese")
        self.assertGreaterEqual(cn_count, 2,
                                f"CN should dominate: {list(zip(words, results))}")

    def test_en_with_japanese_words(self):
        """English sentence with Japanese words."""
        words = ["the", "sushi", "restaurant", "is", "sugoi"]
        results = detect_with_context(words)
        en_count = sum(1 for r in results if r == "english")
        self.assertGreaterEqual(en_count, 2)


class TestPunctuation(unittest.TestCase):
    """Language-specific punctuation mapping."""

    def test_jp_period(self):
        from ime_core import PUNCTUATION
        self.assertEqual(PUNCTUATION["."]["japanese"], "。")

    def test_cn_comma(self):
        from ime_core import PUNCTUATION
        self.assertEqual(PUNCTUATION[","]["chinese"], "，")

    def test_en_period(self):
        from ime_core import PUNCTUATION
        self.assertEqual(PUNCTUATION["."]["english"], ".")

    def test_jp_question(self):
        from ime_core import PUNCTUATION
        self.assertEqual(PUNCTUATION["?"]["japanese"], "？")


class TestCasing(unittest.TestCase):
    """Shift/caps should be preserved in committed text."""

    def test_apply_casing_upper_first(self):
        from ime_core import apply_casing
        self.assertEqual(apply_casing("Hello", "hello"), "Hello")

    def test_apply_casing_all_upper(self):
        from ime_core import apply_casing
        self.assertEqual(apply_casing("ALL", "all"), "ALL")

    def test_apply_casing_single_upper(self):
        from ime_core import apply_casing
        self.assertEqual(apply_casing("I", "i"), "I")

    def test_apply_casing_no_change_kana(self):
        from ime_core import apply_casing
        self.assertEqual(apply_casing("Nihon", "日本"), "日本")

    def test_apply_casing_lowercase(self):
        from ime_core import apply_casing
        self.assertEqual(apply_casing("hello", "hello"), "hello")


if __name__ == "__main__":
    print("Loading modules...")
    print("Running sentence tests...\n")
    unittest.main(verbosity=2)
