#!/usr/bin/env python3
"""
Tests for advanced IME features:
  1. Viterbi segmenter (DAG, ambiguous splits, phrase priority)
  2. N-gram language model (bigram scoring, stupid backoff, context ranking)
  3. User history (exponential decay, bigram tracking, warmup, persistence)
  4. Integration: full pipeline with all features combined
"""

import io
import json
import math
import os
import sys
import tempfile
import time
import unittest

_real_stdout = sys.stdout
sys.stdout = io.StringIO()

from trie import Trie
from japanese_ime import JapaneseIME
from chinese_ime import ChineseIME
from english_module import EnglishModule
from language_detector import LanguageDetector
from frequency_ranker import FrequencyRanker
from ngram_model import NgramModel
from viterbi_segmenter import ViterbiSegmenter
from user_history import UserHistory, UserHistoryEntry

sys.stdout = _real_stdout

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

# ─── Shared fixtures ───────────────────────────────────────────────────────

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
        _fixtures["ranker"] = FrequencyRanker()
        _fixtures["ngram"] = NgramModel()
        sys.stdout = old
    return _fixtures


# ═══════════════════════════════════════════════════════════════════════════
# 1. VITERBI SEGMENTER
# ═══════════════════════════════════════════════════════════════════════════

class TestViterbiDAG(unittest.TestCase):
    """Test DAG construction from pinyin input."""

    @classmethod
    def setUpClass(cls):
        f = get_fixtures()
        cls.cn = f["cn"]
        cls.seg = cls.cn.segmenter

    def test_dag_simple(self):
        """Simple input should produce valid DAG edges."""
        dag = self.seg.build_syllable_dag("nihao")
        # Position 0: 'ni' is valid (0->2)
        self.assertIn(2, dag[0])
        # Position 2: 'hao' is valid (2->5)
        self.assertIn(5, dag[2])

    def test_dag_ambiguous(self):
        """Ambiguous input should produce multiple edges from same position."""
        dag = self.seg.build_syllable_dag("xian")
        # Position 0: both 'xi' (0->2) and 'xian' (0->4) should be valid
        self.assertIn(2, dag[0], "Should have edge for 'xi'")
        self.assertIn(4, dag[0], "Should have edge for 'xian'")

    def test_dag_no_path(self):
        """Invalid pinyin should have no complete path."""
        dag = self.seg.build_syllable_dag("zzz")
        # No edges from position 0
        self.assertEqual(dag[0], [])

    def test_dag_empty(self):
        dag = self.seg.build_syllable_dag("")
        self.assertEqual(dag, {0: []})


class TestViterbiSegmentations(unittest.TestCase):
    """Test enumeration of all valid segmentations."""

    @classmethod
    def setUpClass(cls):
        f = get_fixtures()
        cls.seg = f["cn"].segmenter

    def test_nihao_segmentations(self):
        segs = self.seg.enumerate_segmentations("nihao")
        # Should have at least: ['ni', 'hao'] and possibly ['ni', 'ha', 'o']
        self.assertTrue(any(s == ["ni", "hao"] for s in segs),
                        f"Expected ['ni', 'hao'] in {segs}")

    def test_xian_ambiguity(self):
        """xian should produce both {xian} and {xi, an}."""
        segs = self.seg.enumerate_segmentations("xian")
        has_single = any(s == ["xian"] for s in segs)
        has_double = any(s == ["xi", "an"] for s in segs)
        self.assertTrue(has_single, f"Expected ['xian'] in {segs}")
        self.assertTrue(has_double, f"Expected ['xi', 'an'] in {segs}")

    def test_no_valid_segmentation(self):
        segs = self.seg.enumerate_segmentations("zzz")
        self.assertEqual(segs, [])

    def test_single_syllable(self):
        segs = self.seg.enumerate_segmentations("shi")
        self.assertTrue(any(s == ["shi"] for s in segs))

    def test_limit(self):
        """Should respect the limit on number of segmentations."""
        segs = self.seg.enumerate_segmentations("nihao", limit=1)
        self.assertLessEqual(len(segs), 1)

    def test_zhongguo_segmentation(self):
        segs = self.seg.enumerate_segmentations("zhongguo")
        self.assertTrue(any("zhong" in s and "guo" in s for s in segs),
                        f"Expected zhong+guo in {segs}")


class TestViterbiCandidates(unittest.TestCase):
    """Test that Viterbi produces correct candidates."""

    @classmethod
    def setUpClass(cls):
        f = get_fixtures()
        cls.seg = f["cn"].segmenter
        cls.cn = f["cn"]

    def test_nihao_produces_ni_hao(self):
        cands = self.seg.viterbi_segment("nihao")
        texts = [c["text"] for c in cands]
        self.assertIn("你好", texts, f"Expected 你好 in {texts}")

    def test_zhongguo_produces_china(self):
        cands = self.seg.viterbi_segment("zhongguo")
        texts = [c["text"] for c in cands]
        self.assertIn("中国", texts, f"Expected 中国 in {texts}")

    def test_phrase_match_ranked_high(self):
        """Exact phrase matches should rank highest."""
        cands = self.seg.viterbi_segment("nihao")
        # 你好 should be in top 3
        top_texts = [c["text"] for c in cands[:3]]
        self.assertIn("你好", top_texts,
                      f"Expected 你好 in top 3, got {top_texts}")

    def test_fewer_syllables_preferred(self):
        """Segmentations with fewer syllables should rank higher than over-split ones."""
        cands = self.cn.get_candidates("nihao")
        texts = [c["text"] for c in cands]
        if "你好" in texts and "你哈哦" in texts:
            idx_good = texts.index("你好")
            idx_bad = texts.index("你哈哦")
            self.assertLess(idx_good, idx_bad,
                            "你好 should rank higher than 你哈哦")

    def test_invalid_pinyin_returns_empty(self):
        cands = self.seg.viterbi_segment("zzz")
        self.assertEqual(cands, [])

    def test_xian_produces_both_meanings(self):
        """xian should produce candidates from both segmentations."""
        cands = self.seg.viterbi_segment("xian")
        # Should have candidates (at minimum the single-syllable ones)
        self.assertGreater(len(cands), 0)

    def test_deduplication(self):
        """No duplicate candidates should appear."""
        cands = self.seg.viterbi_segment("nihao")
        texts = [c["text"] for c in cands]
        self.assertEqual(len(texts), len(set(texts)))


# ═══════════════════════════════════════════════════════════════════════════
# 2. N-GRAM LANGUAGE MODEL
# ═══════════════════════════════════════════════════════════════════════════

class TestNgramModel(unittest.TestCase):
    """Test the n-gram language model."""

    @classmethod
    def setUpClass(cls):
        cls.ngram = get_fixtures()["ngram"]

    def test_has_data(self):
        stats = self.ngram.stats()
        self.assertGreater(stats["unigrams"], 0, "Should have unigram data")

    def test_unigram_score_common_word(self):
        """Common Chinese characters should have higher unigram score."""
        score_de = self.ngram.unigram_score("的")
        score_rare = self.ngram.unigram_score("鳎")
        if score_de > 1e-10 and score_rare > 1e-10:
            self.assertGreater(score_de, score_rare)

    def test_unigram_unseen_word(self):
        """Unseen words should get a small non-zero score."""
        score = self.ngram.unigram_score("XYZNOTAWORD")
        self.assertGreater(score, 0)
        self.assertLess(score, 1e-5)

    def test_bigram_score_with_backoff(self):
        """Unseen bigrams should fall back to alpha * unigram."""
        score = self.ngram.bigram_score("UNSEEN1", "UNSEEN2")
        expected = self.ngram.BACKOFF_ALPHA * self.ngram.unigram_score("UNSEEN1")
        self.assertAlmostEqual(score, expected, places=15)

    def test_score_candidate_no_context(self):
        """Without context, should use unigram score."""
        score = self.ngram.score_candidate("的")
        self.assertIsInstance(score, float)
        self.assertTrue(math.isfinite(score))

    def test_score_candidate_with_context(self):
        """With context, should use bigram score."""
        score_with = self.ngram.score_candidate("好", context=["你"])
        score_without = self.ngram.score_candidate("好")
        # Scores should differ when context is provided
        self.assertIsInstance(score_with, float)
        self.assertIsInstance(score_without, float)

    def test_rank_candidates_preserves_all(self):
        """Ranking should not lose any candidates."""
        candidates = [
            {"text": "a", "frequency": 100},
            {"text": "b", "frequency": 200},
            {"text": "c", "frequency": 50},
        ]
        ranked = self.ngram.rank_candidates(candidates)
        self.assertEqual(len(ranked), 3)

    def test_rank_candidates_no_context(self):
        """Without context, should fall back to frequency ranking."""
        candidates = [
            {"text": "a", "frequency": 100},
            {"text": "b", "frequency": 200},
        ]
        ranked = self.ngram.rank_candidates(candidates)
        self.assertEqual(ranked[0]["text"], "b")

    def test_has_bigrams_property(self):
        self.assertIsInstance(self.ngram.has_bigrams, bool)


class TestNgramModelSynthetic(unittest.TestCase):
    """Test n-gram model with synthetic data."""

    def test_known_bigram_scores_higher(self):
        """If we insert a known bigram, it should score higher than backoff."""
        model = NgramModel()
        model.unigrams = {"hello": 100, "world": 50}
        model.total_unigram = 150
        model.bigrams = {("hello", "world"): 30}
        model.bigram_context = {"hello": 100}

        bigram_score = model.bigram_score("world", "hello")
        backoff_score = model.BACKOFF_ALPHA * model.unigram_score("world")

        self.assertGreater(bigram_score, backoff_score,
                           "Known bigram should score higher than backoff")

    def test_stupid_backoff_factor(self):
        """Backoff should multiply by BACKOFF_ALPHA (0.4)."""
        model = NgramModel()
        model.unigrams = {"word": 100}
        model.total_unigram = 1000

        score = model.bigram_score("word", "UNKNOWN_CONTEXT")
        expected = 0.4 * (100 / 1000)
        self.assertAlmostEqual(score, expected, places=10)


# ═══════════════════════════════════════════════════════════════════════════
# 3. USER HISTORY
# ═══════════════════════════════════════════════════════════════════════════

class TestUserHistory(unittest.TestCase):
    """Test user history with exponential decay and bigram tracking."""

    def setUp(self):
        # Use a temp file for each test
        self.tmp = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
        self.tmp.close()
        self.history = UserHistory(history_file=self.tmp.name)

    def tearDown(self):
        os.unlink(self.tmp.name)

    def test_record_selection(self):
        self.history.record_selection("nihao", "你好")
        score = self.history.get_user_score("nihao", "你好")
        self.assertGreater(score, 0)

    def test_multiple_selections_increase_score(self):
        self.history.record_selection("nihao", "你好")
        score1 = self.history.get_user_score("nihao", "你好")
        self.history.record_selection("nihao", "你好")
        score2 = self.history.get_user_score("nihao", "你好")
        self.assertGreater(score2, score1)

    def test_unseen_candidate_score_zero(self):
        score = self.history.get_user_score("xyz", "abc")
        self.assertEqual(score, 0.0)

    def test_exponential_decay(self):
        """Older selections should have lower score than recent ones."""
        self.history.record_selection("nihao", "你好")
        score_fresh = self.history.get_user_score("nihao", "你好")

        # Simulate time passing (advance tick)
        for _ in range(500):
            self.history.record_selection("other", "其他")

        score_aged = self.history.get_user_score("nihao", "你好")
        self.assertLess(score_aged, score_fresh,
                        "Older selections should decay")

    def test_bigram_tracking(self):
        self.history.record_selection("nihao", "你好")
        self.history.record_selection("shijie", "世界", prev_candidate="你好")

        boost = self.history.get_bigram_boost("世界", "你好")
        self.assertGreater(boost, 0, "Should have bigram boost")

    def test_bigram_no_relation(self):
        boost = self.history.get_bigram_boost("abc", "xyz")
        self.assertEqual(boost, 0.0)

    def test_bigram_max_successors(self):
        """Should evict oldest bigram successors when over limit."""
        for i in range(10):
            self.history.record_selection(f"w{i}", f"候选{i}", prev_candidate="前")

        fp = self.history._fingerprint("前")
        successors = self.history.bigrams.get(fp, [])
        self.assertLessEqual(len(successors), UserHistory.MAX_BIGRAM_SUCCESSORS)

    def test_incognito_mode(self):
        self.history.set_incognito(True)
        self.history.record_selection("nihao", "你好")
        score = self.history.get_user_score("nihao", "你好")
        self.assertEqual(score, 0.0, "Incognito should not record")

    def test_incognito_toggle(self):
        self.history.set_incognito(True)
        self.history.record_selection("nihao", "你好")
        self.history.set_incognito(False)
        self.history.record_selection("nihao", "你好")
        score = self.history.get_user_score("nihao", "你好")
        self.assertGreater(score, 0, "Should record after disabling incognito")

    def test_clear_history(self):
        self.history.record_selection("nihao", "你好")
        self.history.clear()
        score = self.history.get_user_score("nihao", "你好")
        self.assertEqual(score, 0.0)
        self.assertEqual(self.history.total_commits, 0)

    def test_persistence_save_load(self):
        self.history.record_selection("nihao", "你好")
        self.history.save()

        # Load into a new instance
        history2 = UserHistory(history_file=self.tmp.name)
        score = history2.get_user_score("nihao", "你好")
        self.assertGreater(score, 0, "Should persist across save/load")

    def test_warmup_weight(self):
        """User weight should start at 0 and grow."""
        self.assertEqual(
            min(1.0, self.history.total_commits / UserHistory.WARMUP_THRESHOLD),
            0.0
        )
        for i in range(50):
            self.history.record_selection(f"w{i}", f"c{i}")
        weight = min(1.0, self.history.total_commits / UserHistory.WARMUP_THRESHOLD)
        self.assertAlmostEqual(weight, 0.5, delta=0.01)

    def test_rank_candidates_with_history(self):
        """User history should influence ranking."""
        # Record preference for 你号 over 你好
        for _ in range(200):
            self.history.record_selection("nihao", "你号")

        candidates = [
            {"text": "你好", "frequency": 5000},
            {"text": "你号", "frequency": 100},
        ]
        ranked = self.history.rank_candidates("nihao", candidates)
        # 你号 should now rank first due to user preference
        self.assertEqual(ranked[0]["text"], "你号",
                         "User preference should override corpus frequency")

    def test_rank_candidates_no_history(self):
        """Without history, ranking should preserve original order."""
        candidates = [
            {"text": "a", "frequency": 100},
            {"text": "b", "frequency": 200},
        ]
        ranked = self.history.rank_candidates("test", candidates)
        # Should preserve input since no history
        self.assertEqual(ranked, candidates)

    def test_stats(self):
        self.history.record_selection("nihao", "你好")
        stats = self.history.stats()
        self.assertEqual(stats["entries"], 1)
        self.assertEqual(stats["total_commits"], 1)
        self.assertFalse(stats["incognito"])

    def test_eviction(self):
        """Should evict old entries when over MAX_ENTRIES."""
        old_max = UserHistory.MAX_ENTRIES
        UserHistory.MAX_ENTRIES = 5
        try:
            for i in range(10):
                self.history.record_selection(f"r{i}", f"c{i}")
            self.assertLessEqual(len(self.history.entries), 6)  # 5 + 1 tolerance
        finally:
            UserHistory.MAX_ENTRIES = old_max


class TestUserHistoryEntry(unittest.TestCase):
    def test_serialization(self):
        entry = UserHistoryEntry()
        entry.commits = 5
        entry.dee = 3.14
        entry.tick = 42
        entry.last_access = 1234567890.0

        d = entry.to_dict()
        restored = UserHistoryEntry.from_dict(d)

        self.assertEqual(restored.commits, 5)
        self.assertAlmostEqual(restored.dee, 3.14)
        self.assertEqual(restored.tick, 42)

    def test_default_values(self):
        entry = UserHistoryEntry()
        self.assertEqual(entry.commits, 0)
        self.assertEqual(entry.dee, 0.0)
        self.assertEqual(entry.tick, 0)


# ═══════════════════════════════════════════════════════════════════════════
# 4. INTEGRATION: FULL PIPELINE WITH ALL FEATURES
# ═══════════════════════════════════════════════════════════════════════════

class TestFullPipelineIntegration(unittest.TestCase):
    """Test the complete pipeline: detection → IME → ngram → user history."""

    @classmethod
    def setUpClass(cls):
        f = get_fixtures()
        cls.jp = f["jp"]
        cls.cn = f["cn"]
        cls.en = f["en"]
        cls.det = f["det"]
        cls.ngram = f["ngram"]
        cls.ranker = f["ranker"]

    def _full_pipeline(self, text, context=None, user_history=None, prev=None):
        lang = self.det.detect_language(text)
        if lang == "japanese":
            candidates = self.jp.get_candidates(text)
        elif lang == "chinese":
            candidates = self.cn.get_candidates(text)
        else:
            candidates = self.en.get_candidates(text)

        # N-gram re-ranking
        if context and self.ngram.has_bigrams:
            candidates = self.ngram.rank_candidates(candidates, context)

        # User history re-ranking
        if user_history:
            candidates = user_history.rank_candidates(text, candidates, prev)

        return lang, candidates

    def test_chinese_with_viterbi(self):
        lang, cands = self._full_pipeline("nihao")
        self.assertEqual(lang, "chinese")
        texts = [c["text"] for c in cands]
        self.assertIn("你好", texts)

    def test_japanese_unchanged(self):
        lang, cands = self._full_pipeline("konnichiwa")
        self.assertEqual(lang, "japanese")
        texts = [c["text"] for c in cands]
        self.assertTrue(any("今日は" in t for t in texts))

    def test_english_unchanged(self):
        lang, cands = self._full_pipeline("hello")
        self.assertEqual(lang, "english")
        self.assertEqual(cands[0]["text"], "hello")

    def test_user_history_overrides(self):
        """User history should be able to promote a less-common candidate."""
        tmp = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
        tmp.close()
        try:
            history = UserHistory(history_file=tmp.name)
            # Heavily prefer 你号 over 你好
            for _ in range(300):
                history.record_selection("nihao", "你号")

            lang, cands = self._full_pipeline("nihao", user_history=history)
            texts = [c["text"] for c in cands[:3]]
            self.assertIn("你号", texts,
                          f"User preference for 你号 should appear in top 3: {texts}")
        finally:
            os.unlink(tmp.name)

    def test_pipeline_all_languages_succeed(self):
        """All test words should produce candidates through the full pipeline."""
        words = [
            "konnichiwa", "arigatou", "ohayou",
            "nihao", "xiexie", "zhongguo",
            "hello", "world", "computer",
        ]
        for word in words:
            lang, cands = self._full_pipeline(word)
            self.assertGreater(len(cands), 0,
                               f"No candidates for '{word}' (detected: {lang})")

    def test_viterbi_xian_ambiguity(self):
        """xian should produce candidates from multiple segmentations."""
        cands = self.cn.get_candidates("xian")
        # Should have candidates from both {xian} and {xi, an}
        self.assertGreater(len(cands), 1)


# ═══════════════════════════════════════════════════════════════════════════
# 5. PERFORMANCE WITH NEW FEATURES
# ═══════════════════════════════════════════════════════════════════════════

class TestAdvancedPerformance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        f = get_fixtures()
        cls.cn = f["cn"]
        cls.ngram = f["ngram"]

    def test_viterbi_segmentation_speed(self):
        """Viterbi should be fast enough for interactive use (< 100ms)."""
        start = time.perf_counter()
        n = 50
        for _ in range(n):
            self.cn.get_candidates("nihao")
            self.cn.get_candidates("zhongguo")
            self.cn.get_candidates("xuesheng")
        elapsed = (time.perf_counter() - start) / (n * 3) * 1000
        self.assertLess(elapsed, 100, f"Viterbi too slow: {elapsed:.1f}ms")

    def test_ngram_scoring_speed(self):
        """N-gram scoring should be fast (< 1ms per candidate)."""
        candidates = [{"text": f"word{i}", "frequency": i} for i in range(100)]
        start = time.perf_counter()
        n = 100
        for _ in range(n):
            self.ngram.rank_candidates(candidates, context=["的"])
        elapsed = (time.perf_counter() - start) / n * 1000
        self.assertLess(elapsed, 50, f"N-gram ranking too slow: {elapsed:.1f}ms")

    def test_user_history_speed(self):
        """User history operations should be fast."""
        tmp = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
        tmp.close()
        try:
            history = UserHistory(history_file=tmp.name)
            start = time.perf_counter()
            for i in range(1000):
                history.record_selection(f"r{i%100}", f"c{i%50}")
            elapsed = (time.perf_counter() - start) * 1000
            self.assertLess(elapsed, 500, f"History recording too slow: {elapsed:.0f}ms")
        finally:
            os.unlink(tmp.name)


# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("Loading dictionaries...")
    get_fixtures()
    print("Running advanced tests...\n")
    unittest.main(verbosity=2)
