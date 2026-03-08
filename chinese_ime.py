"""Chinese IME: converts pinyin input to hanzi candidates.

Uses Viterbi-based segmentation (DAG of all valid syllable splits)
instead of greedy longest-match, combined with n-gram language model
for context-aware ranking.
"""

import json
import os

from trie import Trie
from viterbi_segmenter import ViterbiSegmenter

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


class ChineseIME:
    def __init__(self, ngram_model=None):
        # Try full dictionary first, fall back to small one
        full_path = os.path.join(DATA_DIR, "chinese_dict_full.json")
        small_path = os.path.join(DATA_DIR, "chinese_dict.json")
        dict_path = full_path if os.path.exists(full_path) else small_path

        print(f"  [CN] Loading {os.path.basename(dict_path)}...")
        with open(dict_path, encoding="utf-8") as f:
            data = json.load(f)

        self.pinyin_to_hanzi = data["pinyin_to_hanzi"]
        self.phrases = data["phrases"]

        # Build list of valid pinyin syllables sorted longest-first
        self.syllables = sorted(self.pinyin_to_hanzi.keys(), key=len, reverse=True)

        # Build trie for fast phrase prefix lookups
        self.phrase_trie = Trie()
        for pinyin, info in self.phrases.items():
            self.phrase_trie.insert(pinyin, {
                "pinyin": pinyin,
                "hanzi": info["hanzi"],
                "frequency": info["frequency"],
            })

        # Initialize Viterbi segmenter
        self.segmenter = ViterbiSegmenter(
            self.pinyin_to_hanzi, self.syllables, self.phrases, ngram_model
        )

        print(f"  [CN] Loaded {len(self.pinyin_to_hanzi)} syllables, "
              f"{len(self.phrases)} phrases (Viterbi segmentation enabled)")

    def split_pinyin(self, text: str) -> list[str] | None:
        """Split continuous pinyin into syllables using greedy longest-match.

        Kept for backward compatibility and language detection.
        """
        result = []
        i = 0
        text = text.lower()
        while i < len(text):
            matched = False
            for syl in self.syllables:
                if text[i:i + len(syl)] == syl:
                    result.append(syl)
                    i += len(syl)
                    matched = True
                    break
            if not matched:
                return None
        return result

    def get_candidates(self, pinyin: str, limit: int = 10) -> list[dict]:
        """Return ranked candidates using Viterbi segmentation.

        Considers all valid syllable segmentations of the input,
        not just the greedy longest-match.
        """
        text = pinyin.lower()
        seen = set()
        candidates = []

        # 1. Viterbi-based segmentation and scoring
        viterbi_candidates = self.segmenter.viterbi_segment(text, top_k=limit)
        for vc in viterbi_candidates:
            if vc["text"] not in seen:
                seen.add(vc["text"])
                candidates.append({
                    "text": vc["text"],
                    "frequency": vc.get("frequency", 0),
                })

        # 2. Phrase prefix matches via trie (for partial typing)
        prefix_matches = self.phrase_trie.search_prefix(text, limit=50)
        for m in prefix_matches:
            if m["pinyin"] == text:
                continue  # exact matches already handled by Viterbi
            if m["hanzi"] not in seen:
                seen.add(m["hanzi"])
                candidates.append({
                    "text": m["hanzi"],
                    "frequency": m["frequency"] // 2,
                    "partial": True,
                })

        # 3. Greedy fallback for very short input or no Viterbi results
        if not candidates:
            greedy = self._greedy_candidates(text, seen)
            candidates.extend(greedy)

        candidates.sort(key=lambda c: c.get("frequency", 0), reverse=True)
        return candidates[:limit]

    def _greedy_candidates(self, text: str, seen: set) -> list[dict]:
        """Fallback greedy composition for when Viterbi finds nothing."""
        syllables = self.split_pinyin(text)
        if not syllables:
            return []

        candidates = []
        composed = []
        total_freq = 0
        for syl in syllables:
            if syl in self.pinyin_to_hanzi:
                chars = self.pinyin_to_hanzi[syl]
                best = max(chars, key=lambda c: c["frequency"])
                composed.append(best["hanzi"])
                total_freq += best["frequency"]
            else:
                return []

        composed_text = "".join(composed)
        if composed_text not in seen:
            seen.add(composed_text)
            candidates.append({
                "text": composed_text,
                "frequency": total_freq // len(syllables),
            })
        return candidates

    def get_prefix_match_count(self, pinyin: str) -> int:
        """Count how many phrases match this pinyin prefix."""
        text = pinyin.lower()
        count = self.phrase_trie.count_prefix(text)
        for syl in self.syllables:
            if syl.startswith(text):
                count += 1
        return count
