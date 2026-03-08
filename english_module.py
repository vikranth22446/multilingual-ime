"""English module: prefix-match against a frequency-ranked word list."""

import json
import os

from trie import Trie

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


class EnglishModule:
    def __init__(self):
        # Try full dictionary first, fall back to small one
        full_path = os.path.join(DATA_DIR, "english_freq_full.json")
        small_path = os.path.join(DATA_DIR, "english_freq.json")
        dict_path = full_path if os.path.exists(full_path) else small_path

        print(f"  [EN] Loading {os.path.basename(dict_path)}...")
        with open(dict_path, encoding="utf-8") as f:
            self.word_freq = json.load(f)

        # Build trie for fast prefix lookups
        self.trie = Trie()
        for word, freq in self.word_freq.items():
            self.trie.insert(word, {"text": word, "frequency": freq})

        print(f"  [EN] Loaded {len(self.word_freq)} words")

    def get_candidates(self, text: str, limit: int = 5) -> list[dict]:
        """Return words matching the prefix, ranked by frequency.

        Exact matches are always ranked first.
        """
        text = text.lower()
        # Exact matches first
        exact = self.trie.search_exact(text)
        # Prefix matches
        prefix = self.trie.search_prefix(text, limit=100)
        prefix.sort(key=lambda c: c["frequency"], reverse=True)

        # Merge: exact first, then prefix (deduped)
        seen = set()
        results = []
        for m in exact:
            if m["text"] not in seen:
                seen.add(m["text"])
                results.append(m)
        for m in prefix:
            if m["text"] not in seen:
                seen.add(m["text"])
                results.append(m)
        return results[:limit]

    def get_prefix_match_count(self, text: str) -> int:
        """Count how many words match this prefix."""
        return self.trie.count_prefix(text.lower())
