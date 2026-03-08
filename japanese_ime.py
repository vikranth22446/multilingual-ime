"""Japanese IME: converts romaji input to hiragana and kanji candidates."""

import json
import os

from trie import Trie

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


class JapaneseIME:
    def __init__(self):
        # Try full dictionary first, fall back to small one
        full_path = os.path.join(DATA_DIR, "japanese_dict_full.json")
        small_path = os.path.join(DATA_DIR, "japanese_dict.json")
        dict_path = full_path if os.path.exists(full_path) else small_path

        print(f"  [JA] Loading {os.path.basename(dict_path)}...")
        with open(dict_path, encoding="utf-8") as f:
            data = json.load(f)

        self.romaji_to_hiragana = data["romaji_to_hiragana"]
        self.words = data["words"]
        self.romaji_words = data["romaji_words"]

        # Build sorted romaji chunks for greedy matching (longest first)
        self.romaji_chunks = sorted(self.romaji_to_hiragana.keys(), key=len, reverse=True)

        # Build trie for fast prefix lookups
        self.trie = Trie()
        for romaji, kana in self.romaji_words.items():
            if kana in self.words:
                word_info = self.words[kana]
                self.trie.insert(romaji, {
                    "romaji": romaji,
                    "kana": kana,
                    "kanji": word_info["kanji"],
                    "frequency": word_info["frequency"],
                    "form_freq": word_info.get("form_freq", {}),
                })

        print(f"  [JA] Loaded {len(self.romaji_words)} romaji words, "
              f"{len(self.words)} kana entries")

    def romaji_to_kana(self, romaji: str) -> str:
        """Convert romaji string to hiragana using greedy longest-match.

        Handles:
          - '-' → ー (prolonged sound mark)
          - Doubled vowels after a chunk → ー (e.g., 'koo' → こー)
          - Standalone doubled vowels → kana + ー (e.g., 'oo' → おー)
          - Double consonants → っ (gemination)
        """
        result = []
        i = 0
        text = romaji.lower()
        vowels = "aiueo"
        while i < len(text):
            # Handle '-' as prolonged sound mark ー
            if text[i] == "-":
                result.append("ー")
                i += 1
                continue

            # Handle standalone doubled vowels → kana + ー
            if (i + 1 < len(text)
                    and text[i] in vowels
                    and text[i] == text[i + 1]):
                result.append(self.romaji_to_hiragana.get(text[i], text[i]))
                result.append("ー")
                i += 2
                continue

            # Handle double consonants (gemination) -> っ
            if (i + 1 < len(text)
                    and text[i] == text[i + 1]
                    and text[i] not in vowels + "n"):
                result.append("っ")
                i += 1
                continue

            matched = False
            for chunk in self.romaji_chunks:
                if text[i:i + len(chunk)] == chunk:
                    # Special case: standalone 'n' before a vowel or 'y'
                    if chunk == "n" and i + 1 < len(text) and text[i + 1] in vowels + "y":
                        continue  # skip, let 'na', 'ni', etc. match instead
                    result.append(self.romaji_to_hiragana[chunk])
                    i += len(chunk)
                    matched = True

                    # After matching, check if next char repeats the chunk's
                    # final vowel → prolonged sound mark ー
                    # e.g., 'ko' + 'o' → こー, 'hi' + 'i' → ひー
                    if (i < len(text)
                            and chunk[-1] in vowels
                            and text[i] == chunk[-1]):
                        result.append("ー")
                        i += 1

                    break

            if not matched:
                result.append(text[i])  # pass through unknown chars
                i += 1

        return "".join(result)

    @staticmethod
    def _normalize_long_vowels(text: str) -> str:
        """Collapse doubled vowels: 'koohii' → 'kohi', 'suupaa' → 'supa'.

        The dictionary stores romaji with long vowels collapsed because
        the kana-to-romaji converter strips ー marks.
        """
        import re
        return re.sub(r'([aiueo])\1', r'\1', text)

    def get_candidates(self, romaji: str, limit: int = 10) -> list[dict]:
        """Return ranked candidates for the given romaji input."""
        candidates = []
        text = romaji.lower()
        seen = set()

        # Also try the long-vowel-collapsed form for dictionary lookup
        # e.g., 'koohii' → 'kohi' which matches コーヒー in the dictionary
        normalized = self._normalize_long_vowels(text)
        search_forms = [text]
        if normalized != text:
            search_forms.append(normalized)

        # Use trie for both exact and prefix lookups
        matches = []
        for form in search_forms:
            matches.extend(self.trie.search_exact(form))
        for m in matches:
            form_freq = m.get("form_freq", {})
            for kanji in m["kanji"][:5]:  # limit kanji variants
                if kanji not in seen:
                    seen.add(kanji)
                    # Use per-surface-form frequency when available
                    freq = form_freq.get(kanji, m["frequency"])
                    candidates.append({
                        "text": kanji,
                        "reading": m["kana"],
                        "frequency": freq,
                    })
            # Also add the kana reading if it has its own corpus frequency
            # (ちょっと, やっぱり, すごい — primarily written in kana)
            kana = m["kana"]
            if kana not in seen and kana in form_freq:
                seen.add(kana)
                candidates.append({
                    "text": kana,
                    "reading": kana,
                    "frequency": form_freq[kana],
                })

        # Prefix matches (partial typing)
        prefix_matches = []
        for form in search_forms:
            prefix_matches.extend(self.trie.search_prefix(form, limit=100))
        for m in prefix_matches:
            if m["romaji"] in search_forms:
                continue  # already handled by exact match
            form_freq = m.get("form_freq", {})
            for kanji in m["kanji"][:3]:
                if kanji not in seen:
                    seen.add(kanji)
                    freq = form_freq.get(kanji, m["frequency"])
                    candidates.append({
                        "text": kanji,
                        "reading": m["kana"],
                        "frequency": freq // 2,
                        "partial": True,
                    })

        # Always include raw kana conversion as fallback
        raw_kana = self.romaji_to_kana(text)
        if raw_kana and raw_kana not in seen:
            # Check if any exact match had form_freq for this kana
            kana_freq = 0
            for m in matches:
                ff = m.get("form_freq", {})
                if raw_kana in ff:
                    kana_freq = max(kana_freq, ff[raw_kana])
            if kana_freq == 0 and raw_kana in self.words:
                kana_freq = self.words[raw_kana].get("frequency", 0)
            if kana_freq == 0:
                kana_freq = 1
            candidates.append({
                "text": raw_kana,
                "reading": raw_kana,
                "frequency": kana_freq,
            })

        candidates.sort(key=lambda c: c["frequency"], reverse=True)
        return candidates[:limit]

    def get_prefix_match_count(self, romaji: str) -> int:
        """Count how many dictionary words match this romaji prefix."""
        return self.trie.count_prefix(romaji.lower())
