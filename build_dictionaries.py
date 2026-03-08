#!/usr/bin/env python3
"""
Build optimized dictionary files from downloaded raw data.

Downloads and processes:
  - JMdict (Japanese-English dictionary) → japanese_dict_full.json
  - CC-CEDICT (Chinese-English dictionary) → chinese_dict_full.json
  - Google n-gram frequency lists → english_freq_full.json
  - Japanese frequency data from subtitles and web corpora

Raw data sources:
  - JMdict_e.gz: http://ftp.edrdg.org/pub/Nihongo/JMdict_e.gz
  - cedict.txt.gz: https://www.mdbg.net/chinese/export/cedict/cedict_1t_utf-8_ts.txt.gz
  - en_count_1w.txt: https://norvig.com/ngrams/count_1w.txt
  - chi_sim_1grams.gz: Google Books Chinese Simplified 1-grams
  - ja_subtitle_freq.txt: Japanese subtitle word frequency
  - ja_freq_full.txt: Japanese web corpus frequency
  - en_full_hermit.txt: Hermit Crab English frequency list
  - zh_full.txt: Chinese character frequency from web corpus

Usage:
  1. Download raw data:  python build_dictionaries.py --download
  2. Build dictionaries: python build_dictionaries.py
"""

import argparse
import gzip
import json
import os
import re
import sys
import urllib.request
import xml.etree.ElementTree as ET

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

# ── Download URLs ──────────────────────────────────────────────────────

DOWNLOADS = {
    "JMdict_e.gz": "http://ftp.edrdg.org/pub/Nihongo/JMdict_e.gz",
    "cedict.txt.gz": "https://www.mdbg.net/chinese/export/cedict/cedict_1t_utf-8_ts.txt.gz",
    "en_count_1w.txt": "https://norvig.com/ngrams/count_1w.txt",
}

# ── Romaji-to-hiragana mapping ─────────────────────────────────────────

ROMAJI_TO_HIRAGANA = {
    "a": "あ", "i": "い", "u": "う", "e": "え", "o": "お",
    "ka": "か", "ki": "き", "ku": "く", "ke": "け", "ko": "こ",
    "sa": "さ", "si": "し", "su": "す", "se": "せ", "so": "そ",
    "ta": "た", "ti": "ち", "tu": "つ", "te": "て", "to": "と",
    "na": "な", "ni": "に", "nu": "ぬ", "ne": "ね", "no": "の",
    "ha": "は", "hi": "ひ", "hu": "ふ", "he": "へ", "ho": "ほ",
    "ma": "ま", "mi": "み", "mu": "む", "me": "め", "mo": "も",
    "ya": "や", "yu": "ゆ", "yo": "よ",
    "ra": "ら", "ri": "り", "ru": "る", "re": "れ", "ro": "ろ",
    "wa": "わ", "wi": "ゐ", "we": "ゑ", "wo": "を",
    "n": "ん",
    "ga": "が", "gi": "ぎ", "gu": "ぐ", "ge": "げ", "go": "ご",
    "za": "ざ", "zi": "じ", "zu": "ず", "ze": "ぜ", "zo": "ぞ",
    "da": "だ", "di": "ぢ", "du": "づ", "de": "で", "do": "ど",
    "ba": "ば", "bi": "び", "bu": "ぶ", "be": "べ", "bo": "ぼ",
    "pa": "ぱ", "pi": "ぴ", "pu": "ぷ", "pe": "ぺ", "po": "ぽ",
    "fu": "ふ",
    "chi": "ち", "tsu": "つ", "shi": "し",
    "sha": "しゃ", "shu": "しゅ", "sho": "しょ",
    "cha": "ちゃ", "chu": "ちゅ", "cho": "ちょ",
    "ja": "じゃ", "ju": "じゅ", "jo": "じょ", "ji": "じ",
    "kya": "きゃ", "kyu": "きゅ", "kyo": "きょ",
    "gya": "ぎゃ", "gyu": "ぎゅ", "gyo": "ぎょ",
    "nya": "にゃ", "nyu": "にゅ", "nyo": "にょ",
    "hya": "ひゃ", "hyu": "ひゅ", "hyo": "ひょ",
    "bya": "びゃ", "byu": "びゅ", "byo": "びょ",
    "pya": "ぴゃ", "pyu": "ぴゅ", "pyo": "ぴょ",
    "mya": "みゃ", "myu": "みゅ", "myo": "みょ",
    "rya": "りゃ", "ryu": "りゅ", "ryo": "りょ",
}


# ── Helpers ────────────────────────────────────────────────────────────

def download_file(url: str, dest: str):
    """Download a file if it doesn't already exist."""
    if os.path.exists(dest):
        print(f"  Already exists: {os.path.basename(dest)}")
        return
    print(f"  Downloading: {url}")
    urllib.request.urlretrieve(url, dest)
    size_mb = os.path.getsize(dest) / (1024 * 1024)
    print(f"  Saved: {os.path.basename(dest)} ({size_mb:.1f} MB)")


def kana_to_romaji(kana: str) -> str | None:
    """Convert hiragana/katakana string to romaji. Returns None if not convertible."""
    # Build reverse mapping
    hira_to_rom = {v: k for k, v in ROMAJI_TO_HIRAGANA.items()}

    # Add katakana equivalents
    kata_to_rom = {}
    for hira, rom in hira_to_rom.items():
        kata = chr(ord(hira) + 0x60) if "ぁ" <= hira <= "ん" else hira
        kata_to_rom[kata] = rom

    lookup = {**hira_to_rom, **kata_to_rom}
    # Add special katakana
    lookup["ー"] = ""  # long vowel mark (handled by caller)

    result = []
    i = 0
    chars = list(kana)
    while i < len(chars):
        ch = chars[i]

        # Small tsu (っ/ッ) = gemination: double the next consonant
        if ch in ("っ", "ッ"):
            if i + 1 < len(chars) and chars[i + 1] in lookup:
                next_rom = lookup[chars[i + 1]]
                if next_rom:
                    result.append(next_rom[0])
            i += 1
            continue

        # Long vowel mark
        if ch == "ー":
            i += 1
            continue

        # Try two-character combinations first (for compound kana like きゃ)
        if i + 1 < len(chars):
            pair = ch + chars[i + 1]
            if pair in lookup:
                result.append(lookup[pair])
                i += 2
                continue

        if ch in lookup:
            result.append(lookup[ch])
            i += 1
        else:
            return None  # unconvertible character
    return "".join(result)


def load_frequency_file(filepath: str) -> dict[str, int]:
    """Load a tab/space-separated frequency file (word freq)."""
    freqs = {}
    if not os.path.exists(filepath):
        return freqs
    with open(filepath, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                word = parts[0]
                try:
                    freq = int(parts[1])
                    freqs[word] = freq
                except ValueError:
                    # Try reversed format (freq word)
                    try:
                        freq = int(parts[0])
                        word = parts[1]
                        freqs[word] = freq
                    except ValueError:
                        continue
    return freqs


def load_gz_frequency_file(filepath: str) -> dict[str, int]:
    """Load a gzipped tab-separated frequency file."""
    freqs = {}
    if not os.path.exists(filepath):
        return freqs
    with gzip.open(filepath, "rt", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                word = parts[0]
                try:
                    freq = int(parts[1])
                    freqs[word] = freq
                except ValueError:
                    continue
    return freqs


# ── Japanese dictionary builder ────────────────────────────────────────

def build_japanese_dict():
    """Parse JMdict XML and build japanese_dict_full.json.

    Output format:
    {
      "romaji_to_hiragana": {"a": "あ", ...},
      "words": {
        "かな_reading": {
          "kanji": ["漢字1", "漢字2", ...],
          "frequency": int,
          "form_freq": {"漢字1": freq, "かな": freq, ...}
        }
      },
      "romaji_words": {"romaji": "かな", ...}
    }
    """
    gz_path = os.path.join(DATA_DIR, "JMdict_e.gz")
    if not os.path.exists(gz_path):
        print("  [SKIP] JMdict_e.gz not found — run with --download first")
        return

    print("  Parsing JMdict XML...")
    with gzip.open(gz_path, "rt", encoding="utf-8") as f:
        content = f.read()

    # JMdict has entity declarations that ET can't handle, strip them
    content = re.sub(r'<!DOCTYPE.*?>', '', content, flags=re.DOTALL)
    content = re.sub(r'&\w+;', '', content)

    root = ET.fromstring(content)

    # Load frequency data for ranking
    sub_freq = load_frequency_file(os.path.join(DATA_DIR, "ja_subtitle_freq.txt"))
    web_freq = load_frequency_file(os.path.join(DATA_DIR, "ja_freq_full.txt"))

    words = {}  # kana → {kanji: [...], frequency: int, form_freq: {}}
    romaji_words = {}  # romaji → kana

    for entry in root.findall("entry"):
        # Extract kanji forms
        kanji_elements = entry.findall("k_ele/keb")
        kanji_forms = [k.text for k in kanji_elements if k.text]

        # Extract readings (hiragana)
        reading_elements = entry.findall("r_ele/reb")
        readings = [r.text for r in reading_elements if r.text]

        if not readings:
            continue

        for reading in readings:
            romaji = kana_to_romaji(reading)
            if not romaji:
                continue

            # Collapse long vowels for dictionary key
            romaji_collapsed = re.sub(r'([aiueo])\1', r'\1', romaji)

            # Calculate frequency from multiple sources
            form_freq = {}
            max_freq = 0

            for form in kanji_forms + [reading]:
                freq = 0
                if form in sub_freq:
                    freq = max(freq, sub_freq[form])
                if form in web_freq:
                    freq = max(freq, web_freq[form])
                if freq > 0:
                    form_freq[form] = freq
                    max_freq = max(max_freq, freq)

            if max_freq == 0:
                max_freq = 100  # default for words without frequency data

            # Sort kanji forms by frequency (most common first)
            sorted_kanji = sorted(
                kanji_forms if kanji_forms else [reading],
                key=lambda k: form_freq.get(k, 0),
                reverse=True,
            )

            if reading in words:
                # Merge kanji forms
                existing = words[reading]
                for k in sorted_kanji:
                    if k not in existing["kanji"]:
                        existing["kanji"].append(k)
                existing["frequency"] = max(existing["frequency"], max_freq)
                existing["form_freq"].update(form_freq)
            else:
                words[reading] = {
                    "kanji": sorted_kanji,
                    "frequency": max_freq,
                    "form_freq": form_freq,
                }

            if romaji_collapsed not in romaji_words:
                romaji_words[romaji_collapsed] = reading

    # Also build romaji_words for readings without kanji
    # (particles, common kana-only words)
    for reading, info in words.items():
        romaji = kana_to_romaji(reading)
        if romaji:
            collapsed = re.sub(r'([aiueo])\1', r'\1', romaji)
            if collapsed not in romaji_words:
                romaji_words[collapsed] = reading

    out_path = os.path.join(DATA_DIR, "japanese_dict_full.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "romaji_to_hiragana": ROMAJI_TO_HIRAGANA,
            "words": words,
            "romaji_words": romaji_words,
        }, f, ensure_ascii=False)

    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"  [JP] Built {out_path} ({size_mb:.1f} MB)")
    print(f"       {len(words)} kana entries, {len(romaji_words)} romaji words")


# ── Chinese dictionary builder ─────────────────────────────────────────

def build_chinese_dict():
    """Parse CC-CEDICT and frequency data to build chinese_dict_full.json.

    Output format:
    {
      "pinyin_to_hanzi": {
        "pinyin_syllable": [
          {"hanzi": "字", "frequency": int},
          ...
        ]
      },
      "phrases": {
        "pinyin_no_tones": {
          "hanzi": "词语",
          "frequency": int
        }
      }
    }
    """
    gz_path = os.path.join(DATA_DIR, "cedict.txt.gz")
    if not os.path.exists(gz_path):
        print("  [SKIP] cedict.txt.gz not found — run with --download first")
        return

    # Load character-level frequencies
    char_freq = {}
    chi_1gram_path = os.path.join(DATA_DIR, "chi_sim_1grams.gz")
    if os.path.exists(chi_1gram_path):
        print("  Loading Chinese character frequencies...")
        char_freq = load_gz_frequency_file(chi_1gram_path)

    zh_freq_path = os.path.join(DATA_DIR, "zh_full.txt")
    if os.path.exists(zh_freq_path):
        zh_freq = load_frequency_file(zh_freq_path)
        for char, freq in zh_freq.items():
            char_freq[char] = max(char_freq.get(char, 0), freq)

    print("  Parsing CC-CEDICT...")
    pinyin_to_hanzi = {}  # syllable → [{hanzi, frequency}]
    phrases = {}  # pinyin → {hanzi, frequency}

    with gzip.open(gz_path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue

            # Format: Traditional Simplified [pin1 yin1] /English def/
            match = re.match(r'^(\S+)\s+(\S+)\s+\[([^\]]+)\]', line)
            if not match:
                continue

            traditional, simplified, pinyin_raw = match.groups()

            # Convert pinyin: remove tone numbers, join syllables
            syllables = []
            for syl in pinyin_raw.split():
                # Remove tone number (1-5) and normalize
                clean = re.sub(r'[1-5]', '', syl).lower()
                # Skip non-letter entries (punctuation entries like · , etc.)
                if clean and clean.isalpha():
                    syllables.append(clean)

            if not syllables:
                continue

            pinyin_joined = "".join(syllables)

            # Calculate frequency for the word
            word_freq = 0
            if simplified in char_freq:
                word_freq = char_freq[simplified]
            else:
                # Estimate from character frequencies
                char_freqs = [char_freq.get(c, 0) for c in simplified]
                if any(f > 0 for f in char_freqs):
                    word_freq = min(f for f in char_freqs if f > 0)

            if word_freq == 0:
                word_freq = 150  # default for uncommon words

            # Single-character entries go into pinyin_to_hanzi
            if len(simplified) == 1 and len(syllables) == 1:
                syl = syllables[0]
                if syl not in pinyin_to_hanzi:
                    pinyin_to_hanzi[syl] = []

                # Check for duplicates
                existing = [h for h in pinyin_to_hanzi[syl] if h["hanzi"] == simplified]
                if not existing:
                    pinyin_to_hanzi[syl].append({
                        "hanzi": simplified,
                        "frequency": word_freq,
                    })

            # Multi-character entries and single chars both go into phrases
            if pinyin_joined not in phrases or word_freq > phrases[pinyin_joined]["frequency"]:
                phrases[pinyin_joined] = {
                    "hanzi": simplified,
                    "frequency": word_freq,
                }

    # Sort each syllable's hanzi list by frequency
    for syl in pinyin_to_hanzi:
        pinyin_to_hanzi[syl].sort(key=lambda h: h["frequency"], reverse=True)

    out_path = os.path.join(DATA_DIR, "chinese_dict_full.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "pinyin_to_hanzi": pinyin_to_hanzi,
            "phrases": phrases,
        }, f, ensure_ascii=False)

    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"  [CN] Built {out_path} ({size_mb:.1f} MB)")
    print(f"       {len(pinyin_to_hanzi)} syllables, {len(phrases)} phrases")


# ── English dictionary builder ─────────────────────────────────────────

def build_english_dict():
    """Build english_freq_full.json from frequency word lists.

    Output format: {"word": frequency_count, ...}
    """
    # Try multiple frequency sources
    norvig_path = os.path.join(DATA_DIR, "en_count_1w.txt")
    hermit_path = os.path.join(DATA_DIR, "en_full_hermit.txt")

    word_freq = {}

    if os.path.exists(norvig_path):
        print("  Loading Norvig word counts...")
        with open(norvig_path, encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) == 2:
                    word, count = parts[0].lower(), int(parts[1])
                    word_freq[word] = max(word_freq.get(word, 0), count)

    if os.path.exists(hermit_path):
        print("  Loading Hermit Crab frequency list...")
        with open(hermit_path, encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    try:
                        # Format varies: could be "word freq" or "freq word"
                        if parts[0].isdigit():
                            freq, word = int(parts[0]), parts[1].lower()
                        else:
                            word, freq = parts[0].lower(), int(parts[1])
                        word_freq[word] = max(word_freq.get(word, 0), freq)
                    except (ValueError, IndexError):
                        continue

    if not word_freq:
        print("  [SKIP] No English frequency data found — run with --download first")
        return

    # Filter: only keep alphabetic words, limit to top 200k
    filtered = {
        w: f for w, f in word_freq.items()
        if w.isalpha() and len(w) >= 1
    }
    top_words = dict(
        sorted(filtered.items(), key=lambda x: x[1], reverse=True)[:200_000]
    )

    out_path = os.path.join(DATA_DIR, "english_freq_full.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(top_words, f, ensure_ascii=False)

    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"  [EN] Built {out_path} ({size_mb:.1f} MB)")
    print(f"       {len(top_words)} words")


# ── Download ───────────────────────────────────────────────────────────

def download_all():
    """Download all raw data files."""
    os.makedirs(DATA_DIR, exist_ok=True)
    print("Downloading raw data files...\n")
    for filename, url in DOWNLOADS.items():
        dest = os.path.join(DATA_DIR, filename)
        download_file(url, dest)
    print("\nNote: Some frequency files (chi_sim_1grams.gz, ja_subtitle_freq.txt,")
    print("ja_freq_full.txt, en_full_hermit.txt, zh_full.txt) must be obtained")
    print("separately and placed in the data/ directory.")


# ── Main ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Build optimized dictionary files from downloaded raw data."
    )
    parser.add_argument(
        "--download", action="store_true",
        help="Download raw data files before building"
    )
    parser.add_argument(
        "--japanese", action="store_true",
        help="Build only Japanese dictionary"
    )
    parser.add_argument(
        "--chinese", action="store_true",
        help="Build only Chinese dictionary"
    )
    parser.add_argument(
        "--english", action="store_true",
        help="Build only English dictionary"
    )
    args = parser.parse_args()

    os.makedirs(DATA_DIR, exist_ok=True)

    if args.download:
        download_all()
        print()

    build_all = not (args.japanese or args.chinese or args.english)

    print("Building dictionaries from downloaded data...\n")

    if build_all or args.japanese:
        build_japanese_dict()
        print()

    if build_all or args.chinese:
        build_chinese_dict()
        print()

    if build_all or args.english:
        build_english_dict()
        print()

    print("Done!")


if __name__ == "__main__":
    main()
