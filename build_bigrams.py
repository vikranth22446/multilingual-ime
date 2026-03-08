#!/usr/bin/env python3
"""
Build bigram language model data from sentence corpora.

Processes Japanese and Chinese sentence pairs to extract:
  - Unigram counts (character/word frequencies)
  - Bigram counts (co-occurrence of adjacent characters)

Input files (place in data/ directory):
  - jpn_sentences.tsv.bz2: Japanese sentences from Tatoeba
  - cmn_sentences.tsv.bz2: Chinese sentences from Tatoeba

Output: data/bigrams.json
  {
    "unigrams": {"字": count, ...},
    "bigrams": {"字1\\t字2": count, ...}
  }

Usage:
  python build_bigrams.py
  python build_bigrams.py --min-count 5  # filter rare bigrams
"""

import argparse
import bz2
import json
import os
import re
from collections import Counter

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


def load_sentences_bz2(filepath: str) -> list[str]:
    """Load sentences from a Tatoeba TSV bz2 file.

    Format: id \\t lang \\t sentence_text
    """
    sentences = []
    if not os.path.exists(filepath):
        print(f"  [SKIP] {os.path.basename(filepath)} not found")
        return sentences

    print(f"  Loading {os.path.basename(filepath)}...")
    with bz2.open(filepath, "rt", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 3:
                sentences.append(parts[2])

    print(f"    Loaded {len(sentences)} sentences")
    return sentences


def extract_cjk_characters(text: str) -> list[str]:
    """Extract CJK characters from text, filtering out punctuation/whitespace."""
    chars = []
    for ch in text:
        cp = ord(ch)
        # CJK Unified Ideographs
        if 0x4E00 <= cp <= 0x9FFF:
            chars.append(ch)
        # CJK Extension A
        elif 0x3400 <= cp <= 0x4DBF:
            chars.append(ch)
        # Hiragana
        elif 0x3040 <= cp <= 0x309F:
            chars.append(ch)
        # Katakana
        elif 0x30A0 <= cp <= 0x30FF:
            chars.append(ch)
    return chars


def build_ngrams(sentences: list[str], min_count: int = 2) -> tuple[dict, dict]:
    """Build unigram and bigram counts from sentences.

    Returns (unigrams, bigrams) where:
      unigrams = {char: count}
      bigrams = {"char1\\tchar2": count}
    """
    unigram_counter = Counter()
    bigram_counter = Counter()

    for sentence in sentences:
        chars = extract_cjk_characters(sentence)
        if not chars:
            continue

        for ch in chars:
            unigram_counter[ch] += 1

        for i in range(len(chars) - 1):
            bigram_counter[f"{chars[i]}\t{chars[i + 1]}"] += 1

    # Filter by minimum count
    unigrams = {k: v for k, v in unigram_counter.most_common() if v >= min_count}
    bigrams = {k: v for k, v in bigram_counter.most_common() if v >= min_count}

    return unigrams, bigrams


def main():
    parser = argparse.ArgumentParser(
        description="Build bigram language model from sentence corpora."
    )
    parser.add_argument(
        "--min-count", type=int, default=2,
        help="Minimum count threshold for bigrams (default: 2)"
    )
    parser.add_argument(
        "--max-unigrams", type=int, default=500_000,
        help="Maximum number of unigrams to keep (default: 500000)"
    )
    parser.add_argument(
        "--max-bigrams", type=int, default=200_000,
        help="Maximum number of bigrams to keep (default: 200000)"
    )
    args = parser.parse_args()

    print("Building bigram language model...\n")

    # Load sentences from all available corpora
    all_sentences = []

    jpn_path = os.path.join(DATA_DIR, "jpn_sentences.tsv.bz2")
    all_sentences.extend(load_sentences_bz2(jpn_path))

    cmn_path = os.path.join(DATA_DIR, "cmn_sentences.tsv.bz2")
    all_sentences.extend(load_sentences_bz2(cmn_path))

    if not all_sentences:
        print("\nNo sentence corpora found in data/ directory.")
        print("Download jpn_sentences.tsv.bz2 and cmn_sentences.tsv.bz2 from Tatoeba.")
        return

    print(f"\n  Total sentences: {len(all_sentences)}")
    print(f"  Building n-grams (min_count={args.min_count})...")

    unigrams, bigrams = build_ngrams(all_sentences, min_count=args.min_count)

    # Cap to max sizes
    if len(unigrams) > args.max_unigrams:
        unigrams = dict(
            sorted(unigrams.items(), key=lambda x: x[1], reverse=True)[:args.max_unigrams]
        )
    if len(bigrams) > args.max_bigrams:
        bigrams = dict(
            sorted(bigrams.items(), key=lambda x: x[1], reverse=True)[:args.max_bigrams]
        )

    out_path = os.path.join(DATA_DIR, "bigrams.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "unigrams": unigrams,
            "bigrams": bigrams,
        }, f, ensure_ascii=False)

    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"\n  Built {out_path} ({size_mb:.1f} MB)")
    print(f"    Unigrams: {len(unigrams)}")
    print(f"    Bigrams: {len(bigrams)}")
    print("\nDone!")


if __name__ == "__main__":
    main()
