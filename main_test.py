#!/usr/bin/env python3
"""Interactive test script — shows incremental typing behavior.

Simulates typing a word character by character, displaying
candidates and detection at each step.
"""

from japanese_ime import JapaneseIME
from chinese_ime import ChineseIME
from english_module import EnglishModule
from language_detector import LanguageDetector
from ngram_model import NgramModel


def simulate_typing(text: str, detector, jp, cn, en):
    """Simulate typing a word one character at a time."""
    print(f"\n{'=' * 60}")
    print(f"Typing: {text}")
    print(f"{'=' * 60}")

    for i in range(1, len(text) + 1):
        partial = text[:i]
        probs = detector.detect(partial)
        lang = max(probs, key=probs.get)

        # Get candidates from the detected language
        if lang == "japanese":
            candidates = jp.get_candidates(partial)
        elif lang == "chinese":
            candidates = cn.get_candidates(partial)
        else:
            candidates = en.get_candidates(partial)

        top = candidates[0]["text"] if candidates else "(none)"
        n_cands = len(candidates)

        jp_p = probs.get("japanese", 0)
        cn_p = probs.get("chinese", 0)
        en_p = probs.get("english", 0)

        print(f"  {partial:15s} → {lang:8s} "
              f"(JP:{jp_p:.0%} CN:{cn_p:.0%} EN:{en_p:.0%}) "
              f"top: {top} ({n_cands} candidates)")


def main():
    print("Loading dictionaries...")
    ngram = NgramModel()
    jp = JapaneseIME()
    cn = ChineseIME(ngram_model=ngram)
    en = EnglishModule()
    det = LanguageDetector(jp, cn, en)
    print("Ready!\n")

    test_words = [
        # Japanese
        "watashi", "konnichiwa", "tabemasu", "arigatou",
        # Chinese
        "nihao", "zhongguo", "xiexie", "dianhua",
        # English
        "hello", "computer", "meeting", "database",
        # Ambiguous
        "ka", "shi", "ta", "no", "de",
        # Acronyms
        "API", "GPU",
    ]

    for word in test_words:
        simulate_typing(word, det, jp, cn, en)

    print(f"\n{'=' * 60}")
    print("Done!")


if __name__ == "__main__":
    main()
