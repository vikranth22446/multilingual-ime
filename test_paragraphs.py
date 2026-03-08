#!/usr/bin/env python3
"""
Test realistic multilingual paragraphs with context switching between
Chinese, Japanese, and English. Simulates how a multilingual user
actually types in a real keyboard.
"""

import io
import sys

_real_stdout = sys.stdout
sys.stdout = io.StringIO()

from japanese_ime import JapaneseIME
from chinese_ime import ChineseIME
from english_module import EnglishModule
from language_detector import LanguageDetector
from ngram_model import NgramModel

sys.stdout = _real_stdout


def setup():
    ngram = NgramModel()
    jp = JapaneseIME()
    cn = ChineseIME(ngram_model=ngram)
    en = EnglishModule()
    det = LanguageDetector(jp, cn, en)
    return det


DET = setup()


from ime_core import apply_context_bias, SENTENCE_ENDINGS


def detect_with_context(words, det=DET):
    results = []
    last_lang = ""
    last_conf = 0.0
    for w in words:
        probs = det.detect(w)
        probs = apply_context_bias(probs, last_lang, last_conf, len(w))
        lang = max(probs, key=probs.get)
        conf = max(probs.values())
        results.append((w, lang, conf, dict(probs)))
        if any(ch in w for ch in SENTENCE_ENDINGS):
            last_lang = ""
            last_conf = 0.0
        else:
            last_lang = lang
            last_conf = conf
    return results


# Each paragraph: (title, description, words with expected languages)
# Expected lang: "cn" = chinese, "jp" = japanese, "en" = english, "?" = ambiguous/either ok
PARAGRAPHS = [
    # =========================================================================
    # 1. Chinese tech worker discussing a project in Slack
    # "我们的 backend team 昨天 deploy 了新的 microservice，但是 latency
    #  还是很高。我觉得需要 optimize 一下 database query，特别是那个
    #  join 太多的 SQL。你能帮我 review 一下 pull request 吗？
    #  我已经在 GitHub 上 tag 了你。"
    # =========================================================================
    (
        "Chinese tech Slack message",
        "A developer discussing backend issues mixing CN + EN tech terms",
        [
            # word,    expected
            ("women",    "cn"),
            ("de",       "cn"),
            ("backend",  "en"),
            ("team",     "en"),
            ("zuotian",  "cn"),
            ("deploy",   "en"),
            ("le",       "?"),   # short particle after EN
            ("xinde",    "cn"),
            ("microservice", "en"),
            ("danshi",   "cn"),
            ("latency",  "en"),
            ("haishi",   "cn"),
            ("hen",      "cn"),
            ("gao",      "cn"),
            ("wo",       "cn"),
            ("juede",    "cn"),
            ("xuyao",    "cn"),
            ("optimize", "en"),
            ("yixia",    "cn"),
            ("database", "en"),
            ("query",    "en"),
            ("tebie",    "cn"),
            ("shi",      "cn"),
            ("nage",     "cn"),
            ("join",     "?"),   # short, ambiguous
            ("tai",      "cn"),
            ("duo",      "cn"),
            ("de",       "cn"),
            ("SQL",      "en"),
            ("ni",       "cn"),
            ("neng",     "cn"),
            ("bang",     "cn"),
            ("wo",       "cn"),
            ("review",   "en"),
            ("yixia",    "cn"),
            ("pull",     "en"),
            ("request",  "en"),
            ("ma",       "?"),
            ("wo",       "cn"),
            ("yijing",   "cn"),
            ("zai",      "cn"),
            ("GitHub",   "en"),
            ("shang",    "cn"),
            ("tag",      "?"),
            ("le",       "?"),
            ("ni",       "cn"),
        ],
    ),

    # =========================================================================
    # 2. Japanese student studying abroad, texting a friend
    # "今日の lecture はすごく boring だった。sensei が machine learning の
    #  algorithm について説明したけど、全然わからなかった。
    #  放課後に library で homework をやるつもり。
    #  あとで ramen 食べに行かない？"
    # =========================================================================
    (
        "Japanese student abroad",
        "JP student mixing EN academic terms into Japanese text messages",
        [
            ("kyou",       "jp"),
            ("no",         "jp"),
            ("lecture",    "en"),
            ("wa",         "?"),
            ("sugoku",     "jp"),
            ("boring",     "en"),
            ("datta",      "jp"),
            ("sensei",     "jp"),
            ("ga",         "?"),
            ("machine",    "en"),
            ("learning",   "en"),
            ("no",         "?"),
            ("algorithm",  "en"),
            ("nitsuite",   "jp"),
            ("setsumei",   "jp"),
            ("shita",      "jp"),
            ("kedo",       "jp"),
            ("zenzen",     "jp"),
            ("wakaranakatta", "jp"),
            ("houkago",    "jp"),
            ("ni",         "jp"),
            ("library",    "en"),
            ("de",         "?"),
            ("homework",   "en"),
            ("wo",         "?"),
            ("yaru",       "jp"),
            ("tsumori",    "jp"),
            ("atode",      "jp"),
            ("ramen",      "?"),
            ("tabe",       "jp"),
            ("ni",         "jp"),
            ("ikanai",     "jp"),
        ],
    ),

    # =========================================================================
    # 3. Trilingual group chat — friends planning a trip
    # "Hey guys, 今度の weekend に京都行かない？
    #  我听说那边的 temple すごくきれい。
    #  We should try the matcha ice cream there.
    #  到时候我们可以 take the shinkansen from Tokyo.
    #  めっちゃ楽しみ！"
    # =========================================================================
    (
        "Trilingual trip planning group chat",
        "Three friends switching EN/JP/CN naturally in a group chat",
        [
            ("Hey",        "en"),
            ("guys",       "en"),
            ("kondo",      "jp"),
            ("no",         "?"),
            ("weekend",    "en"),
            ("ni",         "?"),
            ("kyouto",     "jp"),
            ("ikanai",     "jp"),
            ("wo",         "?"),
            ("tingshuo",   "cn"),
            ("nabian",     "cn"),
            ("de",         "cn"),
            ("temple",     "en"),
            ("sugoku",     "jp"),
            ("kirei",      "jp"),
            ("We",         "en"),
            ("should",     "en"),
            ("try",        "en"),
            ("the",        "en"),
            ("matcha",     "?"),
            ("ice",        "en"),
            ("cream",      "en"),
            ("there",      "en"),
            ("daoshihou",  "cn"),
            ("women",      "cn"),
            ("keyi",       "cn"),
            ("take",       "en"),
            ("the",        "en"),
            ("shinkansen", "jp"),
            ("from",       "en"),
            ("Tokyo",      "en"),
            ("meccha",     "jp"),
            ("tanoshimi",  "jp"),
        ],
    ),

    # =========================================================================
    # 4. Chinese ML researcher writing notes
    # "今天的 experiment 结果不太好。我用了 transformer model 但是
    #  accuracy 只有 85%。可能需要 tune 一下 hyperparameter。
    #  另外那个 GPU cluster 的 utilization 太低了，
    #  我让 IT team 帮忙 check 一下 CUDA driver。
    #  明天要在 group meeting 上 present 这个 paper 的 results，
    #  还得准备 slides。"
    # =========================================================================
    (
        "Chinese ML researcher notes",
        "Research notes mixing heavy EN technical vocabulary into CN",
        [
            ("jintian",       "cn"),
            ("de",            "cn"),
            ("experiment",    "en"),
            ("jieguo",        "cn"),
            ("butai",         "cn"),
            ("hao",           "cn"),
            ("wo",            "cn"),
            ("yongle",        "cn"),
            ("transformer",   "en"),
            ("model",         "en"),
            ("danshi",        "cn"),
            ("accuracy",      "en"),
            ("zhiyou",        "cn"),
            ("keneng",        "cn"),
            ("xuyao",         "cn"),
            ("tune",          "en"),
            ("yixia",         "cn"),
            ("hyperparameter","en"),
            ("lingwai",       "cn"),
            ("nage",          "cn"),
            ("GPU",           "en"),
            ("cluster",       "en"),
            ("de",            "cn"),
            ("utilization",   "en"),
            ("tai",           "cn"),
            ("di",            "cn"),
            ("le",            "?"),
            ("wo",            "cn"),
            ("rang",          "cn"),
            ("IT",            "en"),
            ("team",          "en"),
            ("bangmang",      "cn"),
            ("check",         "en"),
            ("yixia",         "cn"),
            ("CUDA",          "en"),
            ("driver",        "en"),
            ("mingtian",      "cn"),
            ("yao",           "cn"),
            ("zai",           "cn"),
            ("group",         "en"),
            ("meeting",       "en"),
            ("shang",         "cn"),
            ("present",       "en"),
            ("zhege",         "cn"),
            ("paper",         "en"),
            ("de",            "cn"),
            ("results",       "en"),
            ("hai",           "cn"),
            ("dei",           "cn"),
            ("zhunbei",       "cn"),
            ("slides",        "en"),
        ],
    ),

    # =========================================================================
    # 5. Japanese game developer in a standup meeting
    # "昨日の sprint で rendering engine の refactoring を終わらせた。
    #  新しい shader の performance がかなり良くなった。
    #  FPS が 60 から 120 に上がった。
    #  次の task は physics engine の collision detection を
    #  implement すること。あと UI の button の animation も
    #  直さないといけない。deadline は来週の金曜日。"
    # =========================================================================
    (
        "Japanese game developer standup",
        "Game dev standup mixing JP with EN programming terms",
        [
            ("kinou",       "jp"),
            ("no",          "jp"),
            ("sprint",      "en"),
            ("de",          "?"),
            ("rendering",   "en"),
            ("engine",      "en"),
            ("no",          "?"),
            ("refactoring", "en"),
            ("wo",          "?"),
            ("owaraseta",   "jp"),
            ("atarashii",   "jp"),
            ("shader",      "en"),
            ("no",          "?"),
            ("performance", "en"),
            ("ga",          "?"),
            ("kanari",      "jp"),
            ("yokunatta",   "jp"),
            ("FPS",         "en"),
            ("ga",          "?"),
            ("kara",        "jp"),
            ("ni",          "jp"),
            ("agatta",      "jp"),
            ("tsugi",       "jp"),
            ("no",          "jp"),
            ("task",        "en"),
            ("wa",          "?"),
            ("physics",     "en"),
            ("engine",      "en"),
            ("no",          "?"),
            ("collision",   "en"),
            ("detection",   "en"),
            ("wo",          "?"),
            ("implement",   "en"),
            ("suru",        "jp"),
            ("koto",        "jp"),
            ("ato",         "jp"),
            ("UI",          "en"),
            ("no",          "?"),
            ("button",      "en"),
            ("no",          "?"),
            ("animation",   "en"),
            ("mo",          "?"),
            ("naosanai",    "jp"),
            ("to",          "?"),
            ("ikenai",      "jp"),
            ("deadline",    "en"),
            ("wa",          "?"),
            ("raishuu",     "jp"),
            ("no",          "jp"),
            ("kinyoubi",    "jp"),
        ],
    ),

    # =========================================================================
    # 6. Trilingual business meeting recap
    # "Thanks everyone for joining the meeting.
    #  关于那个 partnership 的事情，我觉得我们应该
    #  もう少し consider してから decision を出す。
    #  The timeline is tight but we need quality.
    #  日本の client からの feedback はとても positive だった。
    #  我们下周再 discuss 一下 contract 的 details。
    #  Let me know if you have any questions."
    # =========================================================================
    (
        "Trilingual business meeting recap",
        "A meeting summary switching between all three languages naturally",
        [
            ("Thanks",     "en"),
            ("everyone",   "en"),
            ("for",        "en"),
            ("joining",    "en"),
            ("the",        "en"),
            ("meeting",    "en"),
            ("guanyu",     "cn"),
            ("nage",       "cn"),
            ("partnership","en"),
            ("de",         "cn"),
            ("shiqing",    "cn"),
            ("wo",         "cn"),
            ("juede",      "cn"),
            ("women",      "cn"),
            ("yinggai",    "cn"),
            ("mousukoshi", "jp"),
            ("consider",   "en"),
            ("shitekara",  "jp"),
            ("decision",   "en"),
            ("wo",         "?"),
            ("dasu",       "jp"),
            ("The",        "en"),
            ("timeline",   "en"),
            ("is",         "en"),
            ("tight",      "en"),
            ("but",        "en"),
            ("we",         "en"),
            ("need",       "en"),
            ("quality",    "en"),
            ("nihon",      "jp"),
            ("no",         "jp"),
            ("client",     "en"),
            ("kara",       "jp"),
            ("no",         "?"),
            ("feedback",   "en"),
            ("wa",         "?"),
            ("totemo",     "jp"),
            ("positive",   "en"),
            ("datta",      "jp"),
            ("women",      "cn"),
            ("xia",        "cn"),
            ("zhou",       "cn"),
            ("zai",        "cn"),
            ("discuss",    "en"),
            ("yixia",      "cn"),
            ("contract",   "en"),
            ("de",         "cn"),
            ("details",    "en"),
            ("Let",        "en"),
            ("me",         "?"),
            ("know",       "en"),
            ("if",         "en"),
            ("you",        "en"),
            ("have",       "en"),
            ("any",        "en"),
            ("questions",  "en"),
        ],
    ),
]


def run_paragraph(title, desc, word_expectations):
    """Run detection on a paragraph and report results."""
    words = [w for w, _ in word_expectations]
    expected = [e for _, e in word_expectations]

    results = detect_with_context(words)

    correct = 0
    wrong = 0
    ambiguous_ok = 0
    total_non_ambiguous = 0
    errors = []

    for i, ((word, lang, conf, probs), exp) in enumerate(zip(results, expected)):
        if exp == "?":
            ambiguous_ok += 1
            marker = "~"
        elif lang == exp or (exp == "cn" and lang == "chinese") or \
             (exp == "jp" and lang == "japanese") or (exp == "en" and lang == "english"):
            correct += 1
            total_non_ambiguous += 1
            marker = "✓"
        else:
            wrong += 1
            total_non_ambiguous += 1
            marker = "✗"
            errors.append((word, exp, lang, conf))

        # Map short names
        exp_display = {"cn": "chinese", "jp": "japanese", "en": "english", "?": "any"}.get(exp, exp)
        print(f"  {marker} {word:20s}  expect={exp_display:8s}  got={lang:8s}  ({conf:.0%})")

    accuracy = correct / total_non_ambiguous * 100 if total_non_ambiguous > 0 else 0
    print(f"\n  Score: {correct}/{total_non_ambiguous} non-ambiguous correct ({accuracy:.0f}%), "
          f"{ambiguous_ok} ambiguous skipped")
    if errors:
        print(f"  Errors:")
        for word, exp, got, conf in errors:
            print(f"    {word}: expected {exp}, got {got} ({conf:.0%})")
    return correct, total_non_ambiguous, wrong


def main():
    total_correct = 0
    total_checked = 0
    total_wrong = 0

    for title, desc, word_expectations in PARAGRAPHS:
        print(f"\n{'='*70}")
        print(f"  {title}")
        print(f"  {desc}")
        print(f"{'='*70}")
        c, t, w = run_paragraph(title, desc, word_expectations)
        total_correct += c
        total_checked += t
        total_wrong += w

    print(f"\n{'='*70}")
    print(f"  OVERALL: {total_correct}/{total_checked} "
          f"({total_correct/total_checked*100:.0f}%) non-ambiguous words correct")
    print(f"  {total_wrong} errors")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
