#!/usr/bin/env python3
"""Test the user-provided trilingual article paragraphs."""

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

SENTENCE_ENDINGS = set(".!?。！？")


def setup():
    ngram = NgramModel()
    jp = JapaneseIME()
    cn = ChineseIME(ngram_model=ngram)
    en = EnglishModule()
    det = LanguageDetector(jp, cn, en)
    return det


DET = setup()


def detect_with_context(words, det=DET):
    results = []
    last_lang = ""
    last_conf = 0.0
    for w in words:
        probs = det.detect(w)
        top_prob = max(probs.values())
        if last_lang and top_prob < 0.7:
            cs = max(0.0, min(1.0, (last_conf - 0.40) / 0.25))
            base_boost = 0.25 if len(w) <= 3 else 0.12
            boost = base_boost * cs
            for k in probs:
                if k == last_lang:
                    probs[k] = min(1.0, probs[k] + boost)
                else:
                    probs[k] = max(0.0, probs[k] - boost / 2)
            total = sum(probs.values())
            if total > 0:
                probs = {k: v / total for k, v in probs.items()}
        lang = max(probs, key=probs.get)
        conf = max(probs.values())
        results.append((w, lang, conf))
        if any(ch in w for ch in SENTENCE_ENDINGS):
            last_lang = ""
            last_conf = 0.0
        else:
            last_lang = lang
            last_conf = conf
    return results


def parse_expected(line):
    """Parse 'word=lang word=lang ...' into list of (word, lang)."""
    pairs = []
    for token in line.strip().split():
        if "=" not in token:
            continue
        word, lang = token.split("=", 1)
        pairs.append((word, lang))
    return pairs


PARAGRAPHS = [
    (
        "Paragraph 1: Chinese tech worker",
        "wo zai shanghai zuo software engineer yi jing hao ji nian le wo juede zhege tech shenghuo hen you yisi yinwei mei tian dou you xin de problem yao solve women team zuo ML platform ranhou tongshi ye yao maintain API he database architecture you shihou wo he product manager shuo ni kan zhege UI design hen hao keshi backend performance bu gou suoyi women yao yong GPU he CUDA lai optimize model training danshi lao ban chang chang wen wo zhege feature shenme shihou keyi ship women dou shuo soon soon keshi zhidao ziji de schedule hen luan you shihou wo he ta discussion HTTP request latency hai you AWS deployment strategy ye hui liao yi dian kung fu philosophy yinwei ta shuo startup zuo shi yao you yi dian tai chi xin tai bu yao tai ji zhang wo ting le ye juede you dian daoli danshi code review hai shi yao serious",
        "wo=cn zai=cn shanghai=cn zuo=cn software=en engineer=en yi=cn jing=cn hao=cn ji=cn nian=cn le=cn wo=cn juede=cn zhege=cn tech=en shenghuo=cn hen=cn you=cn yisi=cn yinwei=cn mei=cn tian=cn dou=cn you=cn xin=cn de=cn problem=en yao=cn solve=en women=cn team=en zuo=cn ML=en platform=en ranhou=cn tongshi=cn ye=cn yao=cn maintain=en API=en he=cn database=en architecture=en you=cn shihou=cn wo=cn he=cn product=en manager=en shuo=cn ni=cn kan=cn zhege=cn UI=en design=en hen=cn hao=cn keshi=cn backend=en performance=en bu=cn gou=cn suoyi=cn women=cn yao=cn yong=cn GPU=en he=cn CUDA=en lai=cn optimize=en model=en training=en danshi=cn lao=cn ban=cn chang=cn chang=cn wen=cn wo=cn zhege=cn feature=en shenme=cn shihou=cn keyi=cn ship=en women=cn dou=cn shuo=cn soon=en soon=en keshi=cn zhidao=cn ziji=cn de=cn schedule=en hen=cn luan=cn you=cn shihou=cn wo=cn he=cn ta=cn discussion=en HTTP=en request=en latency=en hai=cn you=cn AWS=en deployment=en strategy=en ye=cn hui=cn liao=cn yi=cn dian=cn kung=en fu=en philosophy=en yinwei=cn ta=cn shuo=cn startup=en zuo=cn shi=cn yao=cn you=cn yi=cn dian=cn tai=en chi=en xin=cn tai=cn bu=cn yao=cn tai=cn ji=cn zhang=cn wo=cn ting=cn le=cn ye=cn juede=cn you=cn dian=cn daoli=cn danshi=cn code=en review=en hai=cn shi=cn yao=cn serious=en",
    ),
    (
        "Paragraph 2: Japanese ML engineer",
        "watashi ha tokyo no startup de hataraite imasu main job ha ML infrastructure engineer desu mainichi team to standup meeting shite sorekara code review mo shimasu kyou ha watashi ha GPU cluster no issue wo debug shite imashita kinou ha CUDA driver update shita kedo performance ga yokunatta ka wakaranakatta node mata test shite mimashita watashi no senpai ha anime ga suki desu soshite ramen to sushi no hanashi mo yoku shimasu toki doki kare ha cloud architecture ni tsuite sensei mitai ni setsumei shite kuremasu demo watashi ha mada AWS SDK no subete no function ga dekiru wake ja arimasen kedo ganbatte manande imasu",
        "watashi=jp ha=jp tokyo=jp no=jp startup=en de=jp hataraite=jp imasu=jp main=en job=en ha=jp ML=en infrastructure=en engineer=en desu=jp mainichi=jp team=en to=jp standup=en meeting=en shite=jp sorekara=jp code=en review=en mo=jp shimasu=jp kyou=jp ha=jp watashi=jp ha=jp GPU=en cluster=en no=jp issue=en wo=jp debug=en shite=jp imashita=jp kinou=jp ha=jp CUDA=en driver=en update=en shita=jp kedo=jp performance=en ga=jp yokunatta=jp ka=jp wakaranakatta=jp node=jp mata=jp test=en shite=jp mimashita=jp watashi=jp no=jp senpai=jp ha=jp anime=jp ga=jp suki=jp desu=jp soshite=jp ramen=jp to=jp sushi=jp no=jp hanashi=jp mo=jp yoku=jp shimasu=jp toki=jp doki=jp kare=jp ha=jp cloud=en architecture=en ni=jp tsuite=jp sensei=jp mitai=jp ni=jp setsumei=jp shite=jp kuremasu=jp demo=jp watashi=jp ha=jp mada=jp AWS=en SDK=en no=jp subete=jp no=jp function=en ga=jp dekiru=jp wake=jp ja=jp arimasen=jp kedo=jp ganbatte=jp manande=jp imasu=jp",
    ),
    (
        "Paragraph 3: English perspective on Asian tech",
        "Working in tech in Asia feels like living inside three operating systems at the same time sometimes wo zai meeting li ting dao tongshi shuo zhege design bu tai hao then another engineer suddenly says watashi ha mou sukoshi simple na UI ga ii to omoimasu and everyone nods even the manager he just writes notes in the shared database document In our office everyone drinks matcha or coffee and debates about ML models and feng shui desk layout at the same time Some engineers talk about the anime industry or manga trends while others discuss GPU memory limits The culture is a mix of startup energy and old philosophy like yin yang balance or qi flow in the office space sometimes people even compare debugging to kung fu practice slow careful movement until the problem disappears",
        "Working=en in=en tech=en in=en Asia=en feels=en like=en living=en inside=en three=en operating=en systems=en at=en the=en same=en time=en sometimes=en wo=cn zai=cn meeting=en li=cn ting=cn dao=cn tongshi=cn shuo=cn zhege=cn design=en bu=cn tai=cn hao=cn then=en another=en engineer=en suddenly=en says=en watashi=jp ha=jp mou=jp sukoshi=jp simple=en na=jp UI=en ga=jp ii=jp to=jp omoimasu=jp and=en everyone=en nods=en even=en the=en manager=en he=en just=en writes=en notes=en in=en the=en shared=en database=en document=en In=en our=en office=en everyone=en drinks=en matcha=en or=en coffee=en and=en debates=en about=en ML=en models=en and=en feng=en shui=en desk=en layout=en at=en the=en same=en time=en Some=en engineers=en talk=en about=en the=en anime=en industry=en or=en manga=en trends=en while=en others=en discuss=en GPU=en memory=en limits=en The=en culture=en is=en a=en mix=en of=en startup=en energy=en and=en old=en philosophy=en like=en yin=en yang=en balance=en or=en qi=en flow=en in=en the=en office=en space=en sometimes=en people=en even=en compare=en debugging=en to=en kung=en fu=en practice=en slow=en careful=en movement=en until=en the=en problem=en disappears=en",
    ),
    (
        "Paragraph 4: Trilingual chaos",
        "sometimes wo hui shuo watashi ha engineer desu keshi ye shi yi ge xihuan writing blog de ren zuotian night watashi ha code review shite mashita ranhou suddenly wo xiang dao yi ge idea suoyi dakara watashi ha quick note wo de laptop li kaita shi about startup culture in asia he she and you women men dou zai tong yi ge ecosystem li sometimes watashi ha sushi taberu sometimes wo he tongshi qu chi dim sum ranhou discussion API design ta shuo sore ha muzukashikunakatta kedo wo juede hai shi you dian complex demo if we change database schema maybe everyone dekiru better integration yinwei team communication hen zhongyao soshite good UI to clear HTTP API documentation makes everyone work faster",
        "sometimes=en wo=cn hui=cn shuo=cn watashi=jp ha=jp engineer=en desu=jp keshi=cn ye=cn shi=cn yi=cn ge=cn xihuan=cn writing=en blog=en de=cn ren=cn zuotian=cn night=en watashi=jp ha=jp code=en review=en shite=jp mashita=jp ranhou=cn suddenly=en wo=cn xiang=cn dao=cn yi=cn ge=cn idea=en suoyi=cn dakara=jp watashi=jp ha=jp quick=en note=en wo=? de=? laptop=en li=cn kaita=jp shi=? about=en startup=en culture=en in=en asia=en he=en she=en and=en you=en women=en men=en dou=cn zai=cn tong=cn yi=cn ge=cn ecosystem=en li=? sometimes=en watashi=jp ha=jp sushi=? taberu=jp sometimes=en wo=cn he=cn tongshi=cn qu=cn chi=cn dim=en sum=en ranhou=cn discussion=en API=en design=en ta=cn shuo=cn sore=jp ha=jp muzukashikunakatta=jp kedo=jp wo=cn juede=cn hai=cn shi=cn you=cn dian=cn complex=en demo=jp if=en we=en change=en database=en schema=en maybe=en everyone=en dekiru=jp better=en integration=en yinwei=cn team=en communication=en hen=cn zhongyao=cn soshite=jp good=en UI=en to=jp clear=en HTTP=en API=en documentation=en makes=en everyone=en work=en faster=en",
    ),
]


def run_paragraph(title, text, expected_str):
    words = text.split()
    expected_pairs = parse_expected(expected_str)

    # Verify alignment
    if len(words) != len(expected_pairs):
        print(f"  WARNING: word count mismatch: {len(words)} words vs {len(expected_pairs)} expected")
        # Try to align by word matching
        exp_dict = {w: l for w, l in expected_pairs}

    results = detect_with_context(words)

    correct = 0
    wrong = 0
    ambiguous = 0
    total_checked = 0
    errors = []

    for i, (word, exp_word, exp_lang) in enumerate(
        zip(words, [w for w, _ in expected_pairs], [l for _, l in expected_pairs])
    ):
        if i >= len(results):
            break
        _, got_lang, conf = results[i]

        if exp_lang == "?":
            ambiguous += 1
            marker = "~"
        elif _lang_match(got_lang, exp_lang):
            correct += 1
            total_checked += 1
            marker = "✓"
        else:
            wrong += 1
            total_checked += 1
            marker = "✗"
            errors.append((word, exp_lang, got_lang, conf))

        exp_display = {"cn": "chinese", "jp": "japanese", "en": "english", "?": "any"}.get(
            exp_lang, exp_lang
        )
        print(f"  {marker} {word:22s}  expect={exp_display:8s}  got={got_lang:8s}  ({conf:.0%})")

    accuracy = correct / total_checked * 100 if total_checked > 0 else 0
    print(
        f"\n  Score: {correct}/{total_checked} ({accuracy:.0f}%), "
        f"{ambiguous} ambiguous, {wrong} errors"
    )
    if errors:
        print(f"  Errors:")
        for word, exp, got, conf in errors:
            print(f"    {word}: expected {exp}, got {got} ({conf:.0%})")
    return correct, total_checked, wrong


def _lang_match(got, exp):
    mapping = {"cn": "chinese", "jp": "japanese", "en": "english"}
    return got == mapping.get(exp, exp)


def main():
    total_c, total_t, total_w = 0, 0, 0
    for title, text, expected in PARAGRAPHS:
        print(f"\n{'='*72}")
        print(f"  {title}")
        print(f"{'='*72}")
        c, t, w = run_paragraph(title, text, expected)
        total_c += c
        total_t += t
        total_w += w

    print(f"\n{'='*72}")
    print(f"  OVERALL: {total_c}/{total_t} ({total_c/total_t*100:.0f}%)")
    print(f"  {total_w} errors")
    print(f"{'='*72}")


if __name__ == "__main__":
    main()
