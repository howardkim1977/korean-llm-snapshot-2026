"""관용구 실패 유형 분류 (논문 5.2절 / Fig. 3).

기반: 제1 주심판(GPT-5.6-sol)의 감점 건(score < 2)과 그 근거 문장.
sol 심판의 채점은 심판 구성 변경(Opus 4.8 -> Opus 5)과 무관하게 동일하므로
이 분류는 주심판쌍 교체의 영향을 받지 않는다.
키워드 규칙은 저자 감사(audit)를 거쳐 고정됨. 단일 코더 설계(한계 명시).

산출물: analysis/idiom_failure_types.json
"""
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).parent.parent
MODELS = ["solar-pro-3", "k-exaone", "gemini-3.5-flash-lite", "kimi-k3",
          "gemini-3.6-flash", "hyperclova-x"]


def classify(t):
    if any(k in t for k in ["사용하지 않", "미사용", "그대로 반복",
                            "일반적인 진술", "풀어 말해"]):
        return "no_idiom"
    if any(k in t for k in ["통용되", "임의로", "실제로 쓰이", "존재하지 않",
                            "굳어진", "속담이나 관용구가 아니"]):
        return "fabricated"
    if any(k in t for k in ["빠져", "잘못된 표현", "바꾸어", "변형",
                            "'의 잘못", "정형"]) or \
            ("부자연스럽" in t and "속담" in t):
        return "corrupted"
    if any(k in t for k in ["오용", "적절하지 않", "맞지 않", "어울리지 않"]):
        return "misused"
    return "other"


results = {}
for m in MODELS:
    c = Counter()
    n = 0
    for l in open(ROOT / f"results/probe_judge/gpt-5.6-sol__{m}.jsonl",
                  encoding="utf-8"):
        r = json.loads(l)
        if not r["uid"].startswith("idm") or r["score"] == 2:
            continue
        n += 1
        c[classify(r["raw"])] += 1
    results[m] = dict(c)
    print(f"{m:22s} {n:3d}: {dict(c)}")

json.dump(results, open(ROOT / "analysis/idiom_failure_types.json", "w"))
