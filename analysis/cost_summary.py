"""연구 비용 집계 (논문 5.4절 수치의 산출 코드).

보존된 성공 콜 로그(results/)의 토큰 사용량 x 평가 시점 표시 단가.
재시도 중간 사용량은 로그에 보존되지 않음(RECOLLECTION_NOTE.md 참조).
HCX-007은 원화 과금(1.25/5.0 KRW per 1k tokens), 1 USD = 1,380 KRW 환산.
"""
import json
from pathlib import Path

ROOT = Path(__file__).parent.parent
KRW_PER_USD = 1380.0

# 평가 시점 표시 단가, USD per M tokens (in, out). run_eval.MODELS와 동일.
ENDPOINT_PRICES = {
    "k-exaone": (0.20, 0.80),
    "solar-pro-3": (0.15, 0.60),
    "hyperclova-x": None,  # KRW 과금: 1.25 / 5.0 KRW per 1k tokens
    "kimi-k3": (3.00, 15.00),
    "gemini-3.6-flash": (1.50, 7.50),
    "gemini-3.5-flash-lite": (0.30, 2.50),
}
HCX_KRW_PER_TOKEN = (1.25 / 1000, 5.0 / 1000)

# 평가 시점 OpenRouter 표시 단가, USD per M tokens (in, out).
JUDGE_PRICES = {
    "gpt-5.6-sol": (5.00, 30.00),
    "opus-5": (5.00, 25.00),
    "gpt-5.2": (1.75, 14.00),
    "opus-4.8": (5.00, 25.00),
}


def tokens(path):
    i = o = 0
    for l in open(path, encoding="utf-8"):
        r = json.loads(l)
        i += r.get("in_tok") or 0
        o += r.get("out_tok") or 0
    return i, o


def usd(model, i, o):
    if model == "hyperclova-x":
        krw = i * HCX_KRW_PER_TOKEN[0] + o * HCX_KRW_PER_TOKEN[1]
        return krw / KRW_PER_USD
    pi, po = ENDPOINT_PRICES[model]
    return (i * pi + o * po) / 1e6


total = 0.0
print("=== 엔드포인트 비용 (런별) ===")
by_model = {}
for p in sorted(ROOT.glob("results/*/*.jsonl")):
    if p.parent.name == "probe_judge":
        continue
    m = p.stem
    if m not in ENDPOINT_PRICES:
        continue
    i, o = tokens(p)
    c = usd(m, i, o)
    by_model.setdefault(m, 0.0)
    by_model[m] += c
    total += c
    print(f"{p.parent.name:14s} {m:22s} in {i/1e6:6.2f}M out {o/1e6:6.2f}M  ${c:6.2f}")
print("\n모델별 합계:", {m: round(c, 2) for m, c in sorted(by_model.items())})

print("\n=== 심판 비용 ===")
judge_total = 0.0
for j, (pi, po) in JUDGE_PRICES.items():
    i = o = 0
    for p in sorted(ROOT.glob(f"results/probe_judge/{j}__*.jsonl")):
        a, b = tokens(p)
        i += a
        o += b
    c = (i * pi + o * po) / 1e6
    judge_total += c
    print(f"{j:12s} in {i/1e6:.2f}M out {o/1e6:.2f}M  ${c:.2f}")

grand = total + judge_total
print(f"\n엔드포인트 합계 ${total:.2f} + 심판 합계 ${judge_total:.2f} = 총 ${grand:.2f}")
print("(표시 단가 기준 추정; 실제 청구액은 라우팅에 따라 더 낮을 수 있음)")
