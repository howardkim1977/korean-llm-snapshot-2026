"""파일럿(2026-07-23 01시, 벤치마크당 앞 50문항 = 200문항)과 메인 실행(같은 날 이후)의 동일 문항 응답 일치도.
같은 템플릿(t0), temperature 0, 추론 끔. 파일럿은 무작위 표본이 아니라 편의 표본이며 HCX-007은 파일럿 이후 추가되어 없다.
두 실행의 저장 응답(content)을 현재 파서(run_eval.parse_answer)로 다시 파싱해 파서 변경 영향을 제거한다.
산출: analysis/retest_stability.json"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
import run_eval
parse = getattr(run_eval, "parse_answer", None) or getattr(run_eval, "extract_answer")

def load(run, m):
    out = {}
    p = ROOT / "results" / run / f"{m}.jsonl"
    for l in open(p, encoding="utf-8"):
        r = json.loads(l); out[r["uid"]] = r
    return out

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z*z/n; c = p + z*z/(2*n); h = z*((p*(1-p)/n + z*z/(4*n*n))**0.5)
    return [round((c-h)/d, 3), round((c+h)/d, 3)]

res = {"n_items": 200, "note": "pilot = first 50 items per benchmark; HCX-007 absent", "endpoints": {}}
tot_same = tot = 0
for m in ["k-exaone", "solar-pro-3", "kimi-k3", "gemini-3.6-flash", "gemini-3.5-flash-lite"]:
    a, b = load("pilot", m), load("main", m)
    common = sorted(u for u in a if u in b)
    def ans(r):
        try: return parse(r.get("content") or "")
        except TypeError: return r.get("parsed")
    pa = {u: ans(a[u]) for u in common}; pb = {u: ans(b[u]) for u in common}
    same = sum(pa[u] == pb[u] for u in common)
    ca = sum(pa[u] == a[u]["gold"] for u in common); cb = sum(pb[u] == b[u]["gold"] for u in common)
    flip = sum((pa[u] == a[u]["gold"]) != (pb[u] == b[u]["gold"]) for u in common)
    res["endpoints"][m] = {"n": len(common), "same_answer": round(same/len(common), 3), "same_answer_ci": wilson(same, len(common)),
                           "acc_pilot": round(ca/len(common), 3), "acc_main": round(cb/len(common), 3), "correctness_flips": flip}
    tot_same += same; tot += len(common)
res["pooled_same_answer"] = round(tot_same / tot, 3)
json.dump(res, open(ROOT / "analysis" / "retest_stability.json", "w"), indent=1)
print(json.dumps(res, indent=1))
