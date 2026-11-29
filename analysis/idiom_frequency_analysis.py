"""관용구 빈도 층화 분석 (R2-2). [2026-09-07 수정: Spearman 동점 평균 순위 처리, 문항 빈도 = 허용 표현별 문서 수의 최댓값으로 정의 명시] 입력: analysis/idiom_frequency_counts.json + results/probe_judge/{primary}__{model}.jsonl
- 문항 빈도 = 두 말뭉치 문서 수의 합(max 기준 표현)의 log1p 평균(말뭉치별 정규화 후 평균). 3분위로 층화.
- 분위별: 엔드포인트별 평균, 글로벌3−국산3 격차(문항 대응 부트스트랩 CI), HCX−K-EXAONE 대비
- 로그빈도와 문항별 격차의 Spearman 상관(부트스트랩 CI)
산출: analysis/idiom_frequency_analysis.json
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
MODELS = ["k-exaone", "solar-pro-3", "hyperclova-x", "kimi-k3", "gemini-3.6-flash", "gemini-3.5-flash-lite"]
KOR, GLOB = MODELS[:3], MODELS[3:]
PRIMARY = ["gpt-5.6-sol", "opus-5"]
B = 5000
rng = np.random.default_rng(8805)

F = json.load(open(ROOT / "analysis/idiom_frequency_counts.json", encoding="utf-8"))
corpora = list(F["corpora"])
uids = sorted(F["per_item"])
# 문항 빈도 = 허용 표현 각각의 문서 수 중 최댓값(max). 말뭉치별 log1p(max)를 단순 평균.
logf = {}
for u in uids:
    vals = [np.log1p(F["per_item"][u][c]["max"]) for c in corpora]
    logf[u] = float(np.mean(vals))
raw = {u: {c: F["per_item"][u][c]["max"] for c in corpora} for u in uids}

J = {}
for m in MODELS:
    sc = {}
    for j in PRIMARY:
        for l in open(ROOT / f"results/probe_judge/{j}__{m}.jsonl", encoding="utf-8"):
            r = json.loads(l)
            if r["uid"].startswith("idm") and r.get("score") is not None:
                sc.setdefault(r["uid"], []).append(r["score"])
    J[m] = {u: float(np.mean(v)) for u, v in sc.items()}
uids = [u for u in uids if all(u in J[m] for m in MODELS)]
S = np.array([[J[m][u] for u in uids] for m in MODELS])          # models x items
gap_item = S[[MODELS.index(m) for m in GLOB]].mean(0) - S[[MODELS.index(m) for m in KOR]].mean(0)
lf = np.array([logf[u] for u in uids])


def ci_mean(x):
    bs = [x[rng.choice(len(x), len(x))].mean() for _ in range(B)]
    return [round(float(x.mean()), 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]


def spearman(a, b):
    """동점을 평균 순위로 처리 (scipy.stats.rankdata average). 빈도와 0-2 점수 모두 동점이 많다."""
    from scipy.stats import rankdata
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


out = {"n_items": len(uids), "corpora": corpora,
       "zero_doc_items": {c: [u for u in uids if raw[u][c] == 0] for c in corpora},
       "freq_summary": {c: {"median_max_docs": float(np.median([raw[u][c] for u in uids])),
                            "min": int(min(raw[u][c] for u in uids)), "max": int(max(raw[u][c] for u in uids))}
                        for c in corpora}}
q = np.percentile(lf, [100 / 3, 200 / 3])
tert = np.where(lf <= q[0], "low", np.where(lf <= q[1], "mid", "high"))
out["tertiles"] = {}
for t in ("low", "mid", "high"):
    idx = np.where(tert == t)[0]
    hcx, exa, sol = (MODELS.index(m) for m in ("hyperclova-x", "k-exaone", "solar-pro-3"))
    out["tertiles"][t] = {"n": int(len(idx)),
                          "logf_range": [round(float(lf[idx].min()), 2), round(float(lf[idx].max()), 2)],
                          "endpoint_means": {m: round(float(S[i, idx].mean()), 3) for i, m in enumerate(MODELS)},
                          "gap_global_minus_korean": ci_mean(gap_item[idx]),
                          "hcx_minus_exaone": ci_mean(S[hcx, idx] - S[exa, idx]),
                          "hcx_minus_solar": ci_mean(S[hcx, idx] - S[sol, idx])}
rho = spearman(lf, gap_item)
bs = []
for _ in range(B):
    bi = rng.choice(len(uids), len(uids))
    bs.append(spearman(lf[bi], gap_item[bi]))
out["spearman_logf_vs_gap"] = [round(rho, 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]
out["spearman_logf_vs_endpoint"] = {m: round(spearman(lf, S[i]), 3) for i, m in enumerate(MODELS)}
# 전체 격차 (참고)
out["gap_all"] = ci_mean(gap_item)
out["items"] = {u: {"logf": round(logf[u], 3), "tertile": str(tert[i]), "gap": round(float(gap_item[i]), 3),
                    **{c: raw[u][c] for c in corpora}} for i, u in enumerate(uids)}
json.dump(out, open(ROOT / "analysis/idiom_frequency_analysis.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"items {len(uids)}; 0-doc items:", {c: len(v) for c, v in out['zero_doc_items'].items()}, "; freq:", out["freq_summary"])
for t in ("low", "mid", "high"):
    r = out["tertiles"][t]
    print(f"{t:4s} n={r['n']:2d} logf {r['logf_range']}  gap {r['gap_global_minus_korean']}  hcx-exa {r['hcx_minus_exaone']}  "
          + " ".join(f"{m[:6]}={v:.2f}" for m, v in r["endpoint_means"].items()))
print("Spearman(logf, gap):", out["spearman_logf_vs_gap"], "| per endpoint:", out["spearman_logf_vs_endpoint"])
print("gap all:", out["gap_all"])
