"""국산 판정자 민감도 분석 (ETRI Major Revision R1 2-4 대응, 2026-09-06).

판정자: 글로벌 4종(judge.py: gpt-5.6-sol, opus-5, gpt-5.2, opus-4.8)
      + 국산 2종(judge_kr.py: hcx-007 = 참여 모델 자신, k-exaone-2.0 = 참여 모델의 같은 계열 후속).
검정 논리: 국산 판정자의 (계열) 자기선호 편향은 국산 쪽으로 작용하므로, 그래도 글로벌이 앞서면
"글로벌 판정자 편향" 설명은 보수적으로 기각된다.

산출 (analysis/kr_judge_sensitivity.json):
  - 판정자별 모델 평균(hon/idm/gen_mean), 순위, 주판정(gpt-5.6-sol+opus-5 평균) 순위와의 Kendall tau
  - 집단 격차(글로벌3 - 국산3, 플래그십2 - 국산3) 판정자별 + 자기 제외 합성 국산 판정자, 문항 대응 부트스트랩 CI
  - 자기선호 지수(SPI): 자기(계열) 출력에서의 (자기 - 참조판정자) 차이 - 비자기 출력에서의 같은 차이
  - 전문가 180문항 합의(3인 평균 반올림)와의 QWK, 판정자별
사용: python analysis/kr_judge_sensitivity.py
"""
import csv
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "analysis/expert_eval"))
from expert_agreement import qwk  # noqa: E402

GLOBAL_J = ["gpt-5.6-sol", "opus-5", "gpt-5.2", "opus-4.8"]
PRIMARY = ["gpt-5.6-sol", "opus-5"]
KR_J = {"hcx-007": "hyperclova-x", "k-exaone-2.0": "k-exaone"}  # 판정자 -> 같은 계열의 참여 엔드포인트
ALL_J = GLOBAL_J + list(KR_J)
MODELS = ["k-exaone", "solar-pro-3", "hyperclova-x",
          "kimi-k3", "gemini-3.6-flash", "gemini-3.5-flash-lite"]
KOR = ["k-exaone", "solar-pro-3", "hyperclova-x"]
GLOB = ["kimi-k3", "gemini-3.6-flash", "gemini-3.5-flash-lite"]
FLAG = ["kimi-k3", "gemini-3.6-flash"]
B = 5000
rng = np.random.default_rng(8802)
KRW_PER_USD = 1380.0


def load(judge):
    out, tok = {}, [0, 0]
    for m in MODELS:
        d = {}
        for l in open(ROOT / f"results/probe_judge/{judge}__{m}.jsonl", encoding="utf-8"):
            r = json.loads(l)
            if r.get("score") is not None:
                d[r["uid"]] = r["score"]  # 재시도 기록이 있으면 나중 것이 이김
                tok[0] += r.get("in_tok") or 0
                tok[1] += r.get("out_tok") or 0
        out[m] = d
    return out, tok


S, TOK = {}, {}
for j in ALL_J:
    S[j], TOK[j] = load(j)
uids = sorted(set.intersection(*[set(S[j][m]) for j in ALL_J for m in MODELS]))
n = len(uids)
idx_h = [i for i, u in enumerate(uids) if u.startswith("hon")]
idx_i = [i for i, u in enumerate(uids) if u.startswith("idm")]
coverage = {j: {m: len(S[j][m]) for m in MODELS} for j in ALL_J}

M = {j: np.array([[S[j][m][u] for u in uids] for m in MODELS], float) for j in ALL_J}
M["primary"] = (M[PRIMARY[0]] + M[PRIMARY[1]]) / 2
M["kr-both"] = (M["hcx-007"] + M["k-exaone-2.0"]) / 2
comp = np.zeros((len(MODELS), n))
for i, m in enumerate(MODELS):  # 응답 모델과 같은 계열의 국산 판정자는 제외
    js = [j for j, own in KR_J.items() if own != m]
    comp[i] = np.mean([M[j][i] for j in js], axis=0)
M["kr-self-excluded"] = comp


def gen_means(X, ih=None, ii=None):
    ih = idx_h if ih is None else ih
    ii = idx_i if ii is None else ii
    return (X[:, ih].mean(1) + X[:, ii].mean(1)) / 2


def model_table(X):
    return {m: {"hon": round(float(X[i, idx_h].mean()), 3),
                "idm": round(float(X[i, idx_i].mean()), 3),
                "gen_mean": round(float(gen_means(X)[i]), 3)} for i, m in enumerate(MODELS)}


def rank(X):
    g = gen_means(X)
    return [MODELS[i] for i in np.argsort(-g)]


def kendall(X, Y):
    gx, gy = gen_means(X), gen_means(Y)
    c = d = 0
    for a, b in combinations(range(len(MODELS)), 2):
        s = np.sign(gx[a] - gx[b]) * np.sign(gy[a] - gy[b])
        c += s > 0
        d += s < 0
    return float((c - d) / (len(MODELS) * (len(MODELS) - 1) / 2))


def boot_strat():
    return rng.choice(idx_h, len(idx_h)), rng.choice(idx_i, len(idx_i))


def gap_ci(X, glob):
    gi = [MODELS.index(m) for m in glob]
    ki = [MODELS.index(m) for m in KOR]

    def gap(ih, ii):
        g = gen_means(X, ih, ii)
        return g[gi].mean() - g[ki].mean()
    point = gap(idx_h, idx_i)
    bs = [gap(*boot_strat()) for _ in range(B)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return [round(float(point), 3), round(float(lo), 3), round(float(hi), 3)]


def contrast_ci(X, a, b, idx):
    """모델 a - 모델 b, 문항 대응(idx 부분집합) 부트스트랩."""
    ia, ib = MODELS.index(a), MODELS.index(b)
    d = X[ia, idx] - X[ib, idx]
    bs = [d[rng.choice(len(d), len(d))].mean() for _ in range(B)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return [round(float(d.mean()), 3), round(float(lo), 3), round(float(hi), 3)]


def spi(judge, own, ref):
    """자기선호 지수: (자기 계열 출력에서 judge - ref) - (비자기 출력에서 judge - ref)."""
    R = np.mean([M[j] for j in ref], axis=0)
    D = M[judge] - R
    io = MODELS.index(own)
    others = [i for i in range(len(MODELS)) if i != io]
    point = D[io].mean() - D[others].mean()
    bs = []
    for _ in range(B):
        bi = rng.choice(n, n)
        bs.append(D[io, bi].mean() - D[others][:, bi].mean())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"d_self": round(float(D[io].mean()), 3),
            "d_other": round(float(D[others].mean()), 3),
            "spi": round(float(point), 3),
            "ci95": [round(float(lo), 3), round(float(hi), 3)]}


# ---- 전문가 180문항 합의 vs 판정자 ----
def expert_consensus():
    key = {k["sample_id"]: k for k in
           json.load(open(ROOT / "analysis/expert_eval/expert_eval_key.json", encoding="utf-8"))}
    order = sorted(key)
    clean = ROOT / "analysis/expert_eval/returned/clean"
    raters = []
    for r in "ABC":
        sc = {}
        for f in (f"rater_{r}_sheet.csv", f"rater_{r}_supplement.csv"):
            for row in csv.DictReader(open(clean / f, encoding="utf-8-sig")):
                v = (row.get("score(0-2)") or "").strip()
                if v:
                    sc[row["sample_id"]] = int(float(v))
        raters.append([sc[s] for s in order])
    human_round = [int(round(x)) for x in np.mean(raters, axis=0)]
    return key, order, human_round


def qwk_ci(a, b):
    a, b = np.asarray(a), np.asarray(b)
    k = qwk(a, b)
    bs = []
    for _ in range(B):
        bi = rng.choice(len(a), len(a))
        bs.append(qwk(a[bi], b[bi]))
    bs = [x for x in bs if not np.isnan(x)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return [round(float(k), 3), round(float(lo), 3), round(float(hi), 3)]


def main():
    out = {"n_common_uids": n, "n_hon": len(idx_h), "n_idm": len(idx_i), "coverage": coverage,
           "tokens": {j: {"in": TOK[j][0], "out": TOK[j][1]} for j in KR_J}}
    hcx_krw = TOK["hcx-007"][0] * 1.25 / 1000 + TOK["hcx-007"][1] * 5.0 / 1000
    out["cost"] = {"hcx-007_krw": round(hcx_krw), "hcx-007_usd": round(hcx_krw / KRW_PER_USD, 2),
                   "k-exaone-2.0": "tokens only (Friendli 단가 별도 확인)"}
    print(f"공통 문항 {n} (hon {len(idx_h)}, idm {len(idx_i)}); 커버리지 "
          + ", ".join(f"{j}:{min(coverage[j].values())}-{max(coverage[j].values())}" for j in KR_J))

    views = ALL_J + ["primary", "kr-both", "kr-self-excluded"]
    out["model_means"] = {v: model_table(M[v]) for v in views}
    out["rank"] = {v: rank(M[v]) for v in views}
    out["tau_vs_primary"] = {v: round(kendall(M[v], M["primary"]), 3) for v in views}
    out["group_gap_all3"] = {v: gap_ci(M[v], GLOB) for v in views}
    out["group_gap_flagship"] = {v: gap_ci(M[v], FLAG) for v in views}

    print("\n=== 판정자별 gen_mean (0-2) ===")
    print(f"{'judge':18s}" + "".join(f"{m[:12]:>14s}" for m in MODELS) + f"{'gap3':>9s}{'tau':>6s}")
    for v in views:
        mt = out["model_means"][v]
        print(f"{v:18s}" + "".join(f"{mt[m]['gen_mean']:14.3f}" for m in MODELS)
              + f"{out['group_gap_all3'][v][0]:9.3f}{out['tau_vs_primary'][v]:6.2f}")
    print("\n=== 집단 격차 (글로벌3 - 국산3), 문항 대응 부트스트랩 95% CI ===")
    for v in ["primary", "hcx-007", "k-exaone-2.0", "kr-both", "kr-self-excluded"]:
        g3, gf = out["group_gap_all3"][v], out["group_gap_flagship"][v]
        print(f"{v:18s} all3 {g3[0]:+.3f} [{g3[1]:+.3f},{g3[2]:+.3f}]   flagship {gf[0]:+.3f} [{gf[1]:+.3f},{gf[2]:+.3f}]")

    print("\n=== 집단 내 대비 (관용구 idm, 문항 대응) ===")
    out["within_group_idm"] = {}
    for v in ["primary", "hcx-007", "k-exaone-2.0", "kr-self-excluded"]:
        row = {"hcx-exa": contrast_ci(M[v], "hyperclova-x", "k-exaone", idx_i),
               "hcx-solar": contrast_ci(M[v], "hyperclova-x", "solar-pro-3", idx_i),
               "hcx-flashlite": contrast_ci(M[v], "hyperclova-x", "gemini-3.5-flash-lite", idx_i)}
        out["within_group_idm"][v] = row
        print(f"{v:18s} " + "  ".join(f"{k} {c[0]:+.2f} [{c[1]:+.2f},{c[2]:+.2f}]" for k, c in row.items()))

    print("\n=== 자기선호 지수 SPI (참조 = 글로벌 4종 / 다른 5종) ===")
    out["self_preference"] = {}
    for j, own in KR_J.items():
        a = spi(j, own, GLOBAL_J)
        b = spi(j, own, [x for x in ALL_J if x != j])
        out["self_preference"][j] = {"own_family_endpoint": own, "ref_global4": a, "ref_other5": b}
        print(f"{j:14s} own={own:14s} vs global4: d_self {a['d_self']:+.3f} d_other {a['d_other']:+.3f} "
              f"SPI {a['spi']:+.3f} [{a['ci95'][0]:+.3f},{a['ci95'][1]:+.3f}] | vs other5: SPI {b['spi']:+.3f} "
              f"[{b['ci95'][0]:+.3f},{b['ci95'][1]:+.3f}]")

    print("\n=== 전문가 합의(180문항, 3인 평균 반올림) vs 판정자 QWK ===")
    key, order, human = expert_consensus()
    out["expert_qwk"] = {}
    for j in ALL_J:
        js = [S[j][key[s]["model"]].get(key[s]["uid"]) for s in order]
        ok = [i for i, x in enumerate(js) if x is not None]
        r = qwk_ci([human[i] for i in ok], [js[i] for i in ok])
        out["expert_qwk"][j] = {"qwk": r, "n": len(ok)}
        print(f"{j:14s} QWK {r[0]:.3f} [{r[1]:.3f},{r[2]:.3f}] (n={len(ok)})")

    json.dump(out, open(ROOT / "analysis/kr_judge_sensitivity.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"\n비용: HCX-007 {out['cost']['hcx-007_krw']:,}원 (${out['cost']['hcx-007_usd']}), "
          f"K-EXAONE 2.0 토큰 in {TOK['k-exaone-2.0'][0]:,} / out {TOK['k-exaone-2.0'][1]:,}")
    print("저장: analysis/kr_judge_sensitivity.json")


if __name__ == "__main__":
    main()
