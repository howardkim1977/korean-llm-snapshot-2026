"""독립 전문가 평가 분석 (사전 고정 계획 구현).

사용: python expert_agreement.py A:main.csv,supp.csv B:main.csv,supp.csv [C:...]
  - 평가자별로 본시트+보충시트를 콤마로 묶어 전달 (순서 무관, sample_id 병합)
  - 구버전 호환: 콜론 없이 파일만 주면 파일명이 평가자 이름이 됨

출력: 평가자 간 QWK/alpha + CI, 사람(평균) vs 심판 QWK + CI, 태스크별 분해,
     모델 순위 Kendall tau, 심각 불일치 목록. 결과 JSON 저장.
"""
import csv
import json
import random
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
ROOT = HERE.parent.parent
# 앞 2개 = 주심판(judge_mean에 사용), 나머지 = 보조 심판(개별 일치도만)
JUDGES = ["gpt-5.6-sol", "opus-5", "gpt-5.2", "opus-4.8"]
B = 5000
rng = random.Random(2027)


def qwk(a, b, k=3):
    a, b = np.asarray(a, int), np.asarray(b, int)
    O = np.zeros((k, k))
    for x, y in zip(a, b):
        O[x, y] += 1
    W = np.array([[(i - j) ** 2 / (k - 1) ** 2 for j in range(k)]
                  for i in range(k)])
    E = np.outer(np.bincount(a, minlength=k),
                 np.bincount(b, minlength=k)) / len(a)
    denom = (W * E).sum()
    return 1 - (W * O).sum() / denom if denom else float("nan")


def kripp_alpha_ordinal(mat, k=3):
    """ordinal metric: delta(c,d) = (sum_{g=c}^{d} n_g - (n_c+n_d)/2)^2 (사전 계획 지표)."""
    m, n = mat.shape
    vals = mat.flatten().astype(int)
    marg = np.bincount(vals, minlength=k).astype(float)

    def delta(c, d):
        if c > d:
            c, d = d, c
        return (marg[c:d+1].sum() - (marg[c] + marg[d]) / 2) ** 2

    do_sum = 0.0
    for j in range(n):
        col = mat[:, j].astype(int)
        do_sum += sum(delta(x, y) for x, y in combinations(col, 2)) * 2 / (m * (m - 1))
    Do = do_sum / n
    De = np.mean([delta(x, y) for x, y in combinations(vals, 2)])
    return 1 - Do / De if De else float("nan")


def kripp_alpha_interval(mat):
    """mat: raters(m) x items(n), 결측 없음. interval metric (0-2 등간).

    Do = 문항 내 순서쌍 제곱차의 평균, De = 전체 값 풀에서의 순서쌍 제곱차 평균.
    """
    m, n = mat.shape
    do_sum = 0.0
    for j in range(n):
        col = mat[:, j]
        do_sum += sum((x - y) ** 2 for x, y in combinations(col, 2)) * 2 / (m * (m - 1))
    Do = do_sum / n
    vals = mat.flatten()
    De = (np.mean([(x - y) ** 2 for x, y in combinations(vals, 2)]) * 2
          / 2) if len(vals) > 1 else 0.0
    De = np.mean([(x - y) ** 2 for x, y in combinations(vals, 2)])
    return 1 - Do / De if De else float("nan")


def boot_ci(fn, *arg_lists):
    n = len(arg_lists[0])
    stats = []
    for _ in range(B):
        idx = [rng.randrange(n) for _ in range(n)]
        stats.append(fn(*[[a[i] for i in idx] for a in arg_lists]))
    stats = sorted(s for s in stats if not np.isnan(s))
    return stats[int(.025 * len(stats))], stats[int(.975 * len(stats))]


def main():
    sheet_files = sys.argv[1:]
    assert len(sheet_files) >= 2, "평가자 CSV 2개 이상 필요"

    key = {k["sample_id"]: k for k in
           json.load(open(HERE / "expert_eval_key.json", encoding="utf-8"))}
    order = sorted(key)

    raters = {}
    for spec in sheet_files:
        if ":" in spec:
            name, files = spec.split(":", 1)
            files = files.split(",")
        else:
            name, files = Path(spec).stem, [spec]
        scores = {}
        for f in files:
            for row in csv.DictReader(open(f, encoding="utf-8-sig")):
                v = row.get("score(0-2)", "").strip()
                if v:
                    scores[row["sample_id"]] = int(float(v))
        missing = [s for s in order if s not in scores]
        assert not missing, f"{name}: 미채점 {len(missing)}건 (예: {missing[:5]})"
        raters[name] = [scores[s] for s in order]

    judge = {j: {} for j in JUDGES}
    for j in JUDGES:
        for s, k in key.items():
            for l in open(ROOT / f"results/probe_judge/{j}__{k['model']}.jsonl",
                          encoding="utf-8"):
                r = json.loads(l)
                if r["uid"] == k["uid"]:
                    judge[j][s] = r["score"]
                    break
    judge_mean = [(judge[JUDGES[0]][s] + judge[JUDGES[1]][s]) / 2 for s in order]

    out = {"n_items": len(order), "raters": list(raters)}
    print(f"문항 {len(order)}, 평가자 {list(raters)}")

    print("\n=== 평가자 간 일치도 ===")
    out["inter_rater"] = {}
    for a, b in combinations(raters, 2):
        k_ = qwk(raters[a], raters[b])
        lo, hi = boot_ci(qwk, raters[a], raters[b])
        out["inter_rater"][f"{a}|{b}"] = [k_, lo, hi]
        print(f"{a} vs {b}: QWK {k_:.3f} [{lo:.3f},{hi:.3f}]")
    mat = np.array([raters[r] for r in raters])
    alpha = kripp_alpha_interval(mat)
    out["krippendorff_alpha_interval"] = alpha
    alpha_o = kripp_alpha_ordinal(mat)
    out["krippendorff_alpha_ordinal"] = alpha_o
    print(f"Krippendorff alpha: ordinal {alpha_o:.3f} (사전 계획) / interval {alpha:.3f}")

    human_mean = list(np.mean(mat, axis=0))
    human_round = [int(round(x)) for x in human_mean]

    print("\n=== 사람(평균, 반올림) vs 심판 ===")
    out["human_vs_judge"] = {}
    for j in JUDGES:
        js = [judge[j][s] for s in order]
        k_ = qwk(human_round, js)
        lo, hi = boot_ci(qwk, human_round, js)
        out["human_vs_judge"][j] = [k_, lo, hi]
        print(f"human vs {j}: QWK {k_:.3f} [{lo:.3f},{hi:.3f}]")

    print("\n=== 태스크별 (사람 vs 주심판 평균, Pearson r) ===")
    for pre, lab in [("hon", "경어법"), ("idm", "관용구")]:
        idx = [i for i, s in enumerate(order) if key[s]["uid"].startswith(pre)]
        r_ = np.corrcoef([human_mean[i] for i in idx],
                         [judge_mean[i] for i in idx])[0, 1]
        print(f"{lab}: r = {r_:.3f} (n={len(idx)})")

    print("\n=== 모델 순위 (전문가 평균 vs 심판 평균) ===")
    models = sorted({k["model"] for k in key.values()})
    hm, jm = {}, {}
    for m in models:
        idx = [i for i, s in enumerate(order) if key[s]["model"] == m]
        hm[m] = np.mean([human_mean[i] for i in idx])
        jm[m] = np.mean([judge_mean[i] for i in idx])
    per_model = {}
    for m in models:
        idx = [i for i, s in enumerate(order) if key[s]["model"] == m]
        hv = [human_mean[i] for i in idx]
        lo, hi = boot_ci(lambda xs: float(np.mean(xs)), hv)
        per_model[m] = {"n": len(idx), "expert_mean": float(np.mean(hv)),
                        "ci": [lo, hi], "judge_mean": float(jm[m])}
        print(f"  {m:24s} 전문가 {np.mean(hv):.2f} [{lo:.2f},{hi:.2f}] 심판 {jm[m]:.2f}")
    out["per_model"] = per_model
    hrank = sorted(models, key=lambda m: -hm[m])
    jrank = sorted(models, key=lambda m: -jm[m])
    conc = sum(1 for a, b in combinations(models, 2)
               if (hm[a] - hm[b]) * (jm[a] - jm[b]) > 0)
    tau = (2 * conc - len(list(combinations(models, 2)))) / len(list(combinations(models, 2)))
    out["rank_human"] = hrank
    out["rank_judge"] = jrank
    out["kendall_tau"] = tau
    print("전문가:", " > ".join(hrank))
    print("심판  :", " > ".join(jrank))
    print(f"Kendall tau = {tau:.2f}")

    print("\n=== 심각 불일치 (|사람평균-심판평균| >= 1.0) ===")
    out["large_disagreements"] = []
    for i, s in enumerate(order):
        d = human_mean[i] - judge_mean[i]
        if abs(d) >= 1.0:
            out["large_disagreements"].append(
                {"sample_id": s, "uid": key[s]["uid"], "model": key[s]["model"],
                 "human": human_mean[i], "judge": judge_mean[i]})
            print(f"{s} {key[s]['uid']} ({key[s]['model']}): "
                  f"사람 {human_mean[i]:.1f} vs 심판 {judge_mean[i]:.1f}")

    json.dump(out, open(HERE / "expert_agreement_results.json", "w"), indent=1)
    print("\n저장: expert_agreement_results.json")


if __name__ == "__main__":
    main()
