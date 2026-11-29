"""리비전용 종합 통계. 산출물: analysis/revision_stats.json + 콘솔 요약.

포함:
 1. 표본 흐름 (items -> 제외 -> 공통)
 2. 메인 정확도 + Wilson CI (전체/축별, 축 정의 3종 민감도)
 3. 특화-글로벌 격차: 플래그십쌍 평균 vs 글로벌3 평균, 두 방식 모두
 4. DiD (Korea격차 - General격차) 카테고리 클러스터 부트스트랩 CI
 5. McNemar 핵심 쌍 (korea축/전체)
 6. 프로브 생성형: 심판별 개별 점수/순위 (judge-robustness)
 7. 템플릿 민감도/thinking 축별 (재계산)
"""
import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).parent.parent
MODELS = ["k-exaone", "solar-pro-3", "hyperclova-x", "kimi-k3",
          "gemini-3.6-flash", "gemini-3.5-flash-lite"]
SPEC = ["k-exaone", "solar-pro-3", "hyperclova-x"]
GLOB_FLAG = ["kimi-k3", "gemini-3.6-flash"]
GLOB_ALL = ["kimi-k3", "gemini-3.6-flash", "gemini-3.5-flash-lite"]
KMMLU_KOREA = {"Korean-History", "Law", "Criminal-Law", "Taxation", "Patent",
               "Real-Estate"}

meta = {}
for l in open(ROOT / "data/items_main.jsonl", encoding="utf-8"):
    it = json.loads(l)
    meta[it["uid"]] = (it["benchmark"], it["category"])


CLICK_LANG = {"CSAT", "Kedu", "TK"}  # v4: 언어 능력 시험 소스


def axis_of(uid, variant="v1"):
    b, c = meta[uid]
    if b == "kmmlu":
        return "korea" if c in KMMLU_KOREA else "general"
    if b == "kobest":
        return "general"
    if b == "click":
        if variant == "v4" and c in CLICK_LANG:
            return "general"
        return "korea"
    # haerae
    if variant == "v1":
        return "korea"
    if variant == "v2":  # 독해는 일반 능력으로 재분류
        return "general" if c == "reading_comprehension" else "korea"
    # v3, v4: 독해 + 날짜 이해 재분류
    return "general" if c in ("reading_comprehension", "date_understanding") else "korea"


def load_run(run, m):
    d = {}
    for l in open(ROOT / f"results/{run}/{m}.jsonl", encoding="utf-8"):
        r = json.loads(l)
        if r["uid"] in meta:
            d[r["uid"]] = r
    return d


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


main = {m: load_run("main", m) for m in MODELS}
errors = {m: [u for u, r in main[m].items() if "error" in r] for m in MODELS}
valid = {m: {u: bool(r["correct"]) for u, r in main[m].items()
             if "error" not in r} for m in MODELS}
common = sorted(set.intersection(*[set(v) for v in valid.values()]))

out = {"flow": {
    "unique_items": len(meta),
    "kimi_filter_refusals": len(errors["kimi-k3"]),
    "refused_uids": errors["kimi-k3"],
    "common_items": len(common),
}}

# 2-3. 정확도/CI/격차 (축 정의 민감도 포함)
acc_tbl = {}
for m in MODELS:
    row = {}
    for scope in ["all", "korea", "general"]:
        us = [u for u in common if scope == "all" or axis_of(u) == scope]
        k = sum(valid[m][u] for u in us)
        lo, hi = wilson(k, len(us))
        row[scope] = {"n": len(us), "acc": k / len(us), "ci": [lo, hi]}
    acc_tbl[m] = row
out["main_accuracy"] = acc_tbl

gaps = {}
for variant in ["v1", "v2", "v3", "v4"]:
    g = {}
    for ax in ["korea", "general"]:
        us = [u for u in common if axis_of(u, variant) == ax]
        spec = sum(sum(valid[m][u] for u in us) for m in SPEC) / (len(SPEC) * len(us))
        gf = sum(sum(valid[m][u] for u in us) for m in GLOB_FLAG) / (2 * len(us))
        ga = sum(sum(valid[m][u] for u in us) for m in GLOB_ALL) / (3 * len(us))
        g[ax] = {"n": len(us), "spec": spec, "glob_flagship": gf,
                 "glob_all3": ga, "gap_flagship": gf - spec,
                 "gap_all3": ga - spec}
    g["did_flagship"] = g["korea"]["gap_flagship"] - g["general"]["gap_flagship"]
    gaps[variant] = g
out["axis_gaps"] = gaps

# 4. DiD 클러스터 부트스트랩 (클러스터 = benchmark/category)
rng = random.Random(2026)
clusters = {}
for u in common:
    b, c = meta[u]
    clusters.setdefault(f"{b}/{c}", []).append(u)
ckeys = sorted(clusters)


def did_of(uids, variant="v1"):
    res = {}
    for ax in ["korea", "general"]:
        us = [u for u in uids if axis_of(u, variant) == ax]
        if not us:
            return None
        spec = sum(sum(valid[m][u] for u in us) for m in SPEC) / (len(SPEC) * len(us))
        gf = sum(sum(valid[m][u] for u in us) for m in GLOB_FLAG) / (2 * len(us))
        res[ax] = gf - spec
    return res["korea"] - res["general"]


def gaps_of(uids, variant="v1"):
    res = {}
    for ax in ["korea", "general"]:
        us = [u for u in uids if axis_of(u, variant) == ax]
        if not us:
            return None
        spec = sum(sum(valid[m][u] for u in us) for m in SPEC) / (len(SPEC) * len(us))
        gf = sum(sum(valid[m][u] for u in us) for m in GLOB_FLAG) / (2 * len(us))
        res[ax] = gf - spec
    return res


B = 2000
boots, boots_k, boots_g = [], [], []
for _ in range(B):
    sample_uids = []
    for ck in [ckeys[rng.randrange(len(ckeys))] for _ in range(len(ckeys))]:
        sample_uids.extend(clusters[ck])
    g = gaps_of(sample_uids)
    if g is not None:
        boots.append(g["korea"] - g["general"])
        boots_k.append(g["korea"])
        boots_g.append(g["general"])
boots.sort(); boots_k.sort(); boots_g.sort()
def _ci(bs):
    return [bs[int(0.025 * len(bs))], bs[int(0.975 * len(bs))]]
out["did_bootstrap"] = {
    "point": did_of(common),
    "ci95": _ci(boots),
    "korea_gap_ci95": _ci(boots_k),
    "general_gap_ci95": _ci(boots_g),
    "n_boot": len(boots),
    "cluster_unit": "benchmark/category", "n_clusters": len(ckeys),
}

# 5. McNemar
def mcnemar(a, b, uids):
    b01 = sum(1 for u in uids if not valid[a][u] and valid[b][u])
    b10 = sum(1 for u in uids if valid[a][u] and not valid[b][u])
    chi = (abs(b01 - b10) - 1) ** 2 / (b01 + b10) if (b01 + b10) else 0
    p = 1 - math.erf(math.sqrt(chi / 2))
    return {"a_only": b10, "b_only": b01, "chi2": chi,
            "p": p, "n": len(uids)}


kor_uids = [u for u in common if axis_of(u) == "korea"]
out["mcnemar"] = {}
from itertools import combinations as _comb
for a, b in _comb(MODELS, 2):
    out["mcnemar"][f"{a}|{b}"] = {
        "korea": mcnemar(a, b, kor_uids),
        "all": mcnemar(a, b, common),
    }

# 매크로 평균 (benchmark 4개 / category 클러스터)
out["macro"] = {}
for m in MODELS:
    bench_acc = {}
    for u in common:
        bench_acc.setdefault(meta[u][0], []).append(valid[m][u])
    cat_acc = {}
    for u in common:
        cat_acc.setdefault(f"{meta[u][0]}/{meta[u][1]}", []).append(valid[m][u])
    out["macro"][m] = {
        "micro": sum(valid[m][u] for u in common) / len(common),
        "benchmark_macro": sum(sum(v)/len(v) for v in bench_acc.values()) / len(bench_acc),
        "category_macro": sum(sum(v)/len(v) for v in cat_acc.values()) / len(cat_acc),
    }

# 그룹 격차 leave-one-out / 계열 균형 (v1, 글로벌3 기준)
def group_gap(uids, spec, glob):
    res = {}
    for ax in ["korea", "general"]:
        us = [u for u in uids if axis_of(u) == ax]
        s = sum(sum(valid[m][u] for u in us) for m in spec) / (len(spec) * len(us))
        g = sum(sum(valid[m][u] for u in us) for m in glob) / (len(glob) * len(us))
        res[ax] = g - s
    return res

out["loo_gaps"] = {}
for drop in MODELS:
    spec = [m for m in SPEC if m != drop]
    glob = [m for m in GLOB_ALL if m != drop]
    out["loo_gaps"][drop] = group_gap(common, spec, glob)
# 계열 균형: 두 Gemini를 평균해 하나의 계열로
gem = ["gemini-3.6-flash", "gemini-3.5-flash-lite"]
fb = {}
for ax in ["korea", "general"]:
    us = [u for u in common if axis_of(u) == ax]
    s = sum(sum(valid[m][u] for u in us) for m in SPEC) / (3 * len(us))
    gk = sum(valid["kimi-k3"][u] for u in us) / len(us)
    gg = sum(sum(valid[m][u] for u in us) for m in gem) / (2 * len(us))
    fb[ax] = (gk + gg) / 2 - s
out["family_balanced_gap"] = fb

# 6. 프로브 생성형: 심판별 개별 (judge robustness)
judge_scores = {}
for j in ["gpt-5.6-sol", "opus-5", "gpt-5.2", "opus-4.8"]:
    js = {}
    for m in MODELS:
        recs = [json.loads(l) for l in
                open(ROOT / f"results/probe_judge/{j}__{m}.jsonl",
                     encoding="utf-8")]
        by_task = {"hon": [], "idm": []}
        for r in recs:
            if r["score"] is not None:
                by_task[r["uid"][:3]].append(r["score"])
        js[m] = {t: sum(v) / len(v) for t, v in by_task.items()}
        js[m]["gen_mean"] = (js[m]["hon"] + js[m]["idm"]) / 2
    judge_scores[j] = js
out["probe_by_judge"] = judge_scores
for j, js in judge_scores.items():
    rank = sorted(MODELS, key=lambda m: -js[m]["gen_mean"])
    out.setdefault("probe_rank_by_judge", {})[j] = rank

# 7. 템플릿/thinking 재계산
sens = {}
for m in MODELS:
    t1 = load_run("sens-t1", m)
    t2 = load_run("sens-t2", m)
    uids = [u for u in t1 if u in t2 and u in valid[m]
            and "error" not in t1[u] and "error" not in t2[u]]
    a0 = sum(valid[m][u] for u in uids) / len(uids)
    a1 = sum(t1[u]["correct"] for u in uids) / len(uids)
    a2 = sum(t2[u]["correct"] for u in uids) / len(uids)
    sens[m] = {"n": len(uids), "t0": a0, "t1": a1, "t2": a2,
               "range_pp": (max(a0, a1, a2) - min(a0, a1, a2)) * 100}
out["template_sensitivity"] = sens

think = {}
for m in ["gemini-3.6-flash", "kimi-k3", "k-exaone", "hyperclova-x"]:
    th = load_run("thinking", m)
    uids = [u for u in th if u in valid[m] and "error" not in th[u]]
    row = {}
    for ax in ["korea", "general", "all"]:
        us = [u for u in uids if ax == "all" or axis_of(u) == ax]
        off = sum(valid[m][u] for u in us) / len(us)
        on = sum(th[u]["correct"] for u in us) / len(us)
        row[ax] = {"n": len(us), "off": off, "on": on,
                   "delta_pp": (on - off) * 100}
    ko = [u for u in uids if axis_of(u) == "korea"]
    b01 = sum(1 for u in ko if not valid[m][u] and th[u]["correct"])
    b10 = sum(1 for u in ko if valid[m][u] and not th[u]["correct"])
    chi = (abs(b01 - b10) - 1) ** 2 / (b01 + b10) if (b01 + b10) else 0
    row["korea_mcnemar"] = {"off_only": b10, "on_only": b01,
                            "p": 1 - math.erf(math.sqrt(chi / 2))}
    row["out_tok_mean"] = sum(th[u].get("out_tok") or 0 for u in uids) / len(uids)
    think[m] = row
out["thinking"] = think

# 템플릿 3종 평균과 템플릿별 순위
tmpl_rank = {}
for t in ["t0", "t1", "t2"]:
    accs = {m: out["template_sensitivity"][m][t] for m in MODELS}
    tmpl_rank[t] = sorted(MODELS, key=lambda m: -accs[m])
out["template_rank_by_template"] = tmpl_rank
for m in MODELS:
    s = out["template_sensitivity"][m]
    s["mean3"] = (s["t0"] + s["t1"] + s["t2"]) / 3

# 문화 MCQ 정확도 + Wilson CI
cult = {}
for m in MODELS:
    p = ROOT / f"results/probe-culture/{m}.jsonl"
    if not p.exists():
        continue
    rs_ = [json.loads(l) for l in open(p, encoding="utf-8")]
    ok = [r for r in rs_ if "error" not in r]
    k = sum(bool(r["correct"]) for r in ok)
    lo, hi = wilson(k, len(ok))
    cult[m] = {"n": len(ok), "acc": k / len(ok), "ci": [lo, hi]}
out["culture_mcq"] = cult

json.dump(out, open(ROOT / "analysis/revision_stats.json", "w"), indent=1)

print(f"공통 {out['flow']['common_items']} (고유 {out['flow']['unique_items']}"
      f" - 거부 {out['flow']['kimi_filter_refusals']})")
for m in MODELS:
    r = acc_tbl[m]
    print(f"{m:22s} all {r['all']['acc']:.3f} "
          f"korea {r['korea']['acc']:.3f} general {r['general']['acc']:.3f}")
for v in ["v1", "v2", "v3"]:
    g = gaps[v]
    print(f"축정의 {v}: korea격차(플래그십) {g['korea']['gap_flagship']*100:+.1f}pp "
          f"general {g['general']['gap_flagship']*100:+.1f}pp "
          f"DiD {g['did_flagship']*100:+.1f}pp | 글로벌3 기준 "
          f"{g['korea']['gap_all3']*100:+.1f}/{g['general']['gap_all3']*100:+.1f}pp")
d = out["did_bootstrap"]
print(f"DiD 부트스트랩(v1): {d['point']*100:+.2f}pp "
      f"CI[{d['ci95'][0]*100:+.2f}, {d['ci95'][1]*100:+.2f}]pp")
print("심판별 생성형 순위:")
for j, r in out["probe_rank_by_judge"].items():
    print(f"  {j}: {' > '.join(r)}")
for m, s in sens.items():
    print(f"템플릿 {m:22s} n={s['n']} range {s['range_pp']:.1f}pp")
for m, t in think.items():
    print(f"thinking {m:20s} korea {t['korea']['delta_pp']:+.1f}pp "
          f"(p={t['korea_mcnemar']['p']:.4f}) general {t['general']['delta_pp']:+.1f}pp")
