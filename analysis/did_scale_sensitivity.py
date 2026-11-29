"""축 간 대비(DiD)의 척도 민감도 (ETRI Major Revision R2-1 대응, 2026-09-06).

R2 지적: pp 척도의 DiD(+1.3)는 확률 척도에 의존하며 로그오즈로 바꾸면 부호가 바뀔 수 있다.
여기서는 revision_stats.py와 같은 데이터/클러스터(benchmark/category, 68개)/B=2000 부트스트랩으로
  - pp 척도:      gap_ax = mean_m∈G acc_m,ax − mean_m∈K acc_m,ax ;  DiD = gap_korea − gap_general
  - 로그오즈 척도: 모델별 logit(acc)의 집단 평균 차이 (model-level), 그리고 집단 합산 정확도의 logit 차이 (pooled)
를 글로벌 정의 2종(플래그십 2 / 전체 3) x 축 정의 4종(v1-v4)에 대해 계산한다.
산출: analysis/did_scale_sensitivity.json
"""
import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).parent.parent
MODELS = ["k-exaone", "solar-pro-3", "hyperclova-x", "kimi-k3",
          "gemini-3.6-flash", "gemini-3.5-flash-lite"]
SPEC = ["k-exaone", "solar-pro-3", "hyperclova-x"]
GLOBS = {"flagship": ["kimi-k3", "gemini-3.6-flash"],
         "all3": ["kimi-k3", "gemini-3.6-flash", "gemini-3.5-flash-lite"]}
KMMLU_KOREA = {"Korean-History", "Law", "Criminal-Law", "Taxation", "Patent", "Real-Estate"}
CLICK_LANG = {"CSAT", "Kedu", "TK"}
B = 2000
rng = random.Random(20260906)

meta = {}
for l in open(ROOT / "data/items_main.jsonl", encoding="utf-8"):
    it = json.loads(l)
    meta[it["uid"]] = (it["benchmark"], it["category"])


def axis_of(uid, variant):
    b, c = meta[uid]
    if b == "kmmlu":
        return "korea" if c in KMMLU_KOREA else "general"
    if b == "kobest":
        return "general"
    if b == "click":
        if variant == "v4" and c in CLICK_LANG:
            return "general"
        return "korea"
    if variant == "v1":
        return "korea"
    if variant == "v2":
        return "general" if c == "reading_comprehension" else "korea"
    return "general" if c in ("reading_comprehension", "date_understanding") else "korea"


valid = {}
for m in MODELS:
    d = {}
    for l in open(ROOT / f"results/main/{m}.jsonl", encoding="utf-8"):
        r = json.loads(l)
        if r["uid"] in meta and "error" not in r:
            d[r["uid"]] = bool(r["correct"])
    valid[m] = d
common = sorted(set.intersection(*[set(v) for v in valid.values()]))
clusters = {}
for u in common:
    clusters.setdefault("/".join(meta[u]), []).append(u)
ckeys = sorted(clusters)
logit = lambda p: math.log(p / (1 - p))


def gaps(uids, variant, glob):
    """축별 {pp, logit_model, logit_pooled} 격차. 부트스트랩 표본에서 축이 비면 None."""
    res = {}
    for ax in ("korea", "general"):
        us = [u for u in uids if axis_of(u, variant) == ax]
        if not us:
            return None
        acc = {m: sum(valid[m][u] for u in us) / len(us) for m in MODELS}
        if any(a in (0.0, 1.0) for a in acc.values()):
            return None
        pp = sum(acc[m] for m in glob) / len(glob) - sum(acc[m] for m in SPEC) / len(SPEC)
        lm = sum(logit(acc[m]) for m in glob) / len(glob) - sum(logit(acc[m]) for m in SPEC) / len(SPEC)
        pg = sum(acc[m] for m in glob) / len(glob)
        ps = sum(acc[m] for m in SPEC) / len(SPEC)
        res[ax] = {"pp": pp, "logit_model": lm, "logit_pooled": logit(pg) - logit(ps)}
    return res


def did(g):
    return {k: g["korea"][k] - g["general"][k] for k in ("pp", "logit_model", "logit_pooled")}


out = {"n_items": len(common), "n_clusters": len(ckeys), "B": B, "results": {}}
print(f"items {len(common)}, clusters {len(ckeys)}, B={B}")
for gname, glob in GLOBS.items():
    for variant in ("v1", "v2", "v3", "v4"):
        point = did(gaps(common, variant, glob))
        boots = {k: [] for k in point}
        for _ in range(B):
            su = []
            for ck in (ckeys[rng.randrange(len(ckeys))] for _ in range(len(ckeys))):
                su.extend(clusters[ck])
            g = gaps(su, variant, glob)
            if g is None:
                continue
            d = did(g)
            for k in boots:
                boots[k].append(d[k])
        row = {}
        for k in point:
            bs = sorted(boots[k])
            row[k] = {"point": round(point[k], 4),
                      "ci95": [round(bs[int(.025 * len(bs))], 4), round(bs[int(.975 * len(bs))], 4)],
                      "n_boot": len(bs)}
        gp = gaps(common, variant, glob)
        row["axis_gaps"] = {ax: {k: round(v, 4) for k, v in gp[ax].items()} for ax in gp}
        out["results"][f"{gname}/{variant}"] = row
        print(f"{gname:8s} {variant}  pp {row['pp']['point']:+.4f} {row['pp']['ci95']}   "
              f"logit(model) {row['logit_model']['point']:+.4f} {row['logit_model']['ci95']}   "
              f"logit(pooled) {row['logit_pooled']['point']:+.4f} {row['logit_pooled']['ci95']}")
json.dump(out, open(ROOT / "analysis/did_scale_sensitivity.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print("저장: analysis/did_scale_sensitivity.json")
