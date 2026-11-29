"""전문가-판정자 오프셋의 엔드포인트별 균일성 (ETRI Major Revision R1 2-2 대응, 2026-09-06).

R1 지적: "22개 큰 편차 문항 중 20개가 전문가가 더 관대"라는 서술은 근거가 아니다.
비교 추론에 중요한 것은 오프셋의 크기가 아니라 오프셋이 엔드포인트에 따라 다른가이다.
  offset_i = expert_mean_i − judge_i  (180문항, 전문가 3인 평균, 판정 = 주판정 2종 평균)
  - 엔드포인트별 평균 오프셋 + 문항 부트스트랩 95% CI
  - 균일성 순열검정: 엔드포인트 라벨을 문항 간 무작위 재배치(5,000회)해 집단 간 제곱합의 귀무분포
  - 오프셋과 판정 점수의 관계(척도 비선형성 점검): 판정 점수 0/1/2별 오프셋
  - 집단 격차(글로벌 − 국산)를 전문가 점수와 판정 점수로 각각 계산해 비교
산출: analysis/expert_eval/expert_judge_offset.json
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
MODELS = ["k-exaone", "solar-pro-3", "hyperclova-x", "kimi-k3", "gemini-3.6-flash", "gemini-3.5-flash-lite"]
KOR, GLOB = MODELS[:3], MODELS[3:]
JUDGES = ["gpt-5.6-sol", "opus-5", "gpt-5.2", "opus-4.8"]
PRIMARY = JUDGES[:2]
# 국산 판정자(judge_kr.py)는 6모델 전부 채점이 끝난 경우에만 포함
for _j in ("hcx-007", "k-exaone-2.0"):
    _ok = True
    for _m in MODELS:
        _f = ROOT / f"results/probe_judge/{_j}__{_m}.jsonl"
        _n = sum(1 for _l in open(_f, encoding="utf-8") if json.loads(_l).get("score") is not None) if _f.exists() else 0
        if _n < 190:
            _ok = False
    if _ok:
        JUDGES.append(_j)
B = 5000
rng = np.random.default_rng(8803)

key = {k["sample_id"]: k for k in json.load(open(HERE / "expert_eval_key.json", encoding="utf-8"))}
order = sorted(key)
raters = []
for r in "ABC":
    sc = {}
    for f in (f"rater_{r}_sheet.csv", f"rater_{r}_supplement.csv"):
        for row in csv.DictReader(open(HERE / "returned/clean" / f, encoding="utf-8-sig")):
            v = (row.get("score(0-2)") or "").strip()
            if v:
                sc[row["sample_id"]] = int(float(v))
    raters.append([sc[s] for s in order])
expert = np.mean(raters, axis=0)

judge = {}
for j in JUDGES:
    cache = {}
    for m in MODELS:
        cache[m] = {}
        for l in open(ROOT / f"results/probe_judge/{j}__{m}.jsonl", encoding="utf-8"):
            rr = json.loads(l)
            if rr.get("score") is not None:
                cache[m][rr["uid"]] = rr["score"]
    judge[j] = np.array([cache[key[s]["model"]][key[s]["uid"]] for s in order], float)
jp = (judge[PRIMARY[0]] + judge[PRIMARY[1]]) / 2
model_of = np.array([key[s]["model"] for s in order])
task_of = np.array([key[s]["uid"][:3] for s in order])


def ci(x):
    bs = [x[rng.choice(len(x), len(x))].mean() for _ in range(B)]
    return [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]


def between_ss(off, labels):
    g = off.mean()
    return sum(((off[labels == m].mean() - g) ** 2) * (labels == m).sum() for m in MODELS)


out = {"n": len(order)}
res = {}
for jname, jv in [("primary_mean", jp)] + [(j, judge[j]) for j in JUDGES]:
    off = expert - jv
    per = {m: {"n": int((model_of == m).sum()),
               "offset": round(float(off[model_of == m].mean()), 3),
               "ci95": ci(off[model_of == m])} for m in MODELS}
    obs = between_ss(off, model_of)
    perm = [between_ss(off, rng.permutation(model_of)) for _ in range(B)]
    p = float((np.sum(np.array(perm) >= obs) + 1) / (B + 1))
    spread = max(v["offset"] for v in per.values()) - min(v["offset"] for v in per.values())
    res[jname] = {"overall_offset": round(float(off.mean()), 3), "overall_ci95": ci(off),
                  "per_endpoint": per, "max_minus_min": round(spread, 3),
                  "heterogeneity_perm_p": round(p, 3),
                  "by_judge_score": {int(s): {"n": int((jv == s).sum()),
                                             "offset": round(float(off[jv == s].mean()), 3)}
                                     for s in sorted(set(jv.tolist())) if float(s).is_integer()},
                  "by_task": {t: round(float(off[task_of == t].mean()), 3) for t in ("hon", "idm")}}
out["offset"] = res

# 판정 점수 수준(0/0.5/1/1.5/2)을 통제한 층화 순열검정: 같은 판정 점수 층 안에서만 엔드포인트 라벨을 섞는다.
# 유의하면 척도 비선형성으로 설명되지 않는 엔드포인트 고유 오프셋이 남는다는 뜻.
off = expert - jp
strata = {v: np.where(jp == v)[0] for v in sorted(set(jp.tolist()))}
def strat_perm():
    lab = model_of.copy()
    for idx in strata.values():
        lab[idx] = rng.permutation(lab[idx])
    return lab
obs = between_ss(off, model_of)
perm = [between_ss(off, strat_perm()) for _ in range(B)]
p_strat = float((np.sum(np.array(perm) >= obs) + 1) / (B + 1))
# 판정 점수 수준을 뺀 잔차 오프셋의 엔드포인트별 평균 (가법 보정)
resid = off - np.array([off[jp == v].mean() for v in jp])
adj = {m: {"resid_offset": round(float(resid[model_of == m].mean()), 3),
           "ci95": ci(resid[model_of == m])} for m in MODELS}
out["stratified"] = {"perm_p_within_judge_score": round(p_strat, 3), "adjusted_offset": adj,
                     "judge_score_dist": {m: {str(v): int(((model_of == m) & (jp == v)).sum()) for v in strata}
                                          for m in MODELS}}

# 집단 격차: 전문가 vs 판정 (같은 180문항)
def gap(v):
    return float(np.mean([v[model_of == m].mean() for m in GLOB]) - np.mean([v[model_of == m].mean() for m in KOR]))
bs_e, bs_j = [], []
for _ in range(B):
    idx = np.concatenate([rng.choice(np.where(model_of == m)[0], (model_of == m).sum()) for m in MODELS])
    bs_e.append(gap(expert[idx]) if False else float(np.mean([expert[idx][model_of[idx] == m].mean() for m in GLOB]) - np.mean([expert[idx][model_of[idx] == m].mean() for m in KOR])))
    bs_j.append(float(np.mean([jp[idx][model_of[idx] == m].mean() for m in GLOB]) - np.mean([jp[idx][model_of[idx] == m].mean() for m in KOR])))
out["group_gap_180"] = {"expert": [round(gap(expert), 3), round(float(np.percentile(bs_e, 2.5)), 3), round(float(np.percentile(bs_e, 97.5)), 3)],
                        "judge_primary": [round(gap(jp), 3), round(float(np.percentile(bs_j, 2.5)), 3), round(float(np.percentile(bs_j, 97.5)), 3)]}

r = res["primary_mean"]
print(f"n={len(order)}  전체 오프셋(전문가−주판정) {r['overall_offset']:+.3f} {r['overall_ci95']}")
print("엔드포인트별 오프셋:")
for m in MODELS:
    v = r["per_endpoint"][m]
    print(f"  {m:22s} {v['offset']:+.3f} {v['ci95']}  (n={v['n']})")
print(f"최대−최소 {r['max_minus_min']:.3f}, 균일성 순열검정 p = {r['heterogeneity_perm_p']:.3f}")
print("판정 점수별 오프셋:", r["by_judge_score"])
print("과제별 오프셋:", r["by_task"])
print("판정자별 균일성 p:", {j: res[j]["heterogeneity_perm_p"] for j in JUDGES})
print("판정자별 HCX-007 오프셋 / 전체 오프셋:", {j: (res[j]["per_endpoint"]["hyperclova-x"]["offset"], res[j]["overall_offset"]) for j in JUDGES})
print(f"층화 순열검정(판정 점수 통제) p = {p_strat:.3f}")
print("판정 점수 보정 후 잔차 오프셋:")
for m in MODELS:
    print(f"  {m:22s} {adj[m]['resid_offset']:+.3f} {adj[m]['ci95']}  판정점수 분포 {out['stratified']['judge_score_dist'][m]}")
g = out["group_gap_180"]
print(f"집단 격차(글로벌−국산, 180문항): 전문가 {g['expert'][0]:+.3f} [{g['expert'][1]:+.3f},{g['expert'][2]:+.3f}] / "
      f"주판정 {g['judge_primary'][0]:+.3f} [{g['judge_primary'][1]:+.3f},{g['judge_primary'][2]:+.3f}]")
# ---- 민감도: 180문항은 고유 프롬프트 122개(50개는 여러 엔드포인트에서 반복). 반복 구조를 고려한 추론 (2026-09-07 추가) ----
uid_of = np.array([key[s]["uid"] for s in order])
uids_u = sorted(set(uid_of))
off = expert - jp
resid = off - np.array([off[jp == v].mean() for v in jp])
# (a) uid 클러스터 부트스트랩: HCX-007 잔차 오프셋과 엔드포인트별 잔차
def cluster_boot(stat):
    bs = []
    for _ in range(B):
        pick = rng.choice(len(uids_u), len(uids_u))
        idx = np.concatenate([np.where(uid_of == uids_u[i])[0] for i in pick])
        bs.append(stat(idx))
    return [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]
adj_cluster = {}
for m in MODELS:
    def stat(idx, m=m):
        sel = idx[model_of[idx] == m]
        return float(resid[sel].mean()) if len(sel) else np.nan
    bs_ci = cluster_boot(stat)
    adj_cluster[m] = {"resid_offset": round(float(resid[model_of == m].mean()), 3), "ci95_uid_cluster": bs_ci}
# (b) 반복 uid 50개(엔드포인트 2개 이상)만으로, uid 블록 안에서 엔드포인트 라벨을 섞는 순열검정
multi = [u for u in uids_u if (uid_of == u).sum() > 1]
sel = np.where(np.isin(uid_of, multi))[0]
def between_ss_sub(o, lab, idx):
    g = o[idx].mean()
    return sum(((o[idx][lab[idx] == m].mean() - g) ** 2) * (lab[idx] == m).sum() for m in MODELS if (lab[idx] == m).any())
obs_b = between_ss_sub(resid, model_of, sel)
perm_b = []
for _ in range(B):
    lab = model_of.copy()
    for u in multi:
        ii = np.where(uid_of == u)[0]
        lab[ii] = rng.permutation(lab[ii])
    perm_b.append(between_ss_sub(resid, lab, sel))
p_block = float((np.sum(np.array(perm_b) >= obs_b) + 1) / (B + 1))
out["repeated_prompt_sensitivity"] = {
    "n_unique_uids": len(uids_u), "n_uids_multi_endpoint": len(multi), "n_responses_in_multi": int(len(sel)),
    "resid_offset_uid_cluster_ci": adj_cluster,
    "within_uid_block_permutation_p_on_multi_uids": round(p_block, 3),
    "hcx_resid_on_multi_uids": round(float(resid[sel][model_of[sel] == "hyperclova-x"].mean()), 3)}
print(f"[반복 프롬프트 민감도] 고유 uid {len(uids_u)}, 다중 엔드포인트 uid {len(multi)} (응답 {len(sel)}); "
      f"HCX 잔차 uid-클러스터 CI {adj_cluster['hyperclova-x']['ci95_uid_cluster']}; "
      f"uid 블록 내 순열 p = {p_block:.3f}; 다중 uid 부분집합의 HCX 잔차 {out['repeated_prompt_sensitivity']['hcx_resid_on_multi_uids']:+.3f}")
json.dump(out, open(HERE / "expert_judge_offset.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("저장: analysis/expert_eval/expert_judge_offset.json")
