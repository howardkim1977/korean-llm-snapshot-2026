"""2차 전문가 검증 분석 (PROTOCOL_v2.md 분석 계획 1-8 구현, 회수 전 고정 2026-09-06).

사용:
  python3 analysis/expert_eval_r2/analyze.py --kit2 D=path/rater_D.xlsx E=path/rater_E.xlsx \
                                             --kit1 F=path/reviewer_F.xlsx G=path/reviewer_G.xlsx
  (csv도 허용. 생략한 키트는 건너뜀.)
산출: analysis/expert_eval_r2/results.json + 콘솔 요약
"""
import argparse
import csv
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "analysis/expert_eval"))
from expert_agreement import kripp_alpha_ordinal, qwk  # noqa: E402

MODELS = ["k-exaone", "solar-pro-3", "hyperclova-x", "kimi-k3", "gemini-3.6-flash", "gemini-3.5-flash-lite"]
KOR, GLOB = MODELS[:3], MODELS[3:]
PRIMARY = ["gpt-5.6-sol", "opus-5"]
FAIL = ["N", "F", "C", "M", "O", "U"]   # U: 실재 여부 불확실 (2026-09-07 추가, 발송 전)
FAIL_TYPED = ["N", "F", "C", "M", "O"]    # 유형 일치도는 U를 제외한 확정 코드끼리
EQUIV_BOUND = 0.20                        # HCX-007 vs Flash-Lite 동등성 판단 구간 (사전 지정)
N_CONFIRMATORY = 4                        # 확인적 가족: HCX-EXA, HCX-Solar, HCX-FlashLite, 집단 격차 (Bonferroni)
ALPHA_ADJ = 0.05 / N_CONFIRMATORY
KW2CODE = {"no_idiom": "N", "fabricated": "F", "corrupted": "C", "misused": "M", "other": "O"}
B = 5000
rng = np.random.default_rng(8804)


def read_sheet(path):
    path = Path(path)
    if path.suffix.lower() == ".xlsx":
        from openpyxl import load_workbook
        ws = load_workbook(path, read_only=True).active
        rows = list(ws.iter_rows(values_only=True))
        header = [str(h) for h in rows[0]]
        return [dict(zip(header, [("" if v is None else str(v)) for v in r])) for r in rows[1:] if any(r)]
    return list(csv.DictReader(open(path, encoding="utf-8-sig")))


def col(row, prefix):
    for k, v in row.items():
        if k.startswith(prefix):
            return v.strip()
    raise KeyError(prefix)


def ci(x, fn=np.mean):
    x = np.asarray(x, float)
    bs = [fn(x[rng.choice(len(x), len(x))]) for _ in range(B)]
    return [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]


def classify_kw(t):  # analysis/idiom_failure_types.py와 동일 규칙
    if any(k in t for k in ["사용하지 않", "미사용", "그대로 반복", "일반적인 진술", "풀어 말해"]):
        return "no_idiom"
    if any(k in t for k in ["통용되", "임의로", "실제로 쓰이", "존재하지 않", "굳어진", "속담이나 관용구가 아니"]):
        return "fabricated"
    if any(k in t for k in ["빠져", "잘못된 표현", "바꾸어", "변형", "'의 잘못", "정형"]) or ("부자연스럽" in t and "속담" in t):
        return "corrupted"
    if any(k in t for k in ["오용", "적절하지 않", "맞지 않", "어울리지 않"]):
        return "misused"
    return "other"


def alpha_ordinal_fast(mat, k=3):
    """Krippendorff ordinal alpha, 결측 없는 raters x items 행렬, 범주 0..k-1. 주변 빈도 기반으로 De를 O(k^2)에 계산
    (expert_agreement.kripp_alpha_ordinal과 동일 정의; 부트스트랩용)."""
    mat = np.asarray(mat, int); m, n = mat.shape
    marg = np.bincount(mat.ravel(), minlength=k).astype(float)
    cum = np.concatenate([[0.0], np.cumsum(marg)])
    D = np.zeros((k, k))
    for c in range(k):
        for d in range(c + 1, k):
            D[c, d] = D[d, c] = (cum[d + 1] - cum[c] - (marg[c] + marg[d]) / 2) ** 2
    pairs_per_item = m * (m - 1) / 2
    do = 0.0
    for i in range(m):
        for j in range(i + 1, m):
            do += D[mat[i], mat[j]].sum()
    Do = do / (n * pairs_per_item)
    N = marg.sum()
    de = sum(marg[c] * marg[d] * D[c, d] for c in range(k) for d in range(c + 1, k))
    De = de / (N * (N - 1) / 2)
    return 1 - Do / De if De else float("nan")


def cohen_kappa(a, b, cats):
    a, b = list(a), list(b)
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


# ================= 키트 2 =================
def analyze_kit2(files, flagged_uids=()):
    key = json.load(open(HERE / "keys/kit2_key.json", encoding="utf-8"))
    raters = {}
    for name, path in files.items():
        sc, ft, unsure, dchk = {}, {}, {}, {}
        for row in read_sheet(path):
            sid = row["sample_id"].strip()
            s = col(row, "score(")
            if s:
                sc[sid] = int(float(s))
            f = col(row, "failure_type").upper()
            if f:
                ft[sid] = f
            try:
                unsure[sid] = col(row, "score_unsure").upper() == "Y"
            except KeyError:
                unsure[sid] = False
            try:
                dchk[sid] = col(row, "dict_check")
            except KeyError:
                dchk[sid] = ""
        missing = [s for s in key[name] if s not in sc]
        bad = [s for s, v in sc.items() if v not in (0, 1, 2)] + [s for s, v in ft.items() if v not in FAIL]
        assert not missing and not bad, f"{name}: 미채점 {len(missing)}건 / 허용값 위반 {bad[:5]}"
        raters[name] = {"score": sc, "ftype": ft, "unsure": unsure, "dict": dchk, "key": key[name]}
    names = list(raters)
    # (uid, model) 단위 정렬
    pairs = sorted({(k["uid"], k["model"]) for r in raters.values() for k in r["key"].values()})
    uids = sorted({p[0] for p in pairs})
    S = {}  # rater -> (uid, model) -> score
    F, UNS, DCH = {}, {}, {}
    for name, r in raters.items():
        inv = {(k["uid"], k["model"]): sid for sid, k in r["key"].items()}
        S[name] = {p: r["score"][inv[p]] for p in pairs}
        F[name] = {p: r["ftype"].get(inv[p]) for p in pairs}
        UNS[name] = {p: r["unsure"].get(inv[p], False) for p in pairs}
        DCH[name] = {p: r["dict"].get(inv[p], "") for p in pairs}
    out = {"n_responses": len(pairs), "raters": names,
           "score_unsure_counts": {n: sum(UNS[n].values()) for n in names},
           "dict_check_counts": {n: {v: sum(1 for p in pairs if DCH[n][p] == v) for v in ("있음", "없음", "미확인")} for n in names}}

    # 1. 평가자 간 일치도: 한 문항의 6응답이 한 블록으로 제시되므로 uid 블록 단위로 재표집
    A = np.array([[S[n][p] for p in pairs] for n in names])
    uid_of = np.array([p[0] for p in pairs])
    def block_idx():
        pick = rng.choice(len(uids), len(uids))
        return np.concatenate([np.where(uid_of == uids[i])[0] for i in pick])
    out["inter_rater"] = {}
    for i, j in combinations(range(len(names)), 2):
        a, b = A[i], A[j]
        k = qwk(a, b)
        bs = [qwk(a[idx], b[idx]) for idx in (block_idx() for _ in range(B))]
        out["inter_rater"][f"{names[i]}|{names[j]}"] = [round(float(k), 3), round(float(np.percentile(bs, 2.5)), 3),
                                                        round(float(np.percentile(bs, 97.5)), 3)]
    al = kripp_alpha_ordinal(A)
    assert abs(al - alpha_ordinal_fast(A)) < 1e-9, "fast alpha mismatch"
    bs = [alpha_ordinal_fast(A[:, idx]) for idx in (block_idx() for _ in range(B))]
    out["kripp_alpha_ordinal"] = [round(float(al), 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]
    out["bootstrap_unit"] = "uid block (all six responses of an item resampled together)"
    # 평가자별 분포와 불일치 패턴
    out["per_rater_score_dist"] = {n: {str(v): int((A[i] == v).sum()) for v in (0, 1, 2)} for i, n in enumerate(names)}
    if len(names) >= 2:
        cm = [[int(((A[0] == a) & (A[1] == b)).sum()) for b in (0, 1, 2)] for a in (0, 1, 2)]
        out["score_confusion_rows_rater0_cols_rater1"] = cm
        out["exact_agreement"] = round(float((A[0] == A[1]).mean()), 3)

    # 2-3. 인간 평균, 엔드포인트별 평균, 대응 대비, 집단 격차 (문항 대응 부트스트랩)
    H = np.array([[np.mean([S[n][(u, m)] for n in names]) for u in uids] for m in MODELS])  # models x uids
    out["endpoint_means"] = {m: [round(float(H[i].mean()), 3)] + ci(H[i]) for i, m in enumerate(MODELS)}
    def ci_adj(x, fn=np.mean):
        x = np.asarray(x, float)
        bs = np.array([fn(x[rng.choice(len(x), len(x))]) for _ in range(B)])
        lo, hi = np.percentile(bs, [100 * ALPHA_ADJ / 2, 100 * (1 - ALPHA_ADJ / 2)])
        return [round(float(lo), 3), round(float(hi), 3)]
    def paired(a, b):
        d = H[MODELS.index(a)] - H[MODELS.index(b)]
        return [round(float(d.mean()), 3)] + ci(d) + ci_adj(d)   # [point, lo95, hi95, lo_adj, hi_adj]
    out["contrasts"] = {"hcx-exaone": paired("hyperclova-x", "k-exaone"),
                        "hcx-solar": paired("hyperclova-x", "solar-pro-3"),
                        "hcx-flashlite": paired("hyperclova-x", "gemini-3.5-flash-lite")}
    gi, ki = [MODELS.index(m) for m in GLOB], [MODELS.index(m) for m in KOR]
    gapv = H[gi].mean(0) - H[ki].mean(0)
    out["group_gap"] = [round(float(gapv.mean()), 3)] + ci(gapv) + ci_adj(gapv)
    out["ci_format"] = "[point, lo95, hi95, lo_adj, hi_adj]; adjusted = Bonferroni over %d confirmatory comparisons (%.4f two-sided)" % (N_CONFIRMATORY, ALPHA_ADJ)
    # 민감도: (a) 판정 곤란 표시 문항 제외 (b) 문항 검토 결함 후보(관용구) 제외 (c) 둘 다. 네 대비 모두 95%+보정 CI
    unsure_uid = np.array([any(UNS[n][(u, m)] for n in names for m in MODELS) for u in uids])
    flagged_uid = np.array([u in set(flagged_uids) for u in uids])
    def four_contrasts(Hx):
        def pr(a, b):
            d = Hx[MODELS.index(a)] - Hx[MODELS.index(b)]
            return [round(float(d.mean()), 3)] + ci(d) + ci_adj(d)
        g = Hx[gi].mean(0) - Hx[ki].mean(0)
        return {"hcx-exaone": pr("hyperclova-x", "k-exaone"), "hcx-solar": pr("hyperclova-x", "solar-pro-3"),
                "hcx-flashlite": pr("hyperclova-x", "gemini-3.5-flash-lite"),
                "group_gap": [round(float(g.mean()), 3)] + ci(g) + ci_adj(g)}
    out["sensitivity"] = {}
    for label, mask in (("excl_unsure", ~unsure_uid), ("excl_flagged_items", ~flagged_uid), ("excl_both", ~(unsure_uid | flagged_uid))):
        if mask.sum() < len(uids):
            r = four_contrasts(H[:, mask]); r["n_items"] = int(mask.sum())
            r["flashlite_equiv_95"] = bool(r["hcx-flashlite"][1] > -EQUIV_BOUND and r["hcx-flashlite"][2] < EQUIV_BOUND)
            out["sensitivity"][label] = r

    # 4. 판정자 대조
    J = {}
    for j in PRIMARY:
        J[j] = {}
        for m in MODELS:
            for l in open(ROOT / f"results/probe_judge/{j}__{m}.jsonl", encoding="utf-8"):
                r = json.loads(l)
                if r.get("score") is not None:
                    J[j][(r["uid"], m)] = (r["score"], r.get("raw", ""))
    jp = np.array([[np.mean([J[j][(u, m)][0] for j in PRIMARY]) for u in uids] for m in MODELS])
    hum_flat, jud_flat = H.flatten(), jp.flatten()
    model_of = np.repeat(np.array(MODELS), len(uids))
    out["human_vs_judge"] = {"pearson_r": round(float(np.corrcoef(hum_flat, jud_flat)[0, 1]), 3),
                             "qwk_rounded": round(float(qwk(np.rint(hum_flat).astype(int), np.rint(jud_flat).astype(int))), 3),
                             "qwk_per_rater_vs_primary_rounded": {
                                 n: round(float(qwk(np.array([S[n][(u, m)] for m in MODELS for u in uids]),
                                                    np.rint(jud_flat).astype(int))), 3) for n in names}}
    off = hum_flat - jud_flat
    def between_ss(o, lab):
        g = o.mean()
        return sum(((o[lab == m].mean() - g) ** 2) * (lab == m).sum() for m in MODELS)
    uid_flat = np.tile(np.array(uids), len(MODELS))
    def block_perm():  # 같은 문항(블록) 안에서만 엔드포인트 라벨을 섞는다 (대응 설계에 맞는 귀무분포)
        lab = model_of.copy()
        for u in uids:
            ii = np.where(uid_flat == u)[0]
            lab[ii] = rng.permutation(lab[ii])
        return lab
    obs = between_ss(off, model_of)
    p_block = float((np.sum([between_ss(off, block_perm()) >= obs for _ in range(B)]) + 1) / (B + 1))
    # 잔차 오프셋(판정 점수 수준 보정) + uid 블록 부트스트랩 CI.
    # hum_flat/jud_flat/model_of 는 모델 우선(model-major) 배열이므로 전용 블록 인덱스를 쓴다 (2026-09-14 수정:
    # 이전 판은 (uid, model) 순 인덱스를 잘못 적용). 재표집마다 점수 수준별 평균도 다시 추정한다.
    nU = len(uids)
    def block_idx_mm():
        pick = rng.choice(nU, nU)
        return np.concatenate([pick + m_i * nU for m_i in range(len(MODELS))])  # 같은 문항의 6응답을 함께
    def resid_of(o, j):
        lv = {v: o[j == v].mean() for v in np.unique(j)}
        return o - np.array([lv[v] for v in j])
    resid = resid_of(off, jud_flat)
    bs_all = {m: [] for m in MODELS}
    for _ in range(B):
        idx = block_idx_mm()
        r_b = resid_of(off[idx], jud_flat[idx]); mo = model_of[idx]
        for m in MODELS:
            bs_all[m].append(r_b[mo == m].mean())
    resid_ci = {m: [round(float(resid[model_of == m].mean()), 3), round(float(np.percentile(bs_all[m], 2.5)), 3),
                    round(float(np.percentile(bs_all[m], 97.5)), 3)] for m in MODELS}
    out["offset"] = {"overall": round(float(off.mean()), 3),
                     "per_endpoint": {m: round(float(off[model_of == m].mean()), 3) for m in MODELS},
                     "perm_p_within_block": round(p_block, 3),
                     "residual_offset_by_endpoint_block_ci": resid_ci,
                     "inference_unit": "uid block (model-major index; score-level means re-estimated per resample)"}
    jg = jp[gi].mean(0) - jp[ki].mean(0)
    out["group_gap_judge_same_items"] = [round(float(jg.mean()), 3)] + ci(jg)

    # 5. 실패 유형
    both = [p for p in pairs if all(S[n][p] <= 1 for n in names)]
    coded = [p for p in both if all(F[n][p] in FAIL_TYPED for n in names)]
    out["failure_type"] = {"denominators": {"fail_vs_ok_kappa": len(pairs), "type_kappa_conditional": len(coded)},
                           "n_both_fail": len(both), "n_both_coded_definite": len(coded),
                           "n_uncertain_U": {n: sum(1 for p in pairs if F[n][p] == "U") for n in names},
                           "note": "type kappa is conditional on both raters penalizing and giving a definite code; agreement does not validate the type definitions"}
    if len(names) >= 2:
        # (a) 실패 여부(0/1 vs 2)의 일치도: 전체 응답
        fa = ["fail" if S[names[0]][p] <= 1 else "ok" for p in pairs]
        fb = ["fail" if S[names[1]][p] <= 1 else "ok" for p in pairs]
        out["failure_type"]["fail_vs_ok_kappa"] = round(float(cohen_kappa(fa, fb, ["fail", "ok"])), 3)
    if len(names) >= 2 and coded:
        # (b) 유형 일치도: 양측 모두 실패로 보고 확정 코드를 준 응답 (조건부)
        out["failure_type"]["type_kappa_conditional"] = round(float(cohen_kappa([F[names[0]][p] for p in coded],
                                                                     [F[names[1]][p] for p in coded], FAIL_TYPED)), 3)
        agreed = {p: F[names[0]][p] for p in coded if F[names[0]][p] == F[names[1]][p]}
        out["failure_type"]["type_confusion_rows_rater0_cols_rater1"] = [[sum(1 for p in coded if F[names[0]][p] == a and F[names[1]][p] == b) for b in FAIL_TYPED] for a in FAIL_TYPED]
        out["failure_type"]["agreed_share"] = round(len(agreed) / len(coded), 3)
        out["failure_type"]["dist_agreed_by_endpoint"] = {
            m: {c: sum(1 for p, v in agreed.items() if p[1] == m and v == c) for c in FAIL_TYPED} for m in MODELS}
        kw = {p: KW2CODE[classify_kw(J[PRIMARY[0]][p][1])] for p in coded}
        out["failure_type"]["keyword_vs_agreed_match"] = round(
            float(np.mean([kw[p] == v for p, v in agreed.items()])), 3) if agreed else None
    for n in names:  # 감점(0/1) 응답에 한해 집계 (2점에 유형이 붙은 입력 오류는 제외)
        out["failure_type"][f"dist_{n}"] = {m: {c: sum(1 for p in pairs if p[1] == m and S[n][p] <= 1 and F[n][p] == c) for c in FAIL}
                                            for m in MODELS}
    if len(names) >= 2 and coded:
        # 합의 유형 중 retrieval-level(N+F) 비율의 uid 블록 부트스트랩 CI (프로토콜 (9))
        uidx = {u: i for i, u in enumerate(uids)}
        share = {}
        for m in MODELS:
            num_u = np.zeros(len(uids)); den_u = np.zeros(len(uids))   # 문항별 합의 사례 수 (retrieval / 전체)
            for p, v in agreed.items():
                if p[1] == m:
                    den_u[uidx[p[0]]] += 1
                    if v in ("N", "F"):
                        num_u[uidx[p[0]]] += 1
            point = num_u.sum() / den_u.sum() if den_u.sum() else np.nan
            bs = []
            for _ in range(B):
                w = np.bincount(rng.choice(len(uids), len(uids)), minlength=len(uids))
                d = (w * den_u).sum()
                if d:
                    bs.append((w * num_u).sum() / d)
            share[m] = {"n_agreed": int(den_u.sum()), "retrieval_share": round(float(point), 3) if not np.isnan(point) else None,
                        "ci95_block": [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)] if bs else None}
        out["failure_type"]["retrieval_share_agreed_by_endpoint"] = share

    # 사전 선언 규칙 판정
    rules = {}
    def judge_rule(name, c, jd):  # c = [point, lo95, hi95, lo_adj, hi_adj]; 판정은 보정 구간 기준
        lo, hi = c[3], c[4]
        if lo > 0 and jd > 0:
            return "human-validated (같은 방향, Bonferroni 보정 구간이 0 제외)"
        if lo <= 0 <= hi:
            return "방향을 확정하지 못함 (보정 구간이 0 포함): 탐색적 결과로 보고"
        return "방향 뒤집힘: 그대로 보고"
    ce = out["contrasts"]["hcx-exaone"]; cs = out["contrasts"]["hcx-solar"]; cf = out["contrasts"]["hcx-flashlite"]
    jde = float((jp[MODELS.index("hyperclova-x")] - jp[MODELS.index("k-exaone")]).mean())
    jds = float((jp[MODELS.index("hyperclova-x")] - jp[MODELS.index("solar-pro-3")]).mean())
    rules["hcx_vs_exaone"] = judge_rule("exa", ce, jde)
    rules["hcx_vs_solar"] = judge_rule("solar", cs, jds)
    rules["hcx_first_in_group"] = ("human-validated" if rules["hcx_vs_exaone"].startswith("human") and rules["hcx_vs_solar"].startswith("human")
                                   else "not established (두 대비 모두 필요)")
    eq_full = cf[1] > -EQUIV_BOUND and cf[2] < EQUIV_BOUND
    eq_sens = all(v["flashlite_equiv_95"] for v in out["sensitivity"].values()) if out["sensitivity"] else None
    rules["hcx_vs_flashlite_equivalence"] = (("equivalent within ±%.2f on the full set (95%% CI)" % EQUIV_BOUND if eq_full
                                              else "equivalence not established on the full set (95%% CI outside ±%.2f)" % EQUIV_BOUND)
                                             + ("; robust to sensitivity analyses" if eq_sens else "; NOT robust to sensitivity analyses" if eq_sens is False else ""))
    rules["scope"] = "관용구 과제(100문항)에 한정; 경어법과 생성형 평균 전체로 확대하지 않음"
    g = out["group_gap"]
    rules["group_gap"] = "집단 수준 결론 유지 (보정 구간이 0 제외)" if g[3] > 0 else "방향을 확정하지 못함: 판정자 기준으로 한정"
    kap = out["failure_type"].get("type_kappa_conditional")
    rules["typology_placement"] = ("본문 (type kappa >= 0.6)" if kap is not None and kap >= 0.6 else "보충자료 탐색 분석 (type kappa < 0.6 또는 미산출)")
    rules["typology_caveat"] = "배치 규칙일 뿐: kappa는 유형 정의의 타당성이나 특정 엔드포인트의 실패 분포를 인증하지 않음; 빈도와 불확실성은 별도 보고"
    out["decision_rules"] = rules
    return out


# ================= 키트 1 =================
def analyze_kit1(files):
    crit = ["자연성", "명료성", "허용답", "모호성"]   # 2026-09-07 열 이름 변경(단일해석성 -> 모호성 없음); 구 이름도 허용
    R = {}
    for name, path in files.items():
        d = {}
        for row in read_sheet(path):
            iid = row["item_id"].strip()
            vals = []
            for c in crit:
                try:
                    vals.append(col(row, c))
                except KeyError:
                    vals.append(col(row, "단일해석성"))
            ex = col(row, "제외").upper()
            assert all(v in ("1", "2", "3") for v in vals) and ex in ("Y", "N"), f"{name} {iid}: 값 누락/위반 {vals} {ex}"
            d[iid] = {"scores": [int(v) for v in vals], "exclude": ex == "Y", "comment": col(row, "의견")}
        R[name] = d
    names = list(R)
    items = sorted(R[names[0]])
    out = {"n_items": len(items), "reviewers": names, "per_criterion_mean": {}, "agreement": {}}
    out["exact_agreement"] = {}; out["share_of_3"] = {}; out["validity_1_items"] = {}
    for i, c in enumerate(crit):
        out["per_criterion_mean"][c] = round(float(np.mean([R[n][it]["scores"][i] for n in names for it in items])), 3)
        out["share_of_3"][c] = round(float(np.mean([R[n][it]["scores"][i] == 3 for n in names for it in items])), 3)
        if len(names) >= 2:
            a = np.array([R[names[0]][it]["scores"][i] for it in items]) - 1
            b = np.array([R[names[1]][it]["scores"][i] for it in items]) - 1
            out["agreement"][c] = round(float(qwk(a, b)), 3)
            out["exact_agreement"][c] = round(float((a == b).mean()), 3)
    v1 = {n: sorted(it for it in items if R[n][it]["scores"][2] == 1) for n in names}
    out["validity_1_items"] = {**v1, "intersection": sorted(set.intersection(*[set(v) for v in v1.values()])) if len(names) >= 2 else []}
    out["all_3_both"] = int(sum(1 for it in items if all(R[n][it]["scores"][k] == 3 for n in names for k in range(4))))
    if len(names) >= 2:
        out["agreement"]["exclude_kappa"] = round(float(cohen_kappa(
            ["Y" if R[names[0]][it]["exclude"] else "N" for it in items],
            ["Y" if R[names[1]][it]["exclude"] else "N" for it in items], ["Y", "N"])), 3)
    flagged = [it for it in items if any(R[n][it]["exclude"] or R[n][it]["scores"][2] <= 1 for n in names)]
    out["flagged"] = {"n": len(flagged),
                      "by_task": {t: [sum(1 for it in flagged if it.startswith(t)), sum(1 for it in items if it.startswith(t))]
                                  for t in ("hon", "idm", "cul")},
                      "items": {it: {n: {"scores": R[n][it]["scores"], "exclude": R[n][it]["exclude"],
                                         "comment": R[n][it]["comment"]} for n in names} for it in flagged}}
    # 7. 민감도: 결함 후보 제외 시 판정 점수 기반 집단 격차/순위 (hon+idm, 주판정 평균)
    J = {}
    for m in MODELS:
        sc = {}
        for j in PRIMARY:
            for l in open(ROOT / f"results/probe_judge/{j}__{m}.jsonl", encoding="utf-8"):
                r = json.loads(l)
                if r.get("score") is not None:
                    sc.setdefault(r["uid"], []).append(r["score"])
        J[m] = {u: np.mean(v) for u, v in sc.items()}
    common = sorted(set.intersection(*[set(J[m]) for m in MODELS]))
    def summary(us):
        gm = {m: float(np.mean([J[m][u] for u in us if u.startswith("hon")]) / 2
                       + np.mean([J[m][u] for u in us if u.startswith("idm")]) / 2) for m in MODELS}
        return {"gen_mean": {m: round(v, 3) for m, v in gm.items()},
                "rank": sorted(MODELS, key=lambda m: -gm[m]),
                "group_gap": round(float(np.mean([gm[m] for m in GLOB]) - np.mean([gm[m] for m in KOR])), 3)}
    keep = [u for u in common if u not in set(flagged)]
    out["sensitivity"] = {"all_items": summary(common), "excluding_flagged": summary(keep), "n_kept": len(keep),
                          "scope": "LLM-judge generative means (honorific+idiom); culture MCQ below; human contrasts in kit2 sensitivity"}
    # 문화 MCQ: 결함 후보 제외 정확도
    cul_flagged = {"probe_" + it for it in flagged if it.startswith("cul")}
    cul_dir = ROOT / "results/probe-culture"
    if cul_dir.exists() and cul_flagged:
        acc = {}
        for m in MODELS:
            rows = [json.loads(l) for l in open(cul_dir / f"{m}.jsonl", encoding="utf-8")]
            allr = [r for r in rows if "error" not in r]; kept = [r for r in allr if r["uid"] not in cul_flagged]
            acc[m] = {"all": round(sum(r["correct"] for r in allr) / len(allr), 3), "excl_flagged": round(sum(r["correct"] for r in kept) / len(kept), 3), "n_kept": len(kept)}
        out["culture_sensitivity"] = acc
    out["flagged_uids"] = flagged
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit2", nargs="*", default=[], help="NAME=path ...")
    ap.add_argument("--kit1", nargs="*", default=[], help="NAME=path ...")
    a = ap.parse_args()
    out = {}
    flagged = []
    if a.kit1:
        out["kit1"] = analyze_kit1(dict(x.split("=", 1) for x in a.kit1)); flagged = out["kit1"]["flagged_uids"]
    if a.kit2:
        out["kit2"] = analyze_kit2(dict(x.split("=", 1) for x in a.kit2), flagged_uids=[u for u in flagged if u.startswith("idm")])
        k = out["kit2"]
        print(f"[키트 2] 응답 {k['n_responses']}, 평가자 {k['raters']}, QWK {k['inter_rater']}, alpha {k['kripp_alpha_ordinal']}")
        print("  엔드포인트 평균:", k["endpoint_means"])
        print("  대비:", k["contrasts"], "| 집단 격차:", k["group_gap"], "| 같은 문항 판정 격차:", k["group_gap_judge_same_items"])
        print("  인간 vs 판정:", k["human_vs_judge"], "| 오프셋:", k["offset"])
        print("  실패 유형:", {x: y for x, y in k["failure_type"].items() if not x.startswith("dist_") and x != "retrieval_share_agreed_by_endpoint"})
        print("  retrieval share (agreed) by endpoint:", k["failure_type"].get("retrieval_share_agreed_by_endpoint"))
        print("  민감도:", json.dumps(k["sensitivity"], ensure_ascii=False))
        print("  규칙 판정:", k["decision_rules"])
    if a.kit1:
        k = out["kit1"]
        print(f"[키트 1] 문항 {k['n_items']}, 검토자 {k['reviewers']}, 기준별 평균 {k['per_criterion_mean']}, QWK {k['agreement']}")
        print("  정확 일치:", k["exact_agreement"], "| 3점 비율:", k["share_of_3"], "| 전부 3(양측):", k["all_3_both"], "| validity=1:", k["validity_1_items"])
        print("  문화 민감도:", k.get("culture_sensitivity"))
        print("  결함 후보:", k["flagged"]["n"], k["flagged"]["by_task"], "| 민감도:", k["sensitivity"]["all_items"]["group_gap"],
              "->", k["sensitivity"]["excluding_flagged"]["group_gap"], "순위 동일:",
              k["sensitivity"]["all_items"]["rank"] == k["sensitivity"]["excluding_flagged"]["rank"])
    json.dump(out, open(HERE / "results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("저장: analysis/expert_eval_r2/results.json")


if __name__ == "__main__":
    main()
