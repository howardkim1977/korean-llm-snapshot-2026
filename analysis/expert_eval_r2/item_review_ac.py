"""문항 검토(키트 1) 일치도의 유병률 강건 지수: Gwet AC1(명목)과 AC2(선형 가중, 순서).
배경: 평점의 89-94%가 최고 범주(3)에 몰려 카파류 계수가 낮게 나오는 유병률 역설(Feinstein & Cicchetti 1990).
입력: returned/clean/reviewer_F.xlsx, reviewer_G.xlsx (analyze.py와 동일). 문항 부트스트랩 95% CI(B=5000, seed 2028).
산출: analysis/expert_eval_r2/item_review_ac.json"""
import json
from pathlib import Path
import numpy as np
from openpyxl import load_workbook
HERE = Path(__file__).parent
CRIT = {"naturalness": 6, "clarity": 7, "reference_validity": 8, "no_ambiguity": 9}

def read(p):
    ws = load_workbook(p).active
    return {r[0]: r for r in ws.iter_rows(min_row=2, values_only=True) if r[0]}

F, G = read(HERE / "returned/clean/reviewer_F.xlsx"), read(HERE / "returned/clean/reviewer_G.xlsx")
ids = sorted(set(F) & set(G))
K = [1, 2, 3]

def gwet(a, b, weighted):
    a, b = np.asarray(a), np.asarray(b); q = len(K)
    w = np.array([[1 - abs(i - j) / (q - 1) if weighted else float(i == j) for j in range(q)] for i in range(q)])
    ia, ib = a - 1, b - 1
    pa = w[ia, ib].mean()
    pi = np.array([((a == k).mean() + (b == k).mean()) / 2 for k in K])
    tw = w.sum()
    pe = tw / (q * (q - 1)) * (pi * (1 - pi)).sum()
    return (pa - pe) / (1 - pe), pa

rng = np.random.default_rng(2028)
out = {"n_items": len(ids), "criteria": {}}
for name, col in CRIT.items():
    a = np.array([int(F[i][col]) for i in ids]); b = np.array([int(G[i][col]) for i in ids])
    res = {}
    for label, wflag in (("AC1", False), ("AC2_linear", True)):
        est, pa = gwet(a, b, wflag)
        boots = []
        for _ in range(5000):
            idx = rng.integers(0, len(ids), len(ids)); boots.append(gwet(a[idx], b[idx], wflag)[0])
        res[label] = {"estimate": round(float(est), 3), "ci95": [round(float(np.percentile(boots, 2.5)), 3), round(float(np.percentile(boots, 97.5)), 3)], "observed_agreement": round(float(pa), 3)}
    res["share_top_category"] = round(float(((a == 3).mean() + (b == 3).mean()) / 2), 3)
    out["criteria"][name] = res
json.dump(out, open(HERE / "item_review_ac.json", "w"), indent=1)
for k, v in out["criteria"].items():
    print(k, "| AC1", v["AC1"]["estimate"], v["AC1"]["ci95"], "| AC2", v["AC2_linear"]["estimate"], v["AC2_linear"]["ci95"], "| exact", v["AC1"]["observed_agreement"], "| top share", v["share_top_category"])
