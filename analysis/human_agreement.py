"""사람-심판 일치도(QWK) 계산 코드 (심사자 검증용).

입력: analysis/human_scores.json (초기), analysis/human_scores_adjudicated.json,
      analysis/human_eval_key.json (표본-모델/uid 매핑),
      results/probe_judge/<judge>__<model>.jsonl
출력: 단계별 완전일치율과 quadratic weighted kappa.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
JUDGES = ["gpt-5.6-sol", "opus-4.8", "gpt-5.2"]


def qwk(a, b, k=3):
    a, b = np.array(a), np.array(b)
    O = np.zeros((k, k))
    for x, y in zip(a, b):
        O[x, y] += 1
    W = np.array([[(i - j) ** 2 / (k - 1) ** 2 for j in range(k)]
                  for i in range(k)])
    E = np.outer(np.bincount(a, minlength=k),
                 np.bincount(b, minlength=k)) / len(a)
    return 1 - (W * O).sum() / (W * E).sum()


key = {k["sample_id"]: k for k in
       json.load(open(ROOT / "analysis/human_eval_key.json", encoding="utf-8"))}
judge = {j: {} for j in JUDGES}
for j in JUDGES:
    for s, k in key.items():
        for l in open(ROOT / f"results/probe_judge/{j}__{k['model']}.jsonl",
                      encoding="utf-8"):
            r = json.loads(l)
            if r["uid"] == k["uid"]:
                judge[j][s] = r["score"]
                break

for stage, path in [("initial", "analysis/human_scores.json"),
                    ("adjudicated", "analysis/human_scores_adjudicated.json")]:
    h = json.load(open(ROOT / path))
    order = sorted(h)
    hs = [h[s] for s in order]
    for j in JUDGES:
        js = [judge[j][s] for s in order]
        exact = float(np.mean([a == b for a, b in zip(hs, js)]))
        print(f"{stage:11s} human vs {j:12s} exact {exact:.2f} "
              f"QWK {qwk(hs, js):.3f}  (n={len(order)})")
