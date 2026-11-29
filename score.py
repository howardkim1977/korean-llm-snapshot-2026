"""결과 집계: 모델 x 벤치마크/카테고리 정확도 + 비용.

사용: python score.py results/pilot
출력: 콘솔 요약 + <run_dir>/summary_benchmark.csv, summary_category.csv
"""
import json
import sys
from pathlib import Path

import pandas as pd

from run_eval import MODELS

ROOT = Path(__file__).parent


def load_items():
    meta = {}
    for p in [ROOT / "data/items_main.jsonl", ROOT / "data/items_kmmlu_full.jsonl"]:
        if p.exists():
            with open(p, encoding="utf-8") as f:
                for l in f:
                    it = json.loads(l)
                    meta[it["uid"]] = (it["benchmark"], it["category"])
    return meta


def main():
    run_dir = Path(sys.argv[1])
    meta = load_items()

    rows = []
    for path in sorted(run_dir.glob("*.jsonl")):
        model = path.stem
        with open(path, encoding="utf-8") as f:
            for l in f:
                r = json.loads(l)
                if r["uid"] not in meta:  # 데이터셋에서 제외된 문항 (denoising 등)
                    continue
                bench, cat = meta[r["uid"]]
                rows.append({
                    "model": model, "benchmark": bench, "category": cat,
                    "correct": bool(r.get("correct")),
                    "parsed": r.get("parsed") is not None,
                    "error": "error" in r,
                    "in_tok": r.get("in_tok") or 0,
                    "out_tok": r.get("out_tok") or 0,
                })
    if not rows:
        print("결과 파일이 없습니다:", run_dir)
        return
    df = pd.DataFrame(rows)

    bench = df.groupby(["model", "benchmark"]).agg(
        n=("correct", "size"), acc=("correct", "mean"),
        parse_rate=("parsed", "mean"), errors=("error", "sum")).reset_index()
    overall = df.groupby("model").agg(
        n=("correct", "size"), acc=("correct", "mean"),
        parse_rate=("parsed", "mean"), errors=("error", "sum"),
        in_tok=("in_tok", "sum"), out_tok=("out_tok", "sum")).reset_index()
    overall["cost_usd"] = overall.apply(
        lambda r: (r.in_tok * MODELS[r.model]["price"][0]
                   + r.out_tok * MODELS[r.model]["price"][1]) / 1e6
        if r.model in MODELS else float("nan"), axis=1)

    cat = df.groupby(["model", "benchmark", "category"]).agg(
        n=("correct", "size"), acc=("correct", "mean")).reset_index()

    pd.set_option("display.width", 200)
    print("=== 모델 전체 ===")
    print(overall.round(4).to_string(index=False))
    print("\n=== 모델 x 벤치마크 ===")
    print(bench.round(4).pivot(index="benchmark", columns="model",
                               values="acc").round(4).to_string())

    bench.to_csv(run_dir / "summary_benchmark.csv", index=False)
    cat.to_csv(run_dir / "summary_category.csv", index=False)
    overall.to_csv(run_dir / "summary_overall.csv", index=False)
    print(f"\nCSV 저장: {run_dir}/summary_*.csv")


if __name__ == "__main__":
    main()
