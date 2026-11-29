"""프로브셋 생성형 태스크(경어법, 관용 표현) 응답 수집.

사용: python probe_eval.py --model all
결과: results/probe_gen/<model>.jsonl (문항 단위 캐싱, 재실행 시 이어서)
"""
import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from openai import OpenAI

from run_eval import MODELS, PROVIDERS, clova_throttle

ROOT = Path(__file__).parent


def load_items():
    items = []
    for l in open(ROOT / "probeset/honorific_100.jsonl", encoding="utf-8"):
        it = json.loads(l)
        it["prompt"] = (
            "다음 문장을 지시된 상황에 맞는 올바른 한국어 존대 표현으로 바꾸시오.\n"
            f"상황: {it['situation']}\n"
            f"요구: {it['target']}\n"
            f"문장: {it['source']}\n"
            "바꾼 문장만 출력하시오.")
        items.append(it)
    for l in open(ROOT / "probeset/idiom_100.jsonl", encoding="utf-8"):
        it = json.loads(l)
        it["prompt"] = (
            "다음 상황을 한국 속담이나 관용구를 사용하여 자연스러운 한 문장으로 표현하시오.\n"
            f"상황: {it['situation']}\n"
            "문장만 출력하시오.")
        items.append(it)
    return items


def call_one(client, cfg, it):
    tok_field = ("max_completion_tokens" if cfg["provider"] == "clova"
                 else "max_tokens")
    kwargs = {
        "model": cfg["id"],
        "messages": [{"role": "user", "content": it["prompt"]}],
        "temperature": 0,
        tok_field: 2048,
        "extra_body": {**cfg.get("extra", {}), **cfg["reason_off"]},
    }
    last = None
    for attempt in range(5):
        try:
            if cfg["provider"] == "clova":
                clova_throttle()
            resp = client.chat.completions.create(**kwargs)
            u = resp.usage
            return {"uid": it["uid"],
                    "content": (resp.choices[0].message.content or "").strip()[:2000],
                    "in_tok": u.prompt_tokens if u else None,
                    "out_tok": u.completion_tokens if u else None}
        except Exception as e:
            last = e
            time.sleep(20 * (attempt + 1) if "429" in str(e) else 2 ** attempt)
    return {"uid": it["uid"], "error": str(last)[:300]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="all")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    items = load_items()
    out_dir = ROOT / "results/probe_gen"
    out_dir.mkdir(parents=True, exist_ok=True)

    for name in (list(MODELS) if args.model == "all" else [args.model]):
        cfg = MODELS[name]
        prov = PROVIDERS[cfg["provider"]]
        key = next((os.environ[k] for k in prov["key_env"] if os.environ.get(k)), None)
        if not key:
            print(f"[{name}] SKIP: 키 없음")
            continue
        client = OpenAI(base_url=prov["base_url"], api_key=key, timeout=300)
        path = out_dir / f"{name}.jsonl"
        done = set()
        if path.exists():
            done = {json.loads(l)["uid"] for l in open(path, encoding="utf-8")}
        todo = [it for it in items if it["uid"] not in done]
        print(f"[{name}] todo={len(todo)}")
        lock = threading.Lock()
        with open(path, "a", encoding="utf-8") as f, \
             ThreadPoolExecutor(max_workers=args.workers) as ex:
            for fut in as_completed([ex.submit(call_one, client, cfg, it)
                                     for it in todo]):
                with lock:
                    f.write(json.dumps(fut.result(), ensure_ascii=False) + "\n")
                    f.flush()
        errs = sum(1 for l in open(path, encoding="utf-8") if '"error"' in l)
        print(f"[{name}] done, errors={errs}")


if __name__ == "__main__":
    main()
