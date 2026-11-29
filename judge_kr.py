"""국산 판정자 민감도 분석용 추가 채점 (ETRI Major Revision R1 2-4 대응, 2026-09-06).

주 판정(judge.py의 JUDGES 4종)은 건드리지 않는다. 참여 모델인 HCX-007(CLOVA Studio)과
K-EXAONE 2.0(FriendliAI, 7월 참여 모델의 후속)을 판정자로 써서 같은 프롬프트, 같은 0-2 척도로 프로브 응답
1,200건(200문항 x 6 엔드포인트)을 채점한다. 자기선호 편향은 검정하려는 방향(글로벌
판정자의 글로벌 편향)과 반대이므로 보수적 검정이 된다. 분석은 analysis/kr_judge_sensitivity.py.

결과: results/probe_judge/<judge>__<model>.jsonl (judge.py와 동일 형식, 이어받기 지원)
사용: source .env && python judge_kr.py [--judges hcx-007,k-exaone-2.0] [--models m1,m2] [--limit N]
"""
import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from openai import OpenAI

import re

from judge import PROMPT, load_probe_items

# judge.py의 SCORE_RE 확장: HCX-007이 {"score": "2"}처럼 따옴표로 감싼 숫자를 내는 경우 허용
SCORE_RE = re.compile(r'"score"\s*:\s*"?([012])"?')
from run_eval import MODELS, PROVIDERS, clova_interval, clova_throttle

ROOT = Path(__file__).parent

# 엔드포인트 설정은 run_eval.MODELS와 동일한 것을 재사용 (같은 모델, 같은 추론-off 옵션).
JUDGES_KR = {
    "hcx-007": {
        "provider": "clova",
        "id": MODELS["hyperclova-x"]["id"],
        "extra_body": MODELS["hyperclova-x"]["reason_off"],   # reasoning_effort: none
        "cap_kw": "max_completion_tokens",                     # CLOVA는 max_tokens 거부
        "cap": 300,                                            # JSON 한 줄이면 충분, TPM 예약 최소화
        "workers": 1,                                          # QPM/TPM 스로틀은 clova_throttle이 담당
    },
    # 2026-09-06 확인: Friendli 서버리스에서 7월 참여 모델 K-EXAONE-236B-A23B가 내려가고
    # 후속 K-EXAONE-2.0-750B-A37B만 제공됨 (curl /models). 같은 계열의 후속 모델을 판정자로 사용.
    "k-exaone-2.0": {
        "provider": "friendli",
        "id": "LGAI-EXAONE/K-EXAONE-2.0-750B-A37B",
        "extra_body": MODELS["k-exaone"]["reason_off"],        # enable_thinking: False
        "cap_kw": "max_tokens",
        "cap": 512,
        "workers": 8,
    },
}


def make_client(provider):
    prov = PROVIDERS[provider]
    key = next((os.environ[k] for k in prov["key_env"] if os.environ.get(k)), None)
    if not key:
        raise SystemExit(f"{provider}: {'/'.join(prov['key_env'])} 환경변수가 없습니다 (source .env)")
    return OpenAI(base_url=prov["base_url"], api_key=key, timeout=300)


def call_judge_kr(client, cfg, item, resp_content, uid, model):
    prompt = PROMPT.format(task=item["task"], problem=item["problem"],
                           reference=item["reference"], response=resp_content)
    kwargs = {"model": cfg["id"],
              "messages": [{"role": "user", "content": prompt}],
              "temperature": 0, cfg["cap_kw"]: cfg["cap"],
              "extra_body": dict(cfg["extra_body"])}
    last = None
    for attempt in range(5):
        try:
            if cfg["provider"] == "clova":
                clova_throttle(clova_interval(cfg["cap"] + 500))
            r = client.chat.completions.create(**kwargs)
            msg = r.choices[0].message
            content = msg.content or ""
            reasoning = (getattr(msg, "reasoning", None)
                         or getattr(msg, "reasoning_content", None) or "")
            m = SCORE_RE.search(content)
            u = r.usage
            return {"uid": uid, "model": model,
                    "score": int(m.group(1)) if m else None,
                    "raw": content[:500],
                    "reasoning_chars": len(reasoning),
                    "in_tok": u.prompt_tokens if u else None,
                    "out_tok": u.completion_tokens if u else None}
        except Exception as e:
            last = e
            time.sleep(20 * (attempt + 1) if "429" in str(e) else 2 ** attempt)
    return {"uid": uid, "model": model, "score": None, "error": str(last)[:300]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judges", default=",".join(JUDGES_KR))
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--limit", type=int, default=0, help="판정자x모델당 최대 건수(스모크 테스트용)")
    a = ap.parse_args()

    items = load_probe_items()
    out_dir = ROOT / "results/probe_judge"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    for judge in a.judges.split(","):
        cfg = JUDGES_KR[judge]
        client = make_client(cfg["provider"])
        for model in a.models.split(","):
            gen_path = ROOT / f"results/probe_gen/{model}.jsonl"
            responses = {}
            for l in open(gen_path, encoding="utf-8"):
                r = json.loads(l)
                if "error" not in r:
                    responses[r["uid"]] = r["content"]
            path = out_dir / f"{judge}__{model}.jsonl"
            done = set()
            if path.exists():
                # 점수가 있는 기록만 완료로 간주 (오류/파싱 실패는 재시도)
                done = {r["uid"] for r in map(json.loads, open(path, encoding="utf-8"))
                        if r.get("score") is not None}
            todo = [(u, c) for u, c in responses.items() if u not in done and u in items]
            if a.limit:
                todo = todo[:a.limit]
            print(f"[{judge} x {model}] todo={len(todo)} done={len(done)}", flush=True)
            lock = threading.Lock()
            n_ok = n_fail = 0
            with open(path, "a", encoding="utf-8") as f, \
                 ThreadPoolExecutor(max_workers=cfg["workers"]) as ex:
                futs = [ex.submit(call_judge_kr, client, cfg, items[u], c, u, model)
                        for u, c in todo]
                for fut in as_completed(futs):
                    res = fut.result()
                    with lock:
                        f.write(json.dumps(res, ensure_ascii=False) + "\n")
                        f.flush()
                    if res.get("score") is None:
                        n_fail += 1
                    else:
                        n_ok += 1
            print(f"[{judge} x {model}] ok={n_ok} unparsed/error={n_fail} "
                  f"elapsed={time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
