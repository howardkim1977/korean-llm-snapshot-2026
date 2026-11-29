"""5개 모델에 벤치마크 실행. OpenAI 호환 API (OpenRouter + FriendliAI).

사용:
  python run_eval.py --model all --limit 50          # 파일럿 (벤치마크당 50문항)
  python run_eval.py --model kimi-k3                 # 전체 실행
  python run_eval.py --model all --thinking          # thinking on
  python run_eval.py --model all --template t1       # 템플릿 민감도용

문항 단위 캐싱: results/<run>/<model>.jsonl 에 append, 재실행 시 완료된 uid 건너뜀.
"""
import argparse
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from openai import OpenAI

ROOT = Path(__file__).parent

# reason_off/on: thinking 조건별 extra_body. Gemini 3.x는 추론을 끌 수 없어
# effort=minimal이 사실상의 off 조건 (논문에 명시할 것).
MODELS = {
    "k-exaone": {
        "provider": "friendli",
        "id": "LGAI-EXAONE/K-EXAONE-236B-A23B",
        "price": (0.2, 0.8),
        "reason_off": {"chat_template_kwargs": {"enable_thinking": False}},
        "reason_on": {"chat_template_kwargs": {"enable_thinking": True}},
    },
    "solar-pro-3": {
        "provider": "openrouter",
        "id": "upstage/solar-pro-3",
        "price": (0.15, 0.6),
        "reason_off": {"reasoning": {"enabled": False}},
        "reason_on": {"reasoning": {"enabled": True}},
    },
    "kimi-k3": {
        "provider": "openrouter",
        "id": "moonshotai/kimi-k3",
        "price": (3.0, 15.0),
        "reason_off": {"reasoning": {"enabled": False}},
        "reason_on": {"reasoning": {"enabled": True}},
    },
    "gemini-3.6-flash": {
        "provider": "openrouter",
        "id": "google/gemini-3.6-flash",
        "price": (1.5, 7.5),  # 표준 게시가. 라우팅 선호는 최저가지만 청구 티어 검증 불가하여 보수적으로 표준가 사용
        "extra": {"provider": {"sort": "price"}},
        "reason_off": {"reasoning": {"effort": "minimal"}},
        "reason_on": {"reasoning": {"enabled": True}},
    },
    "gemini-3.5-flash-lite": {
        "provider": "openrouter",
        "id": "google/gemini-3.5-flash-lite",
        "price": (0.3, 2.5),
        "extra": {"provider": {"sort": "price"}},
        "reason_off": {"reasoning": {"effort": "minimal"}},
        "reason_on": {"reasoning": {"enabled": True}},
    },
    # 리뷰 대응 추가 (2026-07-24): 상용 플래그십 HCX-007, CLOVA Studio OpenAI 호환 API
    "hyperclova-x": {
        "provider": "clova",
        "id": "HCX-007",
        "price": (0.91, 3.62),  # 콘솔 요금: 입력 1.25원/출력 5원 per 1K tok (2026-07-24), 1 USD=1,380 KRW 가정
        # thinking.effort: none=추론 끔 / low=추론 시 기본값 (공식 v3 thinking 문서).
        # on 조건은 타 모델과 동일하게 "기본 추론"이 되도록 low 사용.
        "reason_off": {"reasoning_effort": "none"},
        "reason_on": {"reasoning_effort": "low"},
    },
}

PROVIDERS = {
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        # .env가 OpenRouter 키를 OPENAI_API_KEY로 정의함 (OPENAI_BASE_URL=openrouter.ai)
        "key_env": ["OPENROUTER_API_KEY", "OPENAI_API_KEY"],
    },
    "friendli": {
        "base_url": "https://api.friendli.ai/serverless/v1",
        "key_env": ["FRIENDLI_TOKEN", "EXAONE_API_KEY"],
    },
    "clova": {
        "base_url": "https://clovastudio.stream.ntruss.com/v1/openai",
        "key_env": ["CLOVA_STUDIO_API_KEY"],
    },
}

TEMPLATES = {
    "t0": "다음 객관식 문제를 읽고, 정답 선택지의 알파벳 하나만 출력하시오.\n\n{body}\n\n정답:",
    "t1": "문제를 풀고 정답을 고르세요. 답은 알파벳(A, B, C, D, E) 하나로만 답하세요.\n\n{body}\n\n답:",
    "t2": "[객관식]\n{body}\n\n위 문제의 정답 알파벳만 쓰시오.",
}

# CLOVA Studio 레이트리밋 (공식 문서 clovastudio-ratelimiting):
# TPM은 "입력 토큰 + max_completion_tokens"를 예약 차감. 테스트앱 60 QPM/60K TPM,
# 서비스앱 180 QPM/300K TPM. 환경변수 CLOVA_QPM/CLOVA_TPM으로 상한 설정.
CLOVA_QPM = int(os.environ.get("CLOVA_QPM", "60"))
CLOVA_TPM = int(os.environ.get("CLOVA_TPM", "60000"))
_clova_lock = threading.Lock()
_clova_last = [0.0]

def clova_interval(reserve_tokens):
    # QPM 간격과 TPM(예약 기준) 간격 중 큰 쪽 + 5% 마진
    return max(60.0 / CLOVA_QPM, 60.0 * reserve_tokens / CLOVA_TPM) * 1.05

def clova_throttle(interval=1.2):
    with _clova_lock:
        wait = _clova_last[0] + interval - time.time()
        if wait > 0:
            time.sleep(wait)
        _clova_last[0] = time.time()

LETTERS = "ABCDE"
THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
ANS_TAIL_RE = re.compile(r"정답[은는이:\s]*\**[\s(]*([A-E])(?![A-Za-z])")
ANS_RE = re.compile(r"(?<![A-Za-z])([A-E])(?![A-Za-z])")
CIRCLED = {c: LETTERS[i] for i, c in enumerate("①②③④⑤")}


def build_body(item):
    if item["choices"] is None:  # HAE-RAE: 선택지가 본문에 포함
        return item["question"]
    opts = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(item["choices"]))
    return f"{item['question']}\n\n{opts}"


def parse_answer(content):
    content = THINK_RE.sub("", content or "").strip()
    # 우선순위: 마지막 "정답: X" 패턴 > 마지막 단독 알파벳 > 마지막 원문자(①~⑤)
    tail = ANS_TAIL_RE.findall(content)
    if tail:
        return tail[-1]
    letters = ANS_RE.findall(content)
    if letters:
        return letters[-1]
    circled = [CIRCLED[c] for c in content if c in CIRCLED]
    return circled[-1] if circled else None


def call_one(client, model_cfg, item, template, thinking):
    prompt = TEMPLATES[template].format(body=build_body(item))
    kwargs = {
        "model": model_cfg["id"],
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
    }
    # CLOVA Studio(HCX-007)는 max_tokens를 거부하고 max_completion_tokens만 허용.
    # TPM 예약 차감 때문에 비추론 캡을 768로 낮춤 (기존 수집분의 99.6%가 768 이하;
    # 캡 도달분은 높은 캡으로 재수집하는 2단계 절차 - 논문 3.4절과 동일).
    if model_cfg["provider"] == "clova":
        kwargs["max_completion_tokens"] = 16384 if thinking else 768
    else:
        kwargs["max_tokens"] = 16384 if thinking else 8192
    extra_body = dict(model_cfg.get("extra", {}))
    extra_body.update(model_cfg["reason_on" if thinking else "reason_off"])
    kwargs["extra_body"] = extra_body

    last_err = None
    for attempt in range(5):
        try:
            if model_cfg["provider"] == "clova":
                reserve = (16384 if thinking else 768) + 500  # 캡 + 평균 입력 여유
                clova_throttle(clova_interval(reserve))
            resp = client.chat.completions.create(**kwargs)
            msg = resp.choices[0].message
            content = msg.content or ""
            reasoning = (getattr(msg, "reasoning", None)
                         or getattr(msg, "reasoning_content", None) or "")
            parsed = parse_answer(content)
            u = resp.usage
            return {
                "uid": item["uid"],
                "parsed": parsed,
                "gold": item["gold"],
                "correct": parsed == item["gold"],
                "content": content[:6000],
                "reasoning_chars": len(reasoning),
                "in_tok": u.prompt_tokens if u else None,
                "out_tok": u.completion_tokens if u else None,
            }
        except Exception as e:
            last_err = e
            # 429(레이트리밋)는 길게 대기, 그 외는 지수 백오프
            time.sleep(20 * (attempt + 1) if "429" in str(e) else 2 ** attempt)
    return {"uid": item["uid"], "error": str(last_err)[:500], "gold": item["gold"],
            "parsed": None, "correct": False}


def run_model(name, items, template, thinking, run_dir, workers):
    cfg = MODELS[name]
    prov = PROVIDERS[cfg["provider"]]
    api_key = next((os.environ[k] for k in prov["key_env"] if os.environ.get(k)),
                   None)
    if not api_key:
        print(f"[{name}] SKIP: {'/'.join(prov['key_env'])} 환경변수가 없습니다")
        return
    client = OpenAI(base_url=prov["base_url"], api_key=api_key, timeout=300)

    out_path = run_dir / f"{name}.jsonl"
    done = set()
    if out_path.exists():
        with open(out_path, encoding="utf-8") as f:
            done = {json.loads(l)["uid"] for l in f if l.strip()}
    todo = [it for it in items if it["uid"] not in done]
    print(f"[{name}] total={len(items)} done={len(done)} todo={len(todo)}")
    if not todo:
        return

    lock = threading.Lock()
    n_done, n_err = 0, 0
    with open(out_path, "a", encoding="utf-8") as f, \
         ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(call_one, client, cfg, it, template, thinking)
                   for it in todo]
        for fut in as_completed(futures):
            rec = fut.result()
            with lock:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                n_done += 1
                if "error" in rec:
                    n_err += 1
                if n_done % 100 == 0:
                    print(f"[{name}] {n_done}/{len(todo)} (errors: {n_err})")
    print(f"[{name}] finished: {n_done}, errors: {n_err}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    help="모델 이름 또는 'all': " + ", ".join(MODELS))
    ap.add_argument("--items", default="data/items_main.jsonl")
    ap.add_argument("--limit", type=int, default=0,
                    help="벤치마크당 문항 수 제한 (파일럿용, 앞에서부터)")
    ap.add_argument("--sample", type=int, default=0,
                    help="벤치마크당 무작위 샘플 수 (seed=123, 서브샘플 실험용)")
    ap.add_argument("--template", default="t0", choices=list(TEMPLATES))
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--run", default=None, help="결과 디렉토리명 (기본: 자동)")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    with open(ROOT / args.items, encoding="utf-8") as f:
        items = [json.loads(l) for l in f]

    if args.limit or args.sample:
        by_bench = {}
        for it in items:
            by_bench.setdefault(it["benchmark"], []).append(it)
        if args.sample:
            import random
            rng = random.Random(123)
            items = [it for b in sorted(by_bench)
                     for it in rng.sample(by_bench[b],
                                          min(args.sample, len(by_bench[b])))]
        else:
            items = [it for b in sorted(by_bench) for it in by_bench[b][:args.limit]]

    run_name = args.run or (
        ("pilot" if args.limit else "main")
        + ("-thinking" if args.thinking else "")
        + (f"-{args.template}" if args.template != "t0" else ""))
    run_dir = ROOT / "results" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"run={run_name} items={len(items)} template={args.template} "
          f"thinking={args.thinking}")

    names = list(MODELS) if args.model == "all" else [args.model]
    for name in names:
        run_model(name, items, args.template, args.thinking, run_dir,
                  args.workers)


if __name__ == "__main__":
    main()
