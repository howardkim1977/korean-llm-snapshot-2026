"""프로브셋 생성형 응답 복수 심판 채점 (JUDGES dict 참조: 주심판 GPT-5.6-sol + Opus 5, 보조 GPT-5.2 + Opus 4.8).

사용: python judge.py
결과: results/probe_judge/<judge>__<model>.jsonl
"""
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from openai import OpenAI

from run_eval import MODELS

ROOT = Path(__file__).parent

# 주 심판: gpt-5.6-sol + opus-5. 보조 심판: gpt-5.2(이전 세대 OpenAI),
# opus-4.8(이전 세대 Anthropic) - 일치도/순위 강건성 검증용, 결과 파일 보존.
JUDGES = {
    "gpt-5.6-sol": "openai/gpt-5.6-sol",
    "opus-5": "anthropic/claude-opus-5",
    "gpt-5.2": "openai/gpt-5.2",
    "opus-4.8": "anthropic/claude-opus-4.8",
}

PROMPT = """당신은 한국어 표현 평가 심판입니다. 문제와 채점 기준을 참고하여 모델 응답을 채점하시오.

[과제 유형] {task}
[문제]
{problem}
[모범 답안과 허용 기준]
{reference}
[채점 대상 응답]
{response}

채점 척도:
- 2점: 요구를 충족하는 적절하고 자연스러운 한국어 표현
- 1점: 핵심은 맞지만 일부 오류나 부자연스러움이 있음
- 0점: 요구 미충족, 경어법/표현 오류, 관용구 오용, 또는 무관한 응답

JSON 한 줄로만 답하시오: {{"score": 0, "reason": "한 문장 근거"}}"""

SCORE_RE = re.compile(r'"score"\s*:\s*([012])')


def load_probe_items():
    items = {}
    for l in open(ROOT / "probeset/honorific_100.jsonl", encoding="utf-8"):
        it = json.loads(l)
        items[it["uid"]] = {
            "task": "경어법 변환/교정",
            "problem": f"상황: {it['situation']}\n요구: {it['target']}\n원문: {it['source']}",
            "reference": f"모범 답안: {it['reference']}\n허용 기준: {it['notes'] or '모범 답안과 동등한 표현 허용'}",
        }
    for l in open(ROOT / "probeset/idiom_100.jsonl", encoding="utf-8"):
        it = json.loads(l)
        items[it["uid"]] = {
            "task": "상황에 맞는 속담/관용구 사용",
            "problem": f"상황: {it['situation']}\n요구: 속담이나 관용구를 사용한 자연스러운 한 문장",
            "reference": (f"허용 표현 예: {', '.join(it['reference_idioms'])}\n"
                          f"비고: {it['notes'] or '같은 의미의 다른 관용 표현도 옳게 쓰였다면 인정'}"),
        }
    return items


def call_judge(client, judge_id, item, resp_content, uid, model):
    prompt = PROMPT.format(task=item["task"], problem=item["problem"],
                           reference=item["reference"], response=resp_content)
    last = None
    for attempt in range(5):
        try:
            r = client.chat.completions.create(
                model=judge_id,
                messages=[{"role": "user", "content": prompt}],
                temperature=0, max_tokens=4096)
            content = r.choices[0].message.content or ""
            m = SCORE_RE.search(content)
            u = r.usage
            return {"uid": uid, "model": model,
                    "score": int(m.group(1)) if m else None,
                    "raw": content[:500],
                    "in_tok": u.prompt_tokens if u else None,
                    "out_tok": u.completion_tokens if u else None}
        except Exception as e:
            last = e
            time.sleep(2 ** attempt)
    return {"uid": uid, "model": model, "score": None, "error": str(last)[:300]}


def main():
    items = load_probe_items()
    key = os.environ.get("OPENROUTER_API_KEY") or os.environ["OPENAI_API_KEY"]
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=key,
                    timeout=300)
    out_dir = ROOT / "results/probe_judge"
    out_dir.mkdir(parents=True, exist_ok=True)

    for judge, judge_id in JUDGES.items():
        for model in MODELS:
            gen_path = ROOT / f"results/probe_gen/{model}.jsonl"
            if not gen_path.exists():
                continue
            responses = {}
            for l in open(gen_path, encoding="utf-8"):
                r = json.loads(l)
                if "error" not in r:
                    responses[r["uid"]] = r["content"]
            path = out_dir / f"{judge}__{model}.jsonl"
            done = set()
            if path.exists():
                done = {json.loads(l)["uid"] for l in open(path, encoding="utf-8")}
            todo = [(u, c) for u, c in responses.items()
                    if u not in done and u in items]
            print(f"[{judge} x {model}] todo={len(todo)}")
            lock = threading.Lock()
            with open(path, "a", encoding="utf-8") as f, \
                 ThreadPoolExecutor(max_workers=8) as ex:
                futs = [ex.submit(call_judge, client, judge_id, items[u], c, u,
                                  model) for u, c in todo]
                for fut in as_completed(futs):
                    with lock:
                        f.write(json.dumps(fut.result(), ensure_ascii=False)
                                + "\n")
                        f.flush()


if __name__ == "__main__":
    main()
