"""벤치마크 4종을 통일 포맷 JSONL로 변환.

출력: data/items_main.jsonl (메인 실행용: KMMLU 층화샘플 + 나머지 전체)
      data/items_kmmlu_full.jsonl (KMMLU 전체, 필요시 확장용)
      data/kmmlu_sample_ids.txt (샘플링된 문항 uid 목록, 논문 부록용)

통일 레코드: {uid, benchmark, category, question, choices, gold}
  - question: 선택지를 제외한 문제 본문 (HAE-RAE는 선택지 포함 원문)
  - choices: ["...", ...] 또는 null (HAE-RAE처럼 본문에 선택지가 포함된 경우)
  - gold: 정답 레터 "A"~"E"
"""
import json
import random
from pathlib import Path

from datasets import get_dataset_config_names, load_dataset

DATA = Path(__file__).parent / "data"
DATA.mkdir(exist_ok=True)

LETTERS = "ABCDE"
SEED = 42
KMMLU_PER_CATEGORY = 100


def kmmlu_items():
    items = []
    for cfg in get_dataset_config_names("HAERAE-HUB/KMMLU"):
        ds = load_dataset("HAERAE-HUB/KMMLU", cfg, split="test")
        for i, ex in enumerate(ds):
            items.append({
                "uid": f"kmmlu/{cfg}/{i}",
                "benchmark": "kmmlu",
                "category": cfg,
                "question": ex["question"],
                "choices": [ex["A"], ex["B"], ex["C"], ex["D"]],
                "gold": LETTERS[ex["answer"] - 1],
            })
    return items


# 생성형(비객관식) 태스크: 가사/속담 복원. MCQ 파이프라인에서 제외.
HAERAE_SKIP = {"lyrics_denoising", "proverbs_denoising"}


def haerae_items():
    items = []
    for cfg in get_dataset_config_names("HAERAE-HUB/HAE_RAE_BENCH_1.1"):
        if cfg in HAERAE_SKIP:
            continue
        ds = load_dataset("HAERAE-HUB/HAE_RAE_BENCH_1.1", cfg, split="test")
        for i, ex in enumerate(ds):
            items.append({
                "uid": f"haerae/{cfg}/{i}",
                "benchmark": "haerae",
                "category": cfg,
                "question": ex["query"],  # 선택지 포함 원문
                "choices": None,
                "gold": ex["answer"].strip("()"),
            })
    return items


def click_items():
    ds = load_dataset("EunsuKim/CLIcK", split="train")
    items = []
    seen_ids = {}
    for ex in ds:
        gold_idx = ex["choices"].index(ex["answer"])
        q = (ex["paragraph"] + "\n" if ex["paragraph"] else "") + ex["question"]
        source = ex["id"].split("_")[0]  # KIIP, CSAT, Kedu, PSE, PSAT, KHB, TK
        # CLIcK 원본에 id 충돌 8쌍 존재 (같은 id, 다른 문항) - 발생 순번으로 구분
        n = seen_ids.get(ex["id"], 0) + 1
        seen_ids[ex["id"]] = n
        uid = f"click/{ex['id']}" if n == 1 else f"click/{ex['id']}__{n}"
        items.append({
            "uid": uid,
            "benchmark": "click",
            "category": source,
            "question": q,
            "choices": ex["choices"],
            "gold": LETTERS[gold_idx],
        })
    return items


def kobest_items():
    items = []

    def add(cfg, i, question, choices, gold_idx):
        items.append({
            "uid": f"kobest/{cfg}/{i}",
            "benchmark": "kobest",
            "category": cfg,
            "question": question,
            "choices": choices,
            "gold": LETTERS[gold_idx],
        })

    for i, ex in enumerate(load_dataset("skt/kobest_v1", "boolq", split="test")):
        q = f"{ex['paragraph']}\n\n질문: {ex['question']}"
        add("boolq", i, q, ["예", "아니오"], 0 if ex["label"] == 1 else 1)

    for i, ex in enumerate(load_dataset("skt/kobest_v1", "copa", split="test")):
        q = f"전제: {ex['premise']}\n위 전제의 {ex['question']}로 더 알맞은 것은?"
        add("copa", i, q, [ex["alternative_1"], ex["alternative_2"]], ex["label"])

    for i, ex in enumerate(load_dataset("skt/kobest_v1", "hellaswag", split="test")):
        q = f"{ex['context']}\n\n위 글에 이어질 내용으로 가장 자연스러운 것은?"
        endings = [ex[f"ending_{k}"] for k in range(1, 5)]
        add("hellaswag", i, q, endings, ex["label"])

    for i, ex in enumerate(load_dataset("skt/kobest_v1", "sentineg", split="test")):
        q = f"다음 문장의 감정은 긍정인가 부정인가?\n문장: {ex['sentence']}"
        add("sentineg", i, q, ["긍정", "부정"], 0 if ex["label"] == 1 else 1)

    for i, ex in enumerate(load_dataset("skt/kobest_v1", "wic", split="test")):
        q = (f"문장1: {ex['context_1']}\n문장2: {ex['context_2']}\n"
             f"두 문장에서 [{ex['word']}]는 같은 의미로 쓰였는가?")
        add("wic", i, q, ["예", "아니오"], 0 if ex["label"] == 1 else 1)

    return items


def main():
    kmmlu = kmmlu_items()
    haerae = haerae_items()
    click = click_items()
    kobest = kobest_items()

    # KMMLU 층화 샘플링: 카테고리당 100문항, seed 고정
    rng = random.Random(SEED)
    by_cat = {}
    for it in kmmlu:
        by_cat.setdefault(it["category"], []).append(it)
    kmmlu_sample = []
    for cat in sorted(by_cat):
        pool = by_cat[cat]
        n = min(KMMLU_PER_CATEGORY, len(pool))
        kmmlu_sample.extend(rng.sample(pool, n))

    def dump(path, items):
        with open(path, "w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")

    main_items = kmmlu_sample + haerae + click + kobest
    bad = [it for it in main_items if it["gold"] not in set(LETTERS)]
    assert not bad, f"gold가 A-E가 아닌 문항 {len(bad)}건: {bad[0]['uid']}"
    dump(DATA / "items_main.jsonl", main_items)
    dump(DATA / "items_kmmlu_full.jsonl", kmmlu)
    (DATA / "kmmlu_sample_ids.txt").write_text(
        "\n".join(it["uid"] for it in kmmlu_sample), encoding="utf-8")

    print(f"KMMLU full: {len(kmmlu)} | sampled: {len(kmmlu_sample)}")
    print(f"HAE-RAE: {len(haerae)} | CLIcK: {len(click)} | KoBEST: {len(kobest)}")
    print(f"items_main.jsonl: {len(main_items)}")


if __name__ == "__main__":
    main()
