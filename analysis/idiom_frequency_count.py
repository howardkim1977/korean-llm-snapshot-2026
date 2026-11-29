"""관용구 문항의 독립 말뭉치 빈도 (ETRI Major Revision R2-2 대응, 2026-09-06).

말뭉치: (a) 한국어 위키백과 2023-11 (HF wikimedia/wikipedia, 20231101.ko, parquet 3개)
        (b) 나무위키 2021-03-01 덤프 (HF heegyu/namuwiki parquet)
[2026-09-07 수정] 공백 없는 단일 표현(사자성어 등)은 원문에서 앞에 한글이 없는 위치만 인정(공백 제거로 생기는 교차 어절 오매칭 배제).
방법: 문서 텍스트에서 공백을 제거한 뒤, 각 허용 표현의 "어간"(마지막 어절의 끝 음절을 뗀 공백 제거 문자열,
      4자 미만이면 전체 표현, 그래도 4자 미만이면 제외; "(부적합)" 표시 표현 제외)이 포함된 문서 수를 센다.
      문항 빈도 = 허용 표현 중 최대 문서 수(max), 합계(sum)도 기록.
산출: analysis/idiom_frequency_counts.json
실행: python3 analysis/idiom_frequency_count.py   (시스템 python3: pyarrow 필요)
"""
import json
import re
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import os
import pyarrow.parquet as pq

ROOT = Path(__file__).parent.parent
# 말뭉치 위치: 환경변수 KLLM_CORPORA (기본값: 프로젝트 루트의 corpora/). 말뭉치 자체는 패키지에 포함하지 않는다.
CORP = Path(os.environ.get("KLLM_CORPORA", ROOT / "corpora"))
CORPORA = {
    "kowiki_2023-11": sorted((CORP / "kowiki_20231101").glob("*.parquet")),
    "namuwiki_2021-03": [CORP / "namuwiki_20210301.parquet"],
}


def stem(idiom):
    raw = re.sub(r"\([^)]*\)", "", idiom)          # 괄호 주석 제거
    w = re.sub(r"[^가-힣\s]", "", raw).split()
    if not w:
        return None
    if len(w) == 1:
        st = w[0]
    else:
        last = w[-1]
        st = "".join(w[:-1]) + (last[:-1] if len(last) >= 2 else last)
    if len(st) < 4:
        st = "".join(w)
    return st if len(st) >= 4 else None


def build_patterns():
    items = [json.loads(l) for l in open(ROOT / "probeset/idiom_100.jsonl", encoding="utf-8")]
    pats = {}   # stem -> list of (uid, idiom)
    excluded = []
    single = set()
    for it in items:
        for ref in it["reference_idioms"]:
            if "부적합" in ref:
                excluded.append((it["uid"], ref, "marked inappropriate"))
                continue
            st = stem(ref)
            if st is None:
                excluded.append((it["uid"], ref, "too short"))
                continue
            pats.setdefault(st, []).append((it["uid"], ref))
            if len(re.sub(r"\([^)]*\)", "", ref).split()) == 1:
                single.add(st)
    return items, pats, excluded, single


PATS = None
SINGLE = None


def _init(pats, single):
    global PATS, SINGLE
    PATS = list(pats)
    SINGLE = set(single)


SINGLE_RE = None  # 공백 없는 표현(사자성어 등): 원문에서 앞에 한글 음절이 오지 않는 위치만 인정 (예: "일부 전자전"의 "부전자전" 배제)


def _count_batch(texts):
    global SINGLE_RE
    if SINGLE_RE is None:
        SINGLE_RE = {st: re.compile(r"(?<![가-힣])" + re.escape(st)) for st in PATS if st in SINGLE}
    doc = Counter()
    occ = Counter()
    for t in texts:
        if not t:
            continue
        u = re.sub(r"\s+", "", t)
        for st in PATS:
            if st in SINGLE_RE:
                c = len(SINGLE_RE[st].findall(t))      # 원문(공백 유지)에서 경계 검사
            else:
                c = u.count(st)                         # 다어절 표현은 공백 제거 후 부분 문자열
            if c:
                doc[st] += 1
                occ[st] += c
    return doc, occ, len(texts)


def main():
    items, pats, excluded, single = build_patterns()
    print(f"patterns {len(pats)} from {sum(len(v) for v in pats.values())} refs; excluded {len(excluded)}; single-word (boundary-checked) {len(single)}", flush=True)
    out = {"corpora": {}, "excluded_refs": excluded, "patterns": {st: v for st, v in pats.items()},
           "single_word_boundary_checked": sorted(single),
           "matching": "multi-word: substring on whitespace-stripped text; single-word: regex on original text with no preceding Hangul syllable"}
    for cname, files in CORPORA.items():
        files = [f for f in files if f.exists()]
        if not files:
            print(f"[{cname}] no files", flush=True)
            continue
        doc, occ, n_docs = Counter(), Counter(), 0
        with Pool(8, initializer=_init, initargs=(pats, single)) as pool:
            for f in files:
                pf = pq.ParquetFile(f)
                col = "text" if "text" in pf.schema.names else pf.schema.names[-1]
                batches = (b.column(col).to_pylist() for b in pf.iter_batches(batch_size=2000, columns=[col]))
                for d, o, n in pool.imap_unordered(_count_batch, batches, chunksize=1):
                    doc.update(d)
                    occ.update(o)
                    n_docs += n
                print(f"[{cname}] {f.name}: docs so far {n_docs:,}", flush=True)
        out["corpora"][cname] = {"n_docs": n_docs, "doc_count": dict(doc), "occurrence_count": dict(occ),
                                 "text_column": col}
    # 문항 단위 집계
    per_item = {}
    for it in items:
        row = {}
        for cname in out["corpora"]:
            dc = out["corpora"][cname]["doc_count"]
            vals = [dc.get(st, 0) for st, refs in pats.items() if any(u == it["uid"] for u, _ in refs)]
            row[cname] = {"max": max(vals) if vals else 0, "sum": sum(vals), "n_refs": len(vals)}
        per_item[it["uid"]] = row
    out["per_item"] = per_item
    json.dump(out, open(ROOT / "analysis/idiom_frequency_counts.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("저장: analysis/idiom_frequency_counts.json", flush=True)


if __name__ == "__main__":
    main()
