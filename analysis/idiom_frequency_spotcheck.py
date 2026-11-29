"""빈도 계수의 문자열 매칭 정밀도 점검: 4음절 stem(오매칭 위험이 가장 큰 것)별로 나무위키 앞부분 문서에서
용례 문맥을 최대 3개 수집해 사람이 확인할 수 있게 저장한다. 산출: analysis/idiom_frequency_spotcheck.txt"""
import json, re, sys
from pathlib import Path
import os
import pyarrow.parquet as pq
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
from idiom_frequency_count import build_patterns
items, pats, _, single = build_patterns()
short = [st for st in pats if len(st) <= 5]
ctx = {st: [] for st in short}
pf = pq.ParquetFile(Path(os.environ.get("KLLM_CORPORA", ROOT / "corpora")) / "namuwiki_20210301.parquet")
col = "text" if "text" in pf.schema.names else pf.schema.names[-1]
n = 0
for b in pf.iter_batches(batch_size=2000, columns=[col]):
    for t in b.column(col).to_pylist():
        if not t: continue
        n += 1
        u = re.sub(r"\s+", "", t)
        for st in short:
            if len(ctx[st]) < 3:
                if st in single:
                    m = re.search(r"(?<![가-힣])" + re.escape(st), t)
                    if m:
                        i = m.start(); ctx[st].append(re.sub(r"\s+", " ", t[max(0, i-25):i+len(st)+25]))
                else:
                    i = u.find(st)
                    if i >= 0:
                        ctx[st].append(u[max(0, i-25):i+len(st)+25])
    if n >= 300000 or all(len(v) >= 3 for v in ctx.values()): break
out = []
for st in short:
    refs = ", ".join(f"{u}:{r}" for u, r in pats[st])
    out.append(f"[{st}] <- {refs}")
    for c in ctx[st]: out.append(f"    … {c} …")
    if not ctx[st]: out.append("    (no match in first %d docs)" % n)
Path(ROOT / "analysis/idiom_frequency_spotcheck.txt").write_text("\n".join(out), encoding="utf-8")
print(f"scanned {n:,} docs; short stems {len(short)}; with contexts {sum(1 for v in ctx.values() if v)}")
print("\n".join(out[:60]))
