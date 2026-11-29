"""반환 시트 사전 검증 (분석 전). 사용: python3 validate_returns.py returned/clean/rater_D.xlsx [...]
검사: 누락 점수, 허용값 위반, 0/1점인데 유형 누락, 2점인데 유형 입력, F/C/U인데 dict_check 누락, 키와 sample_id 대조,
     키트 1은 네 항목과 제외 권고 누락. 문제 없으면 analyze.py를 바로 돌릴 수 있다."""
import csv, json, sys
from pathlib import Path
HERE = Path(__file__).parent
KEY = json.load(open(HERE / "keys/kit2_key.json", encoding="utf-8"))

def read(path):
    path = Path(path)
    if path.suffix.lower() == ".xlsx":
        from openpyxl import load_workbook
        ws = load_workbook(path, read_only=True).active
        rows = list(ws.iter_rows(values_only=True)); h = [str(x) for x in rows[0]]
        return [dict(zip(h, ["" if v is None else str(v).strip() for v in r])) for r in rows[1:] if any(r)]
    return [dict((k, (v or "").strip()) for k, v in r.items()) for r in csv.DictReader(open(path, encoding="utf-8-sig"))]

def col(row, prefix):
    for k, v in row.items():
        if k and k.startswith(prefix): return v
    return None

def check_kit2(rows, name):
    probs = []
    key = KEY.get(name)
    ids = {r["sample_id"] for r in rows}
    if key and set(key) != ids:
        probs.append(f"sample_id 불일치: 키 {len(key)} vs 시트 {len(ids)} (누락 {len(set(key)-ids)}, 초과 {len(ids-set(key))})")
    for r in rows:
        sid = r["sample_id"]; s = col(r, "score("); u = (col(r, "score_unsure") or "").upper()
        f = (col(r, "failure_type") or "").upper(); d = col(r, "dict_check") or ""
        if s not in ("0", "1", "2", "0.0", "1.0", "2.0"): probs.append(f"{sid}: 점수 누락/위반 '{s}'")
        elif s[0] in "01" and f not in ("N", "F", "C", "M", "O", "U"): probs.append(f"{sid}: 0/1점인데 유형 '{f}'")
        elif s[0] == "2" and f: probs.append(f"{sid}: 2점인데 유형 '{f}' 입력")
        if f in ("F", "C", "U") and d not in ("있음", "없음", "미확인"): probs.append(f"{sid}: {f}인데 dict_check '{d}'")
        if u and u != "Y": probs.append(f"{sid}: score_unsure '{u}' (Y만 허용)")
    return probs

def check_kit1(rows):
    probs = []
    for r in rows:
        iid = r["item_id"]
        for c in ("자연성", "명료성", "허용답", "모호성"):
            v = col(r, c) if col(r, c) is not None else col(r, "단일해석성")   # 구 열 이름 호환
            if v not in ("1", "2", "3", "1.0", "2.0", "3.0"): probs.append(f"{iid}: {c} '{v}'")
        ex = (col(r, "제외") or "").upper()
        if ex not in ("Y", "N"): probs.append(f"{iid}: 제외 권고 '{ex}'")
    return probs

for path in sys.argv[1:]:
    rows = read(path); name = Path(path).stem.split("_")[-1][:1].upper()
    probs = check_kit2(rows, name) if "rater" in Path(path).stem else check_kit1(rows)
    print(f"== {Path(path).name}: 행 {len(rows)}, 문제 {len(probs)}")
    for p in probs[:40]: print("   ", p)
    if len(probs) > 40: print(f"    ... 외 {len(probs)-40}건")
