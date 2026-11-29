"""ETRI Major Revision 2차 전문가 키트 생성 (2026-09-06).

키트 1 (문항 검토, 검토자 F/G): 프로브 300문항 자체의 자연성/명료성/허용답 타당성/모호성 검토(정답 표현의 다양성은 결함이 아님).
    모델 응답과 성능 결과는 보여주지 않는다. (R2-2 대응)
키트 2 (대응 채점 + 실패 유형, 평가자 D/E): 관용구 100문항 x 6 엔드포인트 = 600응답을 문항 블록 단위로
    제시(블록 내 응답 순서 무작위, 엔드포인트 비공개). 0-2 채점 + 0/1점 응답에 실패 유형 코드. (R2-3, R2-5, R1 2-4 대응)

산출: kits/kit1_item_review/, kits/kit2_paired_idiom/ (xlsx + csv + 안내문), keys/ (배포 금지)
실행: python3 analysis/expert_eval_r2/build_kits.py
"""
import csv
import json
import random
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

HERE = Path(__file__).parent
ROOT = HERE.parent.parent
MODELS = ["k-exaone", "solar-pro-3", "hyperclova-x", "kimi-k3", "gemini-3.6-flash", "gemini-3.5-flash-lite"]
SEEDS = {"D": 9001, "E": 9002, "F": 9003, "G": 9004}
FAIL_CODES = ["N", "F", "C", "M", "O", "U"]
FAIL_LABELS = {"N": "관용구/속담 미사용(풀어 씀)", "F": "존재하지 않는 표현", "C": "실재 표현의 변형/오기",
               "M": "실재 표현의 맥락 오용", "O": "기타(무관/불완전/절단 등)",
               "U": "실재 여부 불확실(지역/세대/희귀 표현 가능성)"}


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def write_xlsx(path, header, rows, validations, widths, wrap_cols):
    wb = Workbook()
    ws = wb.active
    ws.title = "sheet"
    ws.append(header)
    for c in ws[1]:
        c.font = Font(bold=True)
        c.fill = PatternFill("solid", fgColor="DDDDDD")
    for r in rows:
        ws.append(r)
    for col, w in widths.items():
        ws.column_dimensions[col].width = w
    for row in ws.iter_rows(min_row=2):
        for c in row:
            if c.column_letter in wrap_cols:
                c.alignment = Alignment(wrap_text=True, vertical="top")
    for col, allowed in validations.items():
        dv = DataValidation(type="list", formula1='"' + ",".join(allowed) + '"', allow_blank=True,
                            showErrorMessage=True, errorTitle="입력 오류", error=f"{'/'.join(allowed)} 중 하나만 입력")
        ws.add_data_validation(dv)
        dv.add(f"{col}2:{col}{len(rows) + 1}")
    ws.freeze_panes = "A2"
    wb.save(path)


def write_csv(path, header, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# ---------------- 키트 2: 관용구 대응 채점 ----------------
def build_kit2():
    out = HERE / "kits/kit2_paired_idiom"
    out.mkdir(parents=True, exist_ok=True)
    items = {it["uid"]: it for it in load_jsonl(ROOT / "probeset/idiom_100.jsonl")}
    resp = {m: {r["uid"]: r["content"] for r in load_jsonl(ROOT / f"results/probe_gen/{m}.jsonl")
                if r["uid"].startswith("idm") and "error" not in r} for m in MODELS}
    uids = sorted(items)
    header = ["sample_id", "block", "slot", "situation", "reference(예시일 뿐, 목록 밖 실재 표현 인정)",
              "response", "score(0-2)", "score_unsure(판정 곤란이면 Y)", "failure_type(0/1점일 때: N/F/C/M/O/U)",
              "dict_check(F/C/U일 때 사전 확인: 있음/없음/미확인)", "note(선택)"]
    keys = {}
    for rater in ("D", "E"):
        rng = random.Random(SEEDS[rater])
        order = uids[:]
        rng.shuffle(order)
        rows, key = [], {}
        n = 0
        for b, u in enumerate(order, 1):
            ms = MODELS[:]
            rng.shuffle(ms)
            it = items[u]
            ref = "허용 표현 예시(비망라): " + ", ".join(it["reference_idioms"]) + \
                  (f" / 비고: {it['notes']}" if it["notes"] else "")
            for slot, m in enumerate(ms, 1):
                n += 1
                sid = f"{rater}{n:03d}"
                rows.append([sid, b, slot, it["situation"], ref, resp[m][u], "", "", "", "", ""])
                key[sid] = {"uid": u, "model": m, "block": b, "slot": slot}
        keys[rater] = key
        write_xlsx(out / f"rater_{rater}.xlsx", header, rows,
                   {"G": ["0", "1", "2"], "H": ["Y"], "I": FAIL_CODES, "J": ["있음", "없음", "미확인"]},
                   {"A": 9, "B": 6, "C": 5, "D": 40, "E": 45, "F": 50, "G": 10, "H": 12, "I": 16, "J": 16, "K": 24}, {"D", "E", "F"})
        write_csv(out / f"rater_{rater}.csv", header, rows)
        print(f"kit2 rater_{rater}: {len(rows)} rows, {len(order)} blocks")
    json.dump(keys, open(HERE / "keys/kit2_key.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


# ---------------- 키트 1: 문항 검토 ----------------
def build_kit1():
    out = HERE / "kits/kit1_item_review"
    out.mkdir(parents=True, exist_ok=True)
    hon = load_jsonl(ROOT / "probeset/honorific_100.jsonl")
    idm = load_jsonl(ROOT / "probeset/idiom_100.jsonl")
    cul = load_jsonl(ROOT / "probeset/culture_100.jsonl")
    header = ["item_id", "task", "문항(상황/요구/원문 또는 문두)", "선택지(문화 문항만)",
              "모범 답안/허용 표현/정답과 근거", "제작 비고",
              "자연성(1-3)", "명료성(1-3)", "허용답/정답 타당성(1-3)", "모호성 없음(1-3)", "제외 권고(Y/N)", "의견(선택)"]

    def hon_row(it):
        return [it["uid"], "경어법", f"상황: {it['situation']} / 요구: {it['target']} / 원문: {it['source']}", "",
                f"모범: {it['reference']}", it["notes"] or ""]

    def idm_row(it):
        return [it["uid"], "관용구", f"상황: {it['situation']} / 요구: 속담이나 관용구를 사용한 자연스러운 한 문장", "",
                "허용 표현 예시(비망라): " + ", ".join(it["reference_idioms"]), it["notes"] or ""]

    def cul_row(it):
        ch = " / ".join(f"{'ABCD'[i]}. {c}" for i, c in enumerate(it["choices"]))
        return [it["uid"], f"문화({it['category']})", it["question"], ch,
                f"정답: {it['gold']} / 근거: {it['rationale']}", ""]

    for rev in ("F", "G"):
        rng = random.Random(SEEDS[rev])
        rows = []
        for group, fn in ((hon, hon_row), (idm, idm_row), (cul, cul_row)):
            g = group[:]
            rng.shuffle(g)
            rows.extend(fn(it) + ["", "", "", "", "", ""] for it in g)
        write_xlsx(out / f"reviewer_{rev}.xlsx", header, rows,
                   {"G": ["1", "2", "3"], "H": ["1", "2", "3"], "I": ["1", "2", "3"], "J": ["1", "2", "3"], "K": ["Y", "N"]},
                   {"A": 9, "B": 10, "C": 48, "D": 40, "E": 42, "F": 24, "G": 9, "H": 9, "I": 12, "J": 11, "K": 9, "L": 28},
                   {"C", "D", "E", "F"})
        write_csv(out / f"reviewer_{rev}.csv", header, rows)
        print(f"kit1 reviewer_{rev}: {len(rows)} rows")


if __name__ == "__main__":
    build_kit2()
    build_kit1()
