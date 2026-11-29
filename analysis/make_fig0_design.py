"""연구 설계 개관도 (Figure 1) 재생성: 6 엔드포인트 → 3축 → 채점(글로벌 4 + 국산 2 판정자) → 인간 검증 3단계 + 문항 검토 → 추론.
산출: paper/figures/fig0_design.pdf/.png (단일 칼럼 폭 기준)"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


import textwrap
FIG_W_IN = 3.4
fig, ax = plt.subplots(figsize=(FIG_W_IN, 4.4), dpi=300)
ax.set_xlim(0, 100); ax.set_ylim(0, 172); ax.axis("off")
F = dict(family="DejaVu Sans")
PT_PER_UNIT = FIG_W_IN * 72 / 100.0
TS, LS, LH = 5.6, 4.5, 3.3   # title pt, line pt, line spacing (units)

def wrap(lines, w_units, fs):
    maxc = int((w_units - 4.0) * PT_PER_UNIT / (0.70 * fs))
    out = []
    for l in lines:
        out.extend(textwrap.wrap(l, maxc, subsequent_indent="  ") or [""])
    return out

def box(x, y_top, w, title, lines, fc="#f4f4f4", ec="#444444"):
    lines = wrap(lines, w, LS)
    h = 4.4 + LH * len(lines) + 1.2
    y = y_top - h
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=fc, ec=ec, lw=0.7))
    ax.text(x + 1.5, y_top - 1.4, title, fontsize=TS, weight="bold", va="top", ha="left", **F)
    for i, l in enumerate(lines):
        ax.text(x + 1.5, y_top - 5.0 - i * LH, l, fontsize=LS, va="top", ha="left", **F)
    return y

def arrow(x, y1, y2):
    ax.add_patch(FancyArrowPatch((x, y1), (x, y2), arrowstyle="-|>", mutation_scale=6, lw=0.7, color="#444444"))

y = 171
b = box(3, y, 94, "Six commercial endpoints (July 23-25, 2026)",
        ["Identical requests to Korean-developed K-EXAONE, HCX-007, Solar Pro 3 and global Kimi K3, Gemini 3.6 Flash, Gemini 3.5 Flash-Lite (price control)"])
arrow(50, b, b - 3); y = b - 3.5
b1 = box(3, y, 30, "Knowledge", ["14,658 MCQ items", "KMMLU, HAE-RAE, CLIcK, KoBEST", "Korea / general axes, labelings v1-v4"], fc="#e8eef7")
b2 = box(35, y, 30, "Robustness", ["3 prompt templates (1,000 items)", "reasoning on/off as served (2,000 items)"], fc="#e8eef7")
b3 = box(67, y, 30, "Pragmatics", ["300 new items: honorifics 100, culture MCQ 100, idioms 100", "corpus-frequency strata"], fc="#e8eef7")
b = min(b1, b2, b3)
for xx in (18, 50, 82): arrow(xx, b, b - 3)
y = b - 3.5
c1 = box(3, y, 46, "Accuracy inference", ["McNemar on 15 pairs; Wilson CIs", "cluster bootstrap (68 clusters)", "axis interaction on pp and log-odds scales"], fc="#fbf3e6")
c2 = box(51, y, 46, "LLM judges (0-2 with rationale)", ["primary GPT-5.6-sol, Opus 5", "auxiliary GPT-5.2, Opus 4.8", "Korean-developed sensitivity: HCX-007, K-EXAONE 2.0 (relative self-preference index)"], fc="#fbf3e6")
b = min(c1, c2); arrow(74, c2, b - 3); y = b - 3.5
d = box(3, y, 94, "Human validation (external specialists, blind to endpoint)",
        ["Stage 1: single author, n=50, before and after rubric adjudication",
         "Stage 2: three specialists, n=180 (30 per endpoint)",
         "Stage 3: two specialists, 600 idiom responses in item-paired blocks of 6; failure types coded from raw responses",
         "Item review: two specialists, all 300 items, blind to outputs"], fc="#eaf3ea")
arrow(50, d, d - 3); y = d - 3.5
e = box(3, y, 94, "Agreement and offsets",
        ["QWK, Krippendorff alpha; expert minus judge offset by endpoint with permutation tests (stratified by judge score; within item blocks)",
         "group-level and within-group claims separated; within-group orderings exploratory unless human-validated"], fc="#eaf3ea")
arrow(50, e, e - 3); y = e - 3.5
f = box(3, y, 94, "Outputs", ["RQ1 endpoint comparisons; RQ2 scale-sensitive interaction; RQ3 usage under judges and raters",
                              "reproduction package: requests, responses, judge outputs, rater protocols"], fc="#f4f4f4")
ax.set_ylim(f - 1, 172)
fig.savefig("paper/figures/fig0_design.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig("paper/figures/fig0_design.png", bbox_inches="tight", pad_inches=0.02)
print("fig0 regenerated; bottom y =", round(f, 1))
