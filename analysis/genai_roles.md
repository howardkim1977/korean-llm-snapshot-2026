# Generative AI Roles per Artifact (disclosure supplement)

Tool: Anthropic Claude, accessed via Claude Code: model `claude-fable-5`
(July 2026, original study), `claude-fable-5-1` (September 2026, additional
analyses and human-study materials), and `claude-fable-5-2` (November 2026,
manuscript preparation, stability and agreement analyses). Human authors
specified all designs, reviewed all outputs, and made all decisions.

| Artifact | Assistant role | Human role |
|---|---|---|
| Evaluation pipeline (prepare_data.py, run_eval.py, probe_eval.py, judge.py, analysis/*) | Drafted all code from author-specified requirements | Specified design; reviewed outputs; audited statistics against raw data |
| Probe set (300 items) | Drafted items on author-approved task grids (task types, subtype quotas, listener/speech-act grid, domains) | Approved design; full item-by-item review; 18-case adjudication; final gold/reference decisions |
| Judge prompt and rubric | Drafted | Reviewed and approved |
| Human validation | None (blind author scoring) | Scored 50 items blind; adjudicated 18 disagreements |
| Manuscript text | Drafted sections from author-approved outlines and verified statistics | Directed framing and claims; revised; approved |
| Statistics | Implemented computations | Chose methods; verified against raw logs |
| Additional analyses (judge_kr.py; analysis/kr_judge_sensitivity.py, did_scale_sensitivity.py, idiom_frequency_*.py; analysis/expert_eval/expert_judge_offset.py; analysis/expert_eval_r2/build_kits.py, validate_returns.py, analyze.py, item_review_ac.py; analysis/retest_stability.py) | Drafted code from author-specified analysis plans; PROTOCOL_v2.md drafted from author decisions | Specified plans and reporting rules before data return; reviewed and verified outputs against raw sheets and logs |
| Rater kits and instructions (analysis/expert_eval_r2/kits) | Drafted sheets and instruction text from the fixed protocol | Approved, dispatched, and coordinated with the external raters |
| Independent human ratings (stage 2, stage 3, item review) | None | External Korean-language specialists rated blind; authors did not rate |
| Later manuscript versions and the supplementary document | Drafted from author decisions and verified statistics | Directed framing and claim scope; revised; approved |

Representative drafting instructions (Korean, abridged):
- Probe items: "경어법 변환 100문항을 청자 관계 x 화행 격자에 따라 작성하되,
  각 문항에 상황/요구 말단계/원문/모범답안/필수 변환 노트를 포함하라.
  압존법 5문항과 사물 존대 교정 15문항을 포함하라."
- Judge prompt: "0-2점 척도와 한 문장 근거를 요구하는 한국어 심판 프롬프트를
  작성하라. 허용 표현 목록은 비망라적임을 명시하라."

The full working transcript is retained by the authors and available to the
editors on request.
