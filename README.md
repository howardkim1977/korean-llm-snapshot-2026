# Reproduction Package, public release 2026-11-29

Reproduction package for the manuscript
"Six commercial LLM endpoints on Korean knowledge, robustness, and
pragmatics: a July 2026 API snapshot of three Korean-developed and three
global models" (earlier title: "Korean-developed versus global commercial
LLMs across knowledge, robustness, and pragmatics: a July 2026 API
snapshot").
Licenses: code MIT (LICENSE); probe set CC BY 4.0 (LICENSE-PROBESET.md).
Benchmark item text is not redistributed here; see THIRD_PARTY_NOTICES.md and
run prepare_data.py to rebuild data/items_main.jsonl before the analyses.
Integrity: MANIFEST.sha256 lists a SHA-256 checksum for every file.

## Added in November 2026

- supplement/supplementary_document.pdf: supplementary document (S1-S11:
  example items, judge prompt, benchmark conversion, failure typology,
  additional tables and figures, frequency proxy, agreement by stage,
  stage-3 and item-review details).
- analysis/retest_stability.py/.json: answer-level agreement between the
  200-item pilot run and the main run for five endpoints (test-retest).
- analysis/expert_eval_r2/item_review_ac.py/.json: Gwet AC1/AC2 agreement
  for the independent item review.

## What was added in September 2026

All files of the original package are retained with identical checksums,
except analysis/genai_roles.md (extended) and this README. Added:

- judge_kr.py; results/probe_judge/hcx-007__*.jsonl, k-exaone-2.0__*.jsonl:
  re-scoring of all 1,200 generative probe responses by two Korean-developed
  judges (HCX-007 via CLOVA Studio; K-EXAONE 2.0, slug
  LGAI-EXAONE/K-EXAONE-2.0-750B-A37B via FriendliAI, the same-family successor
  of the evaluated K-EXAONE 236B, whose serverless endpoint had been retired
  by 2026-09-06). Same prompt, rubric, and 0-2 scale as judge.py.
- analysis/kr_judge_sensitivity.py/.json: judge-origin sensitivity
  (per-judge means, ranks, group gaps with item-paired bootstrap,
  self-preference index, composite excluding the own-family judge).
- analysis/did_scale_sensitivity.py/.json: axis interaction (DiD) on the
  probability and log-odds scales with the same 68-cluster bootstrap.
- analysis/expert_eval/expert_judge_offset.py/.json: expert-minus-judge
  offsets by endpoint (stage-2 sample), permutation tests, residual offsets,
  prompt-cluster bootstrap.
- analysis/idiom_frequency_count.py, idiom_frequency_counts.json,
  idiom_frequency_analysis.py/.json, idiom_frequency_spotcheck.py/.txt:
  corpus-frequency proxy for the 100 idiom items and the stratified
  analysis. The corpora themselves are not included (see below).
- analysis/expert_eval_r2/: the two additional human studies fixed before
  the rater sheets were distributed (PROTOCOL_v2.md with dated amendments):
  kit 1, an independent review of all 300 probe items by two reviewers
  (F, G); kit 2, a paired re-scoring of all 600 idiom responses with
  failure-type coding by two raters (D, E). build_kits.py generates the
  kits from the probe set and stored responses (seeds in the script);
  kits/ holds the distributed sheets and instructions; keys/kit2_key.json
  maps the blinded sample ids back to endpoints (never given to raters);
  returned/clean/ holds the returned sheets; returned/CLEANING_LOG.md
  records every value treated differently from what was returned;
  validate_returns.py checks a returned sheet; analyze.py implements the
  pre-specified analysis plan and writes results.json.
- analysis/make_fig0_design.py: Figure 1.
- analysis/genai_roles.md: extended with the revision-phase artifacts.

## Anonymization of the human studies

Raters and reviewers are identified only by codes (A, B, C for the stage-2
study; D, E, F, G for the revision studies). The original returned files,
which carry rater names in their file names, are not included; the cleaned
copies in returned/clean/ are value-identical to them (kit 2: 600 rows per
rater; kit 1: 300 rows per reviewer), with spreadsheet metadata
(creator/last-modified-by) removed. In returned/CLEANING_LOG.md the original
file names are replaced by the rater codes. In PROTOCOL_v2.md one author
name is replaced by "공저자" (co-author). No other content was changed.

## Corpora for the frequency proxy (not included; about 3.6 GB)

- Korean Wikipedia 2023-11: Hugging Face dataset wikimedia/wikipedia,
  configuration 20231101.ko (three parquet files), 647,897 documents.
- Namuwiki 2021-03-01 dump: Hugging Face dataset heegyu/namuwiki
  (parquet), 867,024 documents.
Place them under corpora/kowiki_20231101/*.parquet and
corpora/namuwiki_20210301.parquet (or set KLLM_CORPORA to the directory)
before running analysis/idiom_frequency_count.py. The counts it produced
are stored in analysis/idiom_frequency_counts.json, so the stratified
analysis runs without the corpora.

## Evaluated endpoints (exact slugs; all calls 2026-07-23 to 07-25, Asia/Seoul)

| Display name | API slug | Provider |
|---|---|---|
| K-EXAONE 236B | LGAI-EXAONE/K-EXAONE-236B-A23B | FriendliAI serverless (retired by 2026-09-06) |
| Solar Pro 3 | upstage/solar-pro-3 | OpenRouter |
| HyperCLOVA X HCX-007 | HCX-007 | NAVER CLOVA Studio (OpenAI-compatible); billed in KRW: 1.25/5.0 per 1k tokens in/out |
| Kimi K3 | moonshotai/kimi-k3 | OpenRouter (Moonshot route) |
| Gemini 3.6 Flash | google/gemini-3.6-flash | OpenRouter, provider.sort=price set; billed tier not verifiable -> costs computed at standard listed rates (1.50/7.50) |
| Gemini 3.5 Flash-Lite | google/gemini-3.5-flash-lite | OpenRouter, provider.sort=price set; standard listed rates (0.30/2.50) |

HCX-007 was added after an initial five-endpoint round (timing logged in
analysis/expert_eval/PROTOCOL.md); its API required max_completion_tokens,
reasoning_effort=none to disable default-on reasoning, and a 768-token-cap
two-pass main run because the CLOVA rate limiter reserves input+output-cap
against the TPM quota (see analysis/RECOLLECTION_NOTE.md).

Judges. Global (all via OpenRouter, temperature 0): primary
openai/gpt-5.6-sol + anthropic/claude-opus-5; auxiliary openai/gpt-5.2 +
anthropic/claude-opus-4.8. The primary pair was upgraded from opus-4.8 to
opus-5 before expert sheets were returned; opus-4.8 outputs are retained as
auxiliary (change logged in PROTOCOL.md). Korean-developed (revision,
sensitivity only): HCX-007 (CLOVA Studio, reasoning_effort none,
max_completion_tokens 300) and K-EXAONE 2.0 (FriendliAI, thinking off,
max_tokens 512); see judge_kr.py.

## Request parameters (all runs)

- temperature 0 (passed via OpenAI-compatible API; provider adherence not
  independently verifiable), max_tokens 8192 (non-thinking) / 16384 (thinking);
  HCX-007 main run: 768 with two-pass re-collection at 8192 (0.2% of calls)
- Reasoning control: K-EXAONE chat_template_kwargs.enable_thinking;
  Gemini reasoning.effort=minimal (off; documented minimum, not zero) /
  enabled (on); Kimi/Solar reasoning.enabled true/false;
  HCX-007 reasoning_effort none (off) / low (on)
- Retries: up to 5 with exponential backoff; concurrency 8--12
- Prompt templates t0/t1/t2: see TEMPLATES in run_eval.py (Korean originals);
  t0 fixed as the main template before any scoring
- Culture answer positions: seeded shuffle (2026) at authoring time;
  realized gold distribution A28/B24/C29/D19 (verifiable from
  probeset/culture_100.jsonl; authoring-time shuffle script not retained)

## Seeds

- KMMLU stratified sampling: 42 (item IDs in data/kmmlu_sample_ids.txt)
- Robustness subsamples: 123; culture answer shuffle: 2026;
  author-validation sample: 505; DiD/cluster bootstrap: 2026;
  probe item-paired bootstrap: 7; expert-eval main sample: 777;
  expert HCX supplement: 778; expert-analysis bootstrap: 2027
- Revision: kit block orders D 9001, E 9002, F 9003, G 9004 (build_kits.py);
  bootstrap and permutation seeds are set in each analysis script

## Sample flow

14,662 unique items (8 CLIcK source-id collisions disambiguated with __2
suffixes) -> 4 items refused by Kimi K3 provider content filter in the main
run (uids in analysis/revision_stats.json flow.refused_uids) excluded from
all models -> 14,658 common items for paired statistics. Note: on a later
re-run the same 4 items were NOT refused, indicating provider-filter
nondeterminism; we retain the original-run exclusion.

## Reproduce

1. python -m venv .venv && .venv/bin/pip install -r analysis/requirements_lock.txt
2. Set OPENROUTER_API_KEY / FRIENDLI_TOKEN / CLOVA_STUDIO_API_KEY
   (for re-collection only; all analyses below run from the stored logs)
3. python prepare_data.py
4. python run_eval.py --model all --run main
5. python probe_eval.py --model all && python judge.py
   python judge_kr.py            # both Korean-developed judges (--judges to select)
6. python analysis/revision_stats.py
   # all knowledge/robustness statistics: accuracy+CI, axis gaps v1-v4,
   # DiD + group-gap cluster bootstrap, full 15-pair McNemar matrix,
   # macro-averages, leave-one-out and family-balanced gaps, template
   # means/rankings, culture MCQ CIs, per-judge probe means
7. python analysis/did_scale_sensitivity.py      # Table 3 (both scales)
8. python analysis/kr_judge_sensitivity.py       # Table 6; supplement S8
9. python analysis/idiom_failure_types.py        # keyword typology (supplement S4)
10. python analysis/cost_summary.py              # cost figures
11. Stage-2 expert study (returned sheets under analysis/expert_eval/returned/):
    python analysis/expert_eval/expert_agreement.py \
      "A:analysis/expert_eval/returned/clean/rater_A_sheet.csv,analysis/expert_eval/returned/clean/rater_A_supplement.csv" \
      "B:analysis/expert_eval/returned/clean/rater_B_sheet.csv,analysis/expert_eval/returned/clean/rater_B_supplement.csv" \
      "C:analysis/expert_eval/returned/clean/rater_C_sheet.csv,analysis/expert_eval/returned/clean/rater_C_supplement.csv"
    python analysis/expert_eval/expert_judge_offset.py   # offsets by endpoint (Section 4.4; supplement S8)
12. Frequency proxy (Section 4.3; supplement S7): python analysis/idiom_frequency_analysis.py
    (python analysis/idiom_frequency_count.py only with the corpora in place)
13. Paired idiom re-scoring and item review (Section 4.4, Table 7; supplement S4, S10, S11):
    python analysis/expert_eval_r2/analyze.py \
      --kit2 D=analysis/expert_eval_r2/returned/clean/rater_D.xlsx E=analysis/expert_eval_r2/returned/clean/rater_E.xlsx \
      --kit1 F=analysis/expert_eval_r2/returned/clean/reviewer_F.xlsx G=analysis/expert_eval_r2/returned/clean/reviewer_G.xlsx
    # writes analysis/expert_eval_r2/results.json (the packaged copy is the
    # version reported in the manuscript)
14. python analysis/retest_stability.py                    # Section 4.2, test-retest agreement
15. python analysis/expert_eval_r2/item_review_ac.py       # Section 4.4, Gwet coefficients
Section and table numbers refer to the manuscript; S-numbers refer to
supplement/supplementary_document.pdf.

Per-item response logs from our runs are under results/ with token usage
per call. NOTE: stored response text is truncated at 6,000 characters for
archiving; in the 6-endpoint main run 694 of 87,972 responses hit this
limit (Solar 503, K-EXAONE 190, HCX-007 1). finish_reason/response-id/
provider-route fields were not captured by the runner. Cap-hit responses
were deleted and re-collected at a higher cap via the runner's uid-resume
mechanism; procedure and retention limits (including why cost figures are
estimates from retained successful calls) are in
analysis/RECOLLECTION_NOTE.md. Judge rationales are under
results/probe_judge/. Author-validation files: analysis/human_eval_sheet.csv,
human_scores*.json, human_eval_key.json, analysis/human_agreement.py.
Stage-2 expert files: analysis/expert_eval/ (PROTOCOL.md pre-specified
before rating with dated amendments; distributed sheets at top level;
returned raw sheets under returned/rater_ABC/, cleaned under
returned/clean/ with returned/CLEANING_LOG.md).
GenAI roles per artifact: analysis/genai_roles.md.
