# Third-Party Data and Licenses

This repository does not redistribute the text of the four public benchmarks.
`prepare_data.py` downloads them from the Hugging Face Hub and rebuilds
`data/items_main.jsonl` (14,662 items) and `data/items_kmmlu_full.jsonl`;
`data/kmmlu_sample_ids.txt` fixes the stratified KMMLU sample (seed 42).
The revisions below were current when the study was run (July 2026) and are
unchanged as of 2026-11-29.

| Benchmark | Hub dataset | Revision | License |
|---|---|---|---|
| KMMLU | HAERAE-HUB/KMMLU | d61b3f19e552c576bf5960dd24289763edc36a88 | CC BY-ND 4.0 |
| HAE-RAE Bench 1.1 | HAERAE-HUB/HAE_RAE_BENCH_1.1 | b480e81024913f27783d2b05d2f0b10089db19ad | CC BY-NC-ND 4.0 |
| CLIcK | EunsuKim/CLIcK | d61627859645b5e6edc03fd9f835735d8226fa4e | no license stated |
| KoBEST | skt/kobest_v1 | a5ea15e3ac77ed694b79f6204eb31889a2ba989f | CC BY-SA 4.0 |

Files under `results/` identify benchmark items by id only and contain the
models' responses and the gold answer labels, not the item text.

`analysis/idiom_frequency_spotcheck.txt` contains short excerpts from the
Namuwiki 2021-03-01 dump (Hugging Face `heegyu/namuwiki`), licensed
CC BY-NC-SA 2.0 KR; the excerpts are shared under the same license. Corpus
document counts in `analysis/idiom_frequency_counts.json` were computed from
that dump and from Korean Wikipedia 2023-11 (`wikimedia/wikipedia`,
CC BY-SA 3.0).

## Licenses for the authors' own materials

- Code (all `.py` files): MIT License, see `LICENSE`.
- The 300-item probe set (`probeset/` and `data/items_probe_culture.jsonl`):
  Creative Commons Attribution 4.0 International (CC BY 4.0), see
  `LICENSE-PROBESET.md`.
- Other files (rater protocols, anonymized ratings, response and judge logs,
  analysis outputs, and documents) are provided for inspection and
  reproduction of the study; no separate license is stated for them.
