# FrugalLoc paper results

This directory contains the data and scripts for all seven experimental tables and the two sensitivity figures.

| Paper table | Data file |
| --- | --- |
| 1: Localization effectiveness | tables/rq1.csv |
| 2: Top-1 hit differences by issue type | [Issue types](labels/rq1_issue_types.jsonl) and [script](evaluation/table2.py) |
| 3: Localization cost, accuracy and efficiency | tables/rq2.csv |
| 4: Stage costs | tables/rq2_stages.csv |
| 5: Source token estimates | [Paired estimates](costs/rq2_code_tokens.csv) and [Table 5](tables/rq2_code_tokens.csv) |
| 6: Component ablations | tables/rq3.csv |
| 7: Accuracy, runtime and token consumption across LLMs | tables/rq4.csv |

`predictions/` contains ranked files and functions. `targets/` contains evaluation targets. `costs/` contains matching per-instance runtimes, input/output token counts and estimated USD costs. `settings.json` identifies each experiment group and defines the evaluation rules and reference prices. RQ4 uses the same 50 reports per Python benchmark as RQ2. The Qwen configuration shares the RQ2 FrugalLoc function rankings and cost records. DeepSeek and GPT usage records are under `costs/rq4/`.

Tables 1 and 3 use the same [LocAgent line-mapping correction](locagent_correction/README.md).

## Reproduce the tables

Python's standard library is sufficient. No model calls or network access are required.

```bash
python evaluation/compute_metrics.py --check
python evaluation/compute_metrics.py --write-tables
```

The first command checks Tables 1 and 3–7, including the ablation decreases. The second regenerates those six CSV files. Running without options prints the recomputed metrics.

To print Table 2 in CSV format, run the following command from `results/`.

```bash
python evaluation/table2.py
```

The script uses the issue types assigned during query generation. It includes only reports with function targets and uses the Verified record for reports shared with Lite. For each issue type, it counts distinct reports and subtracts CoSIL's function-level Top-1 hits from FrugalLoc's. The script writes to standard output and leaves the saved tables unchanged.

Top-k accuracy, MAP and MRR are fractions in [0,1]. ER is a percentage. `_drop_pp` columns contain absolute percentage-point decreases calculated before rounding. Predictions are deduplicated by first occurrence before cutoff. AP@5 divides by all relevant targets. Targetless instances are excluded separately at each localization level; the remaining denominator is fixed across configurations. Complete Java signatures distinguish overloads.

Time is measured in seconds. `_k` columns show mean tokens per report in thousands. Tables 4 and 7 use unscaled mean token counts. Table 7 counts LLM input and output tokens together. Per-report timing is identified by `time_kind` (pipeline wall time or recorded stages plus overhead).

Table 3 reports runtime and token statistics over 50 reports per subset and estimated API cost in USD for all 50. Hits per Dollar and Hits per Hour divide function-level Top-1 hits by the total estimated API cost or runtime in hours over reports with function targets, including misses (46 each on Lite and Verified, 45 on Java). Calculations use unrounded values.

## Table 5: paired source token estimates

[Each row](costs/rq2_code_tokens.csv) compares the same source lines for one report. The text includes function IDs, line numbers and highlight labels. We counted text tokens without special tokens using the [Qwen tokenizer](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8/blob/236dfdf285828023ca3bcd3f37366c58a3469b13/tokenizer.json). For each cropped and downscaled code image we estimated `round(width / 32) * round(height / 32) + 2` tokens using pixel dimensions and Python rounding. We summed image estimates per report and excluded the relation graph and common prompt from both counts.

The reduction is `100 * (1 - sum(image tokens) / sum(text tokens))` per subset. These estimates are separate from provider usage in Tables 3, 4 and 7. The script checks the 50 report IDs per subset and aggregates the saved estimates.

## Figures 5 and 6: retrieval sensitivity on SWE-bench Lite

Run these commands from `results/`. The first validates the input grids. The others print the plot data as CSV.

```bash
python evaluation/sensitivity.py
python evaluation/sensitivity.py --figure 5
python evaluation/sensitivity.py --figure 6
```

- [Figure 5](sensitivity/file_offsets.csv) gives Top-10 and Top-50 file hits before reranking on 300 reports at 13 RRF offsets. The paper uses 30 and marks 60 for comparison.
- [Figure 6](sensitivity/function_weights.csv) gives Top-30 function hits before reranking on 274 reports. Each point averages over **all** combinations of the other two weights in the 7 × 8 × 17 grid. Each diamond shows the same joint setting (0.014, 0.024, 0.044). The [zero-weight control](sensitivity/zero_weights.csv) is separate from the grid.
- `eligible` records whether the setting passed the original screening criteria. The sum of hit-count decreases relative to the reference ranking could be at most two on Lite (Top-1, 3, 5, 10 and 20) and at most two on the Verified development subset (the same cutoffs plus Top-30). Gains at other cutoffs do not cancel decreases. The selected setting achieved 242 hits among 274 Lite reports, the highest count among the 15 eligible settings. The curves include all 952 settings.

The script uses the saved retrieval counts and eligibility flags. It does not run retrieval or recompute the flags.
