# FrugalLoc paper results

This directory contains the data and scripts for all six experimental tables.

| Paper table | Data file |
| --- | --- |
| 1: Localization effectiveness | tables/rq1.csv |
| 2: Top-1 hit differences by issue type | [Issue types](labels/rq1_issue_types.jsonl) and [script](evaluation/table2.py) |
| 3: Localization cost, accuracy and efficiency | tables/rq2.csv |
| 4: Stage costs | tables/rq2_stages.csv |
| 5: Component ablations | tables/rq3.csv |
| 6: Accuracy, runtime and token consumption across LLMs | tables/rq4.csv |

`predictions/` contains ranked files and functions. `targets/` contains evaluation targets. `costs/` contains matching per-instance runtimes, input/output token counts and estimated USD costs. `settings.json` identifies each experiment group and defines the evaluation rules and reference prices. RQ4 uses the same 50 reports per Python benchmark as RQ2. The Qwen configuration shares the RQ2 FrugalLoc function rankings and cost records. DeepSeek and GPT usage records are under `costs/rq4/`.

## Reproduce the tables

Python's standard library is sufficient. No model calls or network access are required.

```bash
python evaluation/compute_metrics.py --check
python evaluation/compute_metrics.py --write-tables
```

The first command checks Tables 1 and 3–6, including the ablation decreases. The second regenerates those five CSV files. Running without options prints the recomputed metrics.

To print Table 2 in CSV format, run the following command from `results/`.

```bash
python evaluation/table2.py
```

The script uses the issue types assigned during query generation. It includes only reports with function targets and uses the Verified record for reports shared with Lite. For each issue type, it counts distinct reports and subtracts CoSIL's function-level Top-1 hits from FrugalLoc's. The script writes to standard output and leaves the saved tables unchanged.

Top-k accuracy, MAP and MRR are fractions in [0,1]. ER is a percentage. `_drop_pp` columns contain absolute percentage-point decreases calculated before rounding. Predictions are deduplicated by first occurrence before cutoff. AP@5 divides by all relevant targets. Targetless instances are excluded separately at each localization level; the remaining denominator is fixed across configurations. Complete Java signatures distinguish overloads.

Time is measured in seconds. `_k` columns show mean tokens per report in thousands. Tables 4 and 6 use unscaled mean token counts. Table 6 counts LLM input and output tokens together. Per-report timing is identified by `time_kind` (pipeline wall time or recorded stages plus overhead).

Table 3 reports runtime and token statistics over 50 reports per subset and estimated API cost in USD for all 50. Hits per Dollar and Hits per Hour divide function-level Top-1 hits by the total estimated API cost or runtime in hours over reports with function targets, including misses (46 each on Lite and Verified, 45 on Java). Calculations use unrounded values.
