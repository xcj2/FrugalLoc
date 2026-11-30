# FrugalLoc paper results

The six experimental tables, final per-instance predictions, evaluation targets, and per-instance cost totals.

| Paper table | Data file |
| --- | --- |
| 1: Localization effectiveness | tables/rq1.csv |
| 2: Top-1 hit differences by issue type | tables/rq1_issue_types.csv |
| 3: Localization cost and subset accuracy | tables/rq2.csv |
| 4: Stage costs | tables/rq2_stages.csv |
| 5: Component ablations | tables/rq3.csv |
| 6: Effectiveness across LLMs | tables/rq4.csv |

`predictions/` contains ranked files and functions. `targets/` contains evaluation targets. `costs/` contains matching per-instance runtimes, input/output token counts and estimated USD costs. `settings.json` identifies each experiment group and defines the evaluation rules and reference prices. RQ4 Qwen predictions exactly equal the corresponding RQ1 predictions on the fixed 50-instance subsets.

## Reproduce the tables

Python's standard library is sufficient. No model calls or network access are required.

```bash
python evaluation/compute_metrics.py --check
python evaluation/compute_metrics.py --write-tables
```

The first command checks the five tables computed from predictions and cost records, including the ablation decreases. The second regenerates those five CSV files. Table 2 is distributed as the aggregate shown in the manuscript. Running without options prints the recomputed metrics.

Top-k accuracy, MAP and MRR are fractions in [0,1]. ER is a percentage. `_drop_pp` columns contain absolute percentage-point decreases calculated before rounding. Predictions are deduplicated by first occurrence before cutoff. AP@5 divides by all relevant targets. Targetless instances are excluded separately at each localization level; the remaining denominator is fixed across configurations. Complete Java signatures distinguish overloads.

Time is measured in seconds. `_k` token columns are per-instance means in thousands. Stage-table token counts are unscaled per-instance means. `total_usd` is the estimated cost of all 50 instances. Python FrugalLoc runtime combines recorded stages and pipeline overhead; Java FrugalLoc uses measured pipeline wall time. Costs use the selected completed attempts with complete timing and usage, including their internal retries. CSV precision matches the manuscript; numerical records retain their available precision.
