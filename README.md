# FrugalLoc

Experiment results for FrugalLoc.

## Paper results

The [`results/`](results/) directory contains the final per-instance predictions, evaluation targets, runtime and token records, and CSV data for the paper's six experimental tables.

- [Results documentation](results/README.md)
- [中文说明](results/README.zh-CN.md)
- [Table data](results/tables/)
- [Per-instance predictions](results/predictions/)
- [Per-instance cost records](results/costs/)

Recompute and verify the tables offline with Python's standard library:

```bash
python results/evaluation/compute_metrics.py --check
```

Regenerate the CSV tables from the per-instance data:

```bash
python results/evaluation/compute_metrics.py --write-tables
```

No model calls or network access are needed for these commands.
