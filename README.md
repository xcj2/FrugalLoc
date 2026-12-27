# FrugalLoc

FrugalLoc retrieves suspicious files and functions and applies multimodal function reranking to highlighted source-code images and function relations.

## Installation

Use Python 3.12 or 3.13, Git and Graphviz (`dot`). Java analysis also requires the Java parser extra.

```bash
python -m pip install -e ".[java]"
python -m frugalloc doctor
python -m unittest discover -s tests -v
```

Configure `OPENAI_API_KEY` and `OPENAI_BASE_URL` in the process environment. `.env.example` documents variable names; FrugalLoc does not load `.env` automatically. An optional `FRUGALLOC_HTTP_PROXY` configures the request transport. Real credentials belong outside the repository.

## Main pipeline

Supply the original benchmark JSONL. Prepare repository snapshots before inference, inspect the plan, then run:

```bash
python -m frugalloc prepare --dataset data/lite.jsonl --instance-id INSTANCE_ID
python -m frugalloc plan --dataset data/lite.jsonl --instance-id INSTANCE_ID --output runs/example
python -m frugalloc run --dataset data/lite.jsonl --instance-id INSTANCE_ID --output runs/example
```

`prepare` may download repositories but makes no model calls. `plan` makes no model calls and creates no run directory. `run` sends model requests. Every execution requires a new output directory. The output includes stage artifacts, request usage, runtime records and `final_predictions.jsonl`.

For Verified, set `--dataset-name SWE-bench/SWE-bench_Verified`. For Java, add `--language java --java-repo-root .cache/frugalloc/java` to preparation and execution. Java uses its language front end with the shared Python function-ranking and statement-selection kernels.

## Component ablations

The paper's Python ablations have explicit variants:

```bash
python -m frugalloc ablation --dataset data/lite.jsonl --variant without-file --output runs/no_file
python -m frugalloc ablation --dataset data/lite.jsonl --variant without-function-reranking --output runs/no_function_reranking
python -m frugalloc ablation --dataset data/lite.jsonl --variant without-multimodal --output runs/no_multimodal
```

These commands print plans. Add `--execute` to start inference. `without-file` searches all repository functions and removes the file-derived scope, file-local fusion and file prior. `without-function-reranking` builds the same function cards locally and passes fusion Top-10 to multimodal function reranking, without a function-reranking model call or its rationale. `without-multimodal` returns the function-reranking output directly.

## Model configurations and RQ4

| Model | Profile | Request configuration |
|---|---|---|
| qwen3.8-flash | qwen | Thinking disabled |
| gpt-6.2-sol | gpt-low | Low reasoning effort, non-streaming responses |
| deepseek-flash | deepseek-disabled | Thinking disabled through the provider's `thinking` field |

The profile follows `--model` automatically. Main-pipeline commands accept these models. For RQ4, run each model on the same Lite and Verified reports as RQ2. Use the instance IDs from the [cost records](results/costs/) to select the original benchmark rows. For example, after preparing the Lite subset, use the following command for the **full pipeline**.

```bash
python -m frugalloc run --dataset data/lite50.jsonl --model gpt-6.2-sol --output runs/gpt_pipeline
```

The optional commands below replay only the final stage using saved inputs from the same model. Use the full pipeline for file rankings and total runtime.

```bash
python -m frugalloc freeze-review --source runs/gpt_pipeline --model gpt-6.2-sol --output inputs/gpt
python -m frugalloc rq4 --inputs inputs/gpt --model gpt-6.2-sol --output runs/gpt_review
```

`freeze-review` copies the actual prompt and already-compressed images into a self-contained, checksummed bundle. `rq4` validates it and prints a plan; add `--execute` to send requests. Frozen inputs must belong to the same upstream model. The bundle contains no evaluation targets. Existing prepared review manifests and saved RQ4 plans are also supported. See [reproduction.md](docs/reproduction.md).

## Implementation and results

- [Implementation](docs/implementation.md): ranking, source selection, compression and language-specific front ends.
- [Validation](docs/validation.md): offline checks and tested environment.
- [Paper results](https://github.com/xcj2/FrugalLoc/tree/main/results): predictions, targets, costs, tables and offline metric reproduction.

Original internal engine module names are retained. The public package, CLI, configuration and documentation use FrugalLoc. Source attribution is retained in `NOTICE.md` and `provenance/`. No new license is assigned by this preparation package.

## Paper results

The [`results/`](results/) directory contains the paper's final per-instance predictions, evaluation targets, runtime and token records, and CSV tables.

- [Results documentation](results/README.md) and [中文说明](results/README.zh-CN.md)
- [Table data](results/tables/), [predictions](results/predictions/) and [cost records](results/costs/)

Recompute and verify Tables 1 and 3–7 offline using Python's standard library:

```bash
python results/evaluation/compute_metrics.py --check
```

Regenerate those six CSVs from the saved per-instance records:

```bash
python results/evaluation/compute_metrics.py --write-tables
```

Print Table 2 from the [issue type labels](results/labels/rq1_issue_types.jsonl), RQ1 predictions and evaluation targets:

```bash
python results/evaluation/table2.py
```

Reproduce Figure 5 and both panels of Figure 6 from the [sensitivity experiments](results/sensitivity/).

```bash
python results/evaluation/sensitivity.py --figure 5
python results/evaluation/sensitivity.py --figure 6
```

All evaluation commands run offline without model calls.
