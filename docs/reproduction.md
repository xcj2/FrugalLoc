# Reproduction

## Prepare and execute

Use the benchmark's original JSONL rows. The row supplies repository, base commit and issue report; reference patches are used by the existing evaluation code, not as model input. Source snapshots are prepared before inference.

```bash
python -m frugalloc prepare --dataset data/lite.jsonl --repo-cache .cache/frugalloc/repos
python -m frugalloc plan --dataset data/lite.jsonl --output runs/lite
python -m frugalloc run --dataset data/lite.jsonl --output runs/lite
```

Select one or more instances with repeated `--instance-id` flags. Use the fixed IDs in the paper-results archive when reproducing a reported subset. For Verified add `--dataset-name SWE-bench/SWE-bench_Verified`. Java uses `--language java --java-repo-root .cache/frugalloc/java` and its original Multi-SWE-bench rows.

`prepare --local-repo /path/to/repository` exports a locally available commit without a GitHub clone when all selected rows use one repository. Python snapshots are placed under `.cache/frugalloc/swb_snapshots/<repo-hash>/<commit>`; Java snapshots are under `<java-repo-root>/_c/<commit>`. Preparation verifies completion markers and does not change an existing shared checkout.

Every execution uses a new output directory. Run `python -m frugalloc summarize --output runs/lite` to reconstruct timing and request usage from saved records. `final_predictions.jsonl` contains the final ranked labels for completed instances.

## Component ablations

The three variants apply to the Python datasets. For example:

```bash
python -m frugalloc ablation --dataset data/lite.jsonl --variant without-file --output runs/no_file
python -m frugalloc ablation --dataset data/lite.jsonl --variant without-file --output runs/no_file --execute
python -m frugalloc ablation --dataset data/lite.jsonl --variant without-function-reranking --output runs/no_function_reranking --execute
python -m frugalloc ablation --dataset data/lite.jsonl --variant without-multimodal --output runs/no_multimodal --execute
```

The first command is a dry run. The other commands perform inference. An existing prepared ablation input directory can instead be exported using `freeze-review --source PREPARED_DIRECTORY --model qwen3.8-flash --variant without-function-reranking --output inputs/no_function_reranking` and replayed with `rq4`. Export preserves the saved ablation prompt, system instruction, images and identity mapping.

## Model configurations

`--model qwen3.8-flash`, `--model gpt-6.1-sol` and `--model deepseek-flash` select the corresponding request profile. Set the provider-specific API base and key through the environment. Main-pipeline commands apply the profile to every model stage. Optional `--model-profile` must match the selected model.

To replay the exact current review inputs after a model-specific complete run:

```bash
python -m frugalloc freeze-review --source runs/gpt_pipeline --model gpt-6.1-sol --output inputs/gpt
python -m frugalloc rq4 --inputs inputs/gpt --model gpt-6.1-sol --output runs/gpt_review
python -m frugalloc rq4 --inputs inputs/gpt --model gpt-6.1-sol --output runs/gpt_review --execute
```

The first command copies and hashes inputs; the second validates them and prints a plan. The final command sends one request per input, without automatic generation retries or outcome-based selection. Frozen inputs must use the same upstream model as the replay request. Use separate input/output directories for the Lite and Verified cohorts, or a saved cohort-aware RQ4 plan.

## Credentials, fonts and offline validation

On PowerShell, set the key without placing it in command history:

```powershell
$frugalSecret = Read-Host 'API key' -AsSecureString
$env:OPENAI_API_KEY = [System.Net.NetworkCredential]::new('', $frugalSecret).Password
$env:OPENAI_BASE_URL = Read-Host 'OpenAI-compatible API base URL'
```

No real key belongs in `.env.example`, source files or Git history. Configure `FRUGALLOC_CODE_FONT` and `FRUGALLOC_CODE_FONT_BOLD` when matching the original rendering font. The paper images use Consolas; font substitutions affect rendered model inputs.

Set `FRUGALLOC_OFFLINE=1` for offline checks. It rejects inference execution; the static and preparation tests use local fixtures and do not call providers. Table metrics can be recomputed independently using `results/evaluation/compute_metrics.py` from the paper-results directory.
