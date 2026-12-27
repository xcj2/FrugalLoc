# Code and paper results

| Paper experiment | Source entry point | Saved output |
|---|---|---|
| RQ1 localization | `python -m frugalloc run` | `final_predictions.jsonl` with ranked file/function labels |
| RQ2 cost | The same runner and `python -m frugalloc summarize` | Per-stage runtime, request usage and instance summaries |
| RQ2 source representation | python results/evaluation/compute_metrics.py --check | Table 5 accuracy and total request tokens for text and images |
| RQ3 parameter sensitivity | python results/evaluation/sensitivity.py | Figure 5 data and Figure 6 counts ([TikZ generator](../results/evaluation/figure6.py)) |
| RQ3 component contribution | `python -m frugalloc ablation --variant ...` | Variant-specific final predictions |
| RQ4 cross-model localization | Model-specific main pipeline | File and function predictions, runtime and token counts |

The published [results directory](https://github.com/xcj2/FrugalLoc/tree/main/results) is the source for the paper's saved predictions, exact fixed instance sets, evaluation targets and displayed table values. Its evaluation script recomputes the reported metrics without model calls. This code package provides runnable method entry points; a new model execution produces new predictions and does not overwrite the saved paper results.

`configs/paper.json` records the active ranking, candidate-count and image-transform parameters. Java uses the aligned shared ranking and source-selection stages. Qwen disables thinking, GPT uses low reasoning effort, and DeepSeek disables thinking through its provider field. The wire adapter changes provider request parameters while preserving the prepared prompt and image contents.

Frozen review inputs must come from upstream stages run with the same model. Export copies the actual prepared inputs and records their checksums. A replay validates these inputs before execution. Missing request usage remains unknown in runtime records.
