# Implementation

## Pipeline

The CLI delegates to `pipeline/runner.py`. Python uses static repository analysis, file reranking, query generation and function ranking, compact score refinement, function reranking, and multimodal function reranking. Java uses `java_pipeline.py` with its parser and structural front end, followed by the aligned function and source-selection stages.

The shared function-ranking configuration uses global RRF offset 25, within-file offset 5, and exact-identifier, operation-matching and file-prior coefficients 0.014, 0.024 and 0.044. The implementation preserves the Java structural order and complete signatures for overloads. `aligned_core.py` supplies Java declarations, operation profiles and source structure to the same ranking and statement-selection kernels used by Python.

## Source evidence and multimodal function reranking

Python and aligned Java select statements using equal function priors. Selected rows, line numbers, indentation, syntax colors, highlights and omission markers are preserved. A display-only declaration anchor covers Java abstract methods or empty bodies after statement scoring. Visibility repair extends a source panel when selected rows do not fit.

Source-image cropping retains the top and left edges. Pixels with minimum RGB component below 160 determine the right and bottom bounds, with a 17-pixel margin. Dimensions are multiplied by 0.7076086956521721 and bilinearly resampled. Relation images bypass cropping and resampling.

The final request asks for a JSON object containing the complete permutation of the ten F identifiers, with no explanatory output. The existing previous-stage rationale remains an input hypothesis in the complete method. Python's completion limit is 1280; Java's is 1024. GPT-6.2-Sol uses non-streaming responses, `reasoning_effort=low` and a completion limit of at least 4096. DeepSeek uses its native disabled-thinking field and the existing completion limit. Prompts and image contents are not changed by the wire adapter.

## Ablations

- `without-file`: the original bypass-file-hierarchy branch expands to the entire function space, disables file-local RRF and the file prior, and skips file-model reranking. A local scope record supplies the instance identity only.
- `without-function-reranking`: the original card constructor prepares implementation descriptions. The first ten fused functions are mapped to the corresponding card IDs. The function-reranking call is skipped. The frozen fusion-order review prompt contains no model-generated function-ranking rationale.
- `without-multimodal`: the function-reranking output is exported as the final ranking, with no image preparation or final model call.

## Frozen input replay

`freeze-review` exports actual saved inputs: system and user prompts, already-compressed images, candidate identities and checksums. RQ4 replay verifies all files, requires matching upstream and replay models, sends one request per input, and saves each response. It neither modifies the inputs nor chooses among outputs by accuracy. Available usage is retained; unavailable usage is represented as unknown. Evaluation targets do not enter the replay bundle.

## Packaging

Engine calculations and prompts retain their source implementations. Relative paths, the `frugalloc` namespace, the CLI and provider wire adapters make the modules portable. Parameters and engine provenance are recorded under `provenance/`. The result repository provides the separate fixed evaluation targets and metric-reproduction script.
