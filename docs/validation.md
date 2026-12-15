# Validation

The original package was checked offline on Windows with Python 3.13.5 and the dependency versions pinned in `pyproject.toml`.

| Check | Outcome |
|---|---|
| Automated offline tests | 12 passed: Java alignment, request profiles, stage variants, frozen-input validation, local Python/Java analysis and output contracts |
| Existing engine modules | 55 AST comparisons passed against the previous source preparation after namespace normalization |
| Aligned Java core | 13 function/class definitions match the implementation used in the saved aligned Java run |
| Real cached Java inputs | Three instances reproduce the saved Top-30 candidate records, selected source rows and six source images exactly |
| Real cached Python variants | Repository-wide no-file scope and no-file-prior configuration verified; no-function-reranking builds cards without a model call; no-multimodal exports the text-stage ranking unchanged |
| Real frozen inputs | GPT, DeepSeek and no-function-reranking inputs preserve prompts, image bytes and function identity mappings; saved file rankings are included where present |
| Wheel and isolated-target installation | Passed; installed CLI and seven Python/Java/ablation/model plans resolve their stage scripts inside the installed package |
| Installed frozen-input CLI | Actual saved GPT input export and replay dry run passed |
| Python syntax | All 87 shipped Python modules parse successfully |

The current release also tests GPT-6.2-Sol non-streaming requests and response accounting. All 13 offline tests passed. The six model and subset plans each include 50 reports. The dated report below describes the original package checks, including the earlier GPT-6.1-Sol compatibility test. For Table 7 use the [current model instructions](reproduction.md#model-configurations).

No new model request or accuracy experiment was performed during these checks. The installed dry runs verify packaging and request preparation; they do not establish end-to-end provider availability or reproduce stochastic model outputs. Linux and macOS execution have not been tested.

`validation_report.json` records the checks and versions. `provenance/source_manifest.json` records source attribution and hashes; `MANIFEST.sha256` covers the tracked source, documentation and result files except the manifest itself. Set `FRUGALLOC_OFFLINE=1` when repeating the offline tests.
