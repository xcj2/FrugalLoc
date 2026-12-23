# LocAgent line mapping in RQ1 and RQ2

The original LocAgent output parser could assign a reported line to a function in a different file. See [the original code](https://github.com/gersteinlab/LocAgent/blob/4935b557326c154bad8e8dcf3747cc8d32d1f387/util/process_output.py#L350-L354) and [issue 20](https://github.com/gersteinlab/LocAgent/issues/20). The local patch requires the exact reported file path followed by the graph node separator. All other parsing and ranking rules are unchanged.

Tables 1 and 3 use the same patch on separate sets of saved responses. The evaluation includes empty predictions.

## RQ1 (Table 1)

We reconstructed the file, class and function nodes and source ranges used by the parser at the base commits for 707 distinct reports. The parser does not use graph edges. Some historical files were unavailable locally. All files referenced by parsed predictions were available. The original parser reproduced the archived rankings for 300/300 Lite and 498/500 Verified reports. For the two exceptions (psf__requests-6028 and pylint-dev__pylint-4970), we checked the corrected rankings directly against the reported source files. A second pass restricted to reported files matched all corrected rankings.

| Dataset | Mapping | Top-1 | Top-3 | Top-5 | Empty rankings |
| --- | --- | ---: | ---: | ---: | ---: |
| Lite (274) | Original | 59 | 130 | 146 | 68 |
| Lite (274) | Corrected | 139 | 165 | 172 | 68 |
| Verified (459) | Original | 128 | 239 | 271 | 123 |
| Verified (459) | Corrected | 251 | 294 | 296 | 124 |

File predictions are unchanged. The original rows are in rq1_original.csv and the corrected rows are in ../tables/rq1.csv.

## RQ2 (Table 3)

We recovered the original RQ2 file and function rankings for all 100 archived responses before applying the change. Each subset has 46 reports with function targets. We retained empty predictions. The change affected 33 of the 46 rankings on Lite and 29 on Verified.

| Dataset | Mapping | Top-1 hits | Top-5 hits | Empty rankings |
| --- | --- | ---: | ---: | ---: |
| Lite | Original | 2 | 26 | 12 |
| Lite | Corrected | 24 | 29 | 13 |
| Verified | Original | 9 | 20 | 17 |
| Verified | Corrected | 20 | 25 | 17 |

No new model calls were made. The 50 recorded runtimes and token counts per subset are unchanged. Hits per Dollar and Hits per Hour use the 46 evaluable reports in each subset. Runtimes reflect the original runs and exclude the separate offline analysis.

## Reproduce the scores

Run "python -B check.py" from this directory to verify the original and corrected accuracies and efficiency measures using the saved predictions, targets and usage records. The original Table 3 rows are in rq2_original.csv. The corrected rows are in ../tables/rq2.csv.

## Replay RQ2 with the research archive

The public score check does not need the internal raw output archive. The optional replay requires the original batch directory containing case_records.json, per-instance responses, manifests and graph indexes. Use the unmodified LocAgent source at the recorded revision. The script verifies the source hashes and applies the change in memory. Run with Python 3.11 or newer, using a dedicated output directory.

    python replay.py LOCAGENT_SOURCE BATCH_DIRECTORY OUTPUT_DIRECTORY
    python check.py OUTPUT_DIRECTORY/replayed.jsonl

The replay uses the original parser and graph lookup methods with a restricted reader for archived nodes. It skips unused global variable parsing because variable matching is disabled. The patch can also be applied separately to the original source with git apply. Only trusted local archives should be used.
