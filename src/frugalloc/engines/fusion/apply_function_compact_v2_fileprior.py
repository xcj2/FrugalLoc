#!/usr/bin/env python3
"""Apply compact-v2's recalibrated file prior to cached function candidates.

The conversion is offline: it reuses compact-v1 candidate features and keeps
only the requested leading candidates, which is sufficient for the following
Top30-to-Top10 model reranker.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tune_function_compact_lite_top30_v1 import exact_order, score


CUTOFFS = (1, 3, 5, 10, 20, 30)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-records", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--keep", type=int, default=30)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    records = []
    with args.input_records.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            items = [dict(item) for item in record["ranked_candidates"]]
            scores = score(items, 0.014, 0.024, 0.044)
            for item in items:
                item["fusion_score"] = scores[int(item["method_index"])]
                item["fusion_mode"] = "score-anchor-behavior"
            ordered = exact_order(items, scores)
            for rank, item in enumerate(ordered, 1):
                item["coarse_rank"] = rank
            record["ranked_candidates"] = ordered[: max(1, args.keep)]
            record["ranking_architecture"] = "hierarchical-compact-v2"
            record["fusion_weights"] = {
                "semantic_score": 0.0,
                "exact_symbol": 0.014,
                "identity_symbol": 0.0,
                "behavior": 0.024,
                "file_prior": 0.044,
                "relation": 0.0,
                "issue_score": 0.0,
                "local_statement": 0.0,
                "semantic_neighbor": 0.0,
            }
            gold = set(record.get("gold_methods") or ())
            best = next(
                (rank for rank, item in enumerate(ordered, 1) if item.get("label") in gold),
                None,
            )
            record["best_rank"] = best
            for cutoff in CUTOFFS:
                record[f"top{cutoff}"] = int(best is not None and best <= cutoff)
            records.append(record)

    output_path = args.output_dir / "records.jsonl"
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    evaluable = [record for record in records if record.get("gold_methods")]
    summary = {
        "version": "function-fullrank-hierarchical-compact-v2-offline",
        "source_records": str(args.input_records.resolve()),
        "instances": len(records),
        "evaluable_instances": len(evaluable),
        "kept_candidates": args.keep,
        "fusion_weights": records[0]["fusion_weights"] if records else {},
    }
    for cutoff in CUTOFFS:
        hits = sum(int(record.get(f"top{cutoff}") or 0) for record in evaluable)
        summary[f"top{cutoff}"] = hits
        summary[f"accuracy_top{cutoff}"] = hits / max(1, len(evaluable))
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
