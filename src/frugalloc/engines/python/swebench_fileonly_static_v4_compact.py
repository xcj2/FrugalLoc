#!/usr/bin/env python3
"""Compact five-channel file candidate ranking.

This preset keeps only five independently ranked evidence sources:
path/module anchors, file text, symbol implementations, AST operations, and
issue-anchored typed relations.  Generic import propagation and the separate
identity safeguard are not used.  The five ranks are fused by unweighted RRF
with k=30; one strongest candidate from each direct channel is protected.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


VERSION = "swebench-fileonly-static-v4-compact-five-channel"
CHANNELS = (
    "path_module_anchor",
    "complete_file_lexical",
    "implementation",
    "masked_behavior",
    "typed_relation",
)
DIRECT_CHANNELS = (
    "path_module_anchor",
    "complete_file_lexical",
    "implementation",
)
RRF_OFFSET = 30
CANDIDATE_SIZE = 50
CUTOFFS = (1, 3, 5, 10, 20, 30, 40, 50)


def positive_order(values: dict[str, float]) -> list[str]:
    return sorted(
        (name for name, value in values.items() if float(value) > 0.0),
        key=lambda name: (-float(values[name]), name),
    )


def compact_order(record: dict) -> tuple[list[str], dict[str, float], list[str]]:
    channels = record["channels"]
    rankings = {name: positive_order(channels[name]) for name in CHANNELS}
    scores: dict[str, float] = defaultdict(float)
    best_rank: dict[str, int] = {}
    for channel in CHANNELS:
        for rank, file_name in enumerate(rankings[channel], 1):
            scores[file_name] += 1.0 / (RRF_OFFSET + rank)
            best_rank[file_name] = min(best_rank.get(file_name, rank), rank)
    fused = sorted(scores, key=lambda name: (-scores[name], best_rank[name], name))

    protected: list[str] = []
    for channel in DIRECT_CHANNELS:
        if rankings[channel] and rankings[channel][0] not in protected:
            protected.append(rankings[channel][0])
    seen = set(protected)
    order = protected + [name for name in fused if name not in seen]
    seen.update(order)
    all_files = list(channels["path_module_anchor"])
    order.extend(name for name in all_files if name not in seen)
    return order, dict(scores), protected


def rerank(record: dict) -> dict:
    record = dict(record)
    order, scores, protected = compact_order(record)
    gold = set(record.get("gold_files") or ())
    record.update({
        "version": VERSION,
        "candidate_order": order,
        "candidate_topk": order[:CANDIDATE_SIZE],
        "channel_names": list(CHANNELS),
        "rrf_scores": scores,
        "fusion_policy": {
            "rrf_channels": list(CHANNELS),
            "rrf_offset": RRF_OFFSET,
            "direct_safeguards": list(DIRECT_CHANNELS),
            "quota_per_direct_channel": 1,
        },
        "protected_direct_candidates": protected,
        "pool_hit": int(bool(set(order[:CANDIDATE_SIZE]) & gold)),
        "metrics": {
            f"top{k}": int(bool(set(order[:k]) & gold))
            for k in CUTOFFS
        },
    })
    return record


def summary(records: list[dict]) -> dict:
    values = {
        f"top{k}": sum(record["metrics"][f"top{k}"] for record in records)
        for k in CUTOFFS
    }
    return {
        "version": VERSION,
        "instances": len(records),
        "pool_hits": sum(record["pool_hit"] for record in records),
        "metrics": values,
        "rates": {key: value / max(1, len(records)) for key, value in values.items()},
        "fusion_policy": {
            "rrf_channels": list(CHANNELS),
            "rrf_offset": RRF_OFFSET,
            "direct_safeguards": list(DIRECT_CHANNELS),
            "quota_per_direct_channel": 1,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-records", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    records = [
        rerank(json.loads(line))
        for line in args.input_records.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "records.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records),
        encoding="utf-8",
    )
    report = summary(records)
    (args.output_dir / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
