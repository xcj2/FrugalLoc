#!/usr/bin/env python3
"""File candidate retrieval with direct-evidence safeguards.

This version keeps the graph-derived V2 channels but separates two concerns:

1. a core RRF ranks candidates supported by complementary static evidence;
2. the strongest candidate from each direct-evidence channel is guaranteed a
   place at the front of the candidate list before the remaining RRF order.

The safeguard fixes a structural failure of plain RRF: a precise path, lexical,
or declaration match can disappear when it has no support from sparse graph
channels.  It has no learned weights and uses no gold label at ranking time.
"""

from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path

from swebench_fileonly_static_v2_from_v1 import process_instance as build_v2
from swebench_stage1_file_v27 import reciprocal_rank_fusion


VERSION = "swebench-fileonly-static-v3-direct-evidence-safeguard"
VERSION_CALIBRATED = f"{VERSION}-ambiguity-calibrated"
CORE_CHANNELS = (
    "path_module_anchor",
    "complete_file_lexical",
    "implementation",
    "masked_behavior",
    "typed_relation",
)
DIRECT_CHANNELS = (
    "path_module_anchor",
    "complete_file_lexical",
    "identity",
    "implementation",
)
CANDIDATE_SIZE = 50
DIRECT_QUOTA_PER_CHANNEL = 1


def positive_order(values: dict[str, float]) -> list[str]:
    return sorted(
        (name for name, value in values.items() if value > 0.0),
        key=lambda name: (-values[name], name),
    )


def rerank(record: dict) -> dict:
    channels = record["channels"]
    core_rankings = [positive_order(channels[name]) for name in CORE_CHANNELS]
    core_order, core_scores = reciprocal_rank_fusion(core_rankings)

    protected: list[str] = []
    for channel in DIRECT_CHANNELS:
        for file_name in positive_order(channels[channel])[:DIRECT_QUOTA_PER_CHANNEL]:
            if file_name not in protected:
                protected.append(file_name)

    seen = set(protected)
    order = protected + [name for name in core_order if name not in seen]
    seen.update(order)
    all_files = list(channels["path_module_anchor"])
    order.extend(name for name in all_files if name not in seen)

    gold = set(record["gold_files"])
    record.update({
        "version": VERSION,
        "candidate_order": order,
        "candidate_topk": order[:CANDIDATE_SIZE],
        "channel_names": list(CORE_CHANNELS),
        "rrf_scores": core_scores,
        "fusion_policy": {
            "core_rrf": list(CORE_CHANNELS),
            "direct_safeguards": list(DIRECT_CHANNELS),
            "quota_per_direct_channel": DIRECT_QUOTA_PER_CHANNEL,
        },
        "protected_direct_candidates": protected,
        "pool_hit": int(bool(set(order[:CANDIDATE_SIZE]).intersection(gold))),
        "metrics": {
            f"top{k}": int(bool(set(order[:k]).intersection(gold)))
            for k in (1, 3, 5, 10, 20, 30, 40, 50)
        },
    })
    return record


def process_instance(
    base: dict,
    problem: str,
    graph_cache: Path,
    preserve_ambiguity_confidence: bool = False,
) -> dict:
    record = rerank(build_v2(
        base,
        problem,
        graph_cache,
        preserve_ambiguity_confidence=preserve_ambiguity_confidence,
    ))
    if preserve_ambiguity_confidence:
        record["version"] = VERSION_CALIBRATED
        record["fusion_policy"]["anchor_confidence"] = (
            "absolute_frequency_calibrated"
        )
    return record


def summarize(records: list[dict], failures: list[dict]) -> dict:
    cutoffs = (1, 3, 5, 10, 20, 30, 40, 50)
    metrics = {
        f"top{k}": sum(record["metrics"][f"top{k}"] for record in records)
        for k in cutoffs
    }
    return {
        "version": records[0].get("version", VERSION) if records else VERSION,
        "instances": len(records),
        "failures": len(failures),
        "pool_hits": sum(record["pool_hit"] for record in records),
        "metrics": metrics,
        "rates": {
            key: value / max(1, len(records)) for key, value in metrics.items()
        },
        "fusion_policy": {
            "core_rrf": list(CORE_CHANNELS),
            "direct_safeguards": list(DIRECT_CHANNELS),
            "quota_per_direct_channel": DIRECT_QUOTA_PER_CHANNEL,
        },
    }


def write_outputs(output_dir: Path, records: list[dict], failures: list[dict]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "records.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    (output_dir / "failures.json").write_text(
        json.dumps(failures, indent=2), encoding="utf-8"
    )
    (output_dir / "summary.json").write_text(
        json.dumps(summarize(records, failures), indent=2), encoding="utf-8"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-records", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--graph-cache", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--preserve-ambiguity-confidence",
        action="store_true",
        help="Keep absolute short-symbol ambiguity confidence instead of min-max scaling it.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    base_records = {
        row["instance_id"]: row
        for row in (
            json.loads(line)
            for line in args.base_records.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    problems = {
        row["instance_id"]: row["problem_statement"]
        for row in (
            json.loads(line)
            for line in args.dataset.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    completed: dict[str, dict] = {}
    records_path = args.output_dir / "records.jsonl"
    if args.resume and records_path.exists():
        completed = {
            row["instance_id"]: row
            for row in (
                json.loads(line)
                for line in records_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
        }

    failures: list[dict] = []
    total = len(base_records)
    for position, (instance_id, base) in enumerate(base_records.items(), start=1):
        if instance_id in completed:
            continue
        print(f"[{position}/{total}] {instance_id}", flush=True)
        try:
            completed[instance_id] = process_instance(
                base,
                str(problems[instance_id]),
                args.graph_cache,
                preserve_ambiguity_confidence=args.preserve_ambiguity_confidence,
            )
            record = completed[instance_id]
            print(
                f"  pool={record['pool_hit']}"
                f" top10={record['metrics']['top10']}"
                f" top50={record['metrics']['top50']}",
                flush=True,
            )
        except Exception as exc:
            failure = {
                "instance_id": instance_id,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
            failures.append(failure)
            print(f"  FAILED: {failure['error']}", flush=True)
        ordered = [completed[key] for key in base_records if key in completed]
        if len(ordered) % 20 == 0 or len(ordered) == total:
            write_outputs(args.output_dir, ordered, failures)

    ordered = [completed[key] for key in base_records if key in completed]
    write_outputs(args.output_dir, ordered, failures)
    print(json.dumps(summarize(ordered, failures), indent=2), flush=True)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
