#!/usr/bin/env python3
"""Fast V2 candidate generation by reusing saved V1 file channels.

The V1 path, lexical, and import scores are already deterministic and saved.
This runner avoids recomputing the expensive full-file ``git grep`` view and
adds only the new graph-projected channels before applying the V2 hybrid RRF.
"""

from __future__ import annotations

import argparse
import json
import traceback
from collections import defaultdict
from pathlib import Path

from swebench_file_retrieval_v24 import (
    anchor_conditioned_trace,
    global_behavior_scores,
    implementation_anchor_scores,
    resolve_explicit_anchors,
)
from swebench_program_graph_v11 import load_bundle
from swebench_stage1_file_v27 import reciprocal_rank_fusion


VERSION = "swebench-fileonly-static-v2-hybrid-from-v1"
CHANNEL_NAMES = (
    "path_module_anchor",
    "complete_file_lexical",
    "file_import_propagation",
    "identity",
    "implementation",
    "masked_behavior",
    "typed_relation",
)


def positive_order(values: dict[str, float]) -> list[str]:
    return sorted(
        (name for name, value in values.items() if value > 0.0),
        key=lambda name: (-values[name], name),
    )


def complete(values: dict[str, float], files: list[str]) -> dict[str, float]:
    return {name: float(values.get(name, 0.0)) for name in files}


def process_instance(
    base: dict,
    problem: str,
    graph_cache: Path,
    preserve_ambiguity_confidence: bool = False,
) -> dict:
    instance_id = str(base["instance_id"])
    files = list(base["channels"]["path_module_anchor"])
    bundle = load_bundle(graph_cache / f"{instance_id}.pkl.gz")

    anchors, anchor_reasons = resolve_explicit_anchors(
        bundle,
        problem,
        preserve_ambiguity_confidence=preserve_ambiguity_confidence,
    )
    identity = complete(anchors, files)
    implementation = complete(
        implementation_anchor_scores(sorted(anchors), anchor_reasons), files
    )
    behavior, behavior_evidence, behavior_query = global_behavior_scores(
        bundle, problem
    )
    behavior = complete(behavior, files)
    relation, relation_evidence = anchor_conditioned_trace(
        bundle, anchors, max_depth=3
    )
    relation = complete(relation, files)

    channels = {
        name: complete(base["channels"].get(name, {}), files)
        for name in CHANNEL_NAMES[:3]
    }
    channels.update({
        "identity": identity,
        "implementation": implementation,
        "masked_behavior": behavior,
        "typed_relation": relation,
    })
    rankings = [positive_order(channels[name]) for name in CHANNEL_NAMES]
    order, rrf_scores = reciprocal_rank_fusion(rankings)
    seen = set(order)
    order.extend(name for name in files if name not in seen)
    gold = set(base["gold_files"])
    evidence = dict(base.get("evidence", {}))
    evidence.update({
        "identity": anchor_reasons,
        "implementation": anchor_reasons,
        "masked_behavior": behavior_evidence,
        "typed_relation": relation_evidence,
    })
    return {
        "version": VERSION,
        "instance_id": instance_id,
        "gold_files": sorted(gold),
        "file_count": len(files),
        "candidate_order": order,
        "candidate_topk": order[:50],
        "channels": channels,
        "channel_names": list(CHANNEL_NAMES),
        "rrf_scores": rrf_scores,
        "masked_behavior_query": behavior_query,
        "evidence": evidence,
        "pool_hit": int(bool(set(order[:50]).intersection(gold))),
        "metrics": {
            f"top{k}": int(bool(set(order[:k]).intersection(gold)))
            for k in (1, 3, 5, 10, 20, 40, 50)
        },
    }


def summarize(records: list[dict], failures: list[dict]) -> dict:
    metrics = {
        f"top{k}": sum(r["metrics"][f"top{k}"] for r in records)
        for k in (1, 3, 5, 10, 20, 40, 50)
    }
    return {
        "version": VERSION,
        "instances": len(records),
        "failures": len(failures),
        "pool_hits": sum(r["pool_hit"] for r in records),
        "metrics": metrics,
        "rates": {key: value / max(1, len(records)) for key, value in metrics.items()},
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
        record["instance_id"]: record
        for record in (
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
            record["instance_id"]: record
            for record in (
                json.loads(line)
                for line in records_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
        }
    failures: list[dict] = []
    for position, (instance_id, base) in enumerate(base_records.items(), start=1):
        if instance_id in completed:
            continue
        print(f"[{position}/{len(base_records)}] {instance_id}", flush=True)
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
        if len(ordered) % 20 == 0 or len(ordered) == len(base_records):
            write_outputs(args.output_dir, ordered, failures)
    ordered = [completed[key] for key in base_records if key in completed]
    write_outputs(args.output_dir, ordered, failures)
    print(json.dumps(summarize(ordered, failures), indent=2), flush=True)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
