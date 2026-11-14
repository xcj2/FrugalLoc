#!/usr/bin/env python3
"""Evaluate a static file-first and relation-aware SWE-bench Stage 1 variant."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from swebench_static_stage1 import (
    Method,
    build_typed_namespace_graph,
    collect_history_evidence,
    dataset_frame,
    ensure_checkout,
    extract_issue_signals,
    extract_methods,
    mark_gold,
    rank_methods,
)


CANONICAL_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


@dataclass(frozen=True)
class Config:
    name: str
    fixed_head: int
    file_breadth: int
    relation_weight: float
    alias_weight: float


CONFIGS = (
    Config("h10_f5", 10, 5, 1.0, 1.0),
    Config("h5_f8", 5, 8, 1.0, 1.0),
    Config("h3_f10", 3, 10, 1.0, 1.0),
    Config("h3_f10_relaxed", 3, 10, 1.35, 1.35),
)


def canonical(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def issue_aliases(problem: str) -> set[str]:
    aliases = {canonical(value) for value in CANONICAL_RE.findall(problem)}
    aliases.update(canonical(value) for value in re.findall(r"`([^`]+)`", problem))
    return {value for value in aliases if len(value) >= 3}


def semantic_alias_scores(methods: list[Method], problem: str) -> list[float]:
    issue_keys = issue_aliases(problem)
    method_keys = []
    frequency: Counter[str] = Counter()
    for method in methods:
        keys = {
            canonical(value)
            for value in (*method.semantic_keys, *method.dispatch_keys)
            if len(canonical(value)) >= 3
        }
        method_keys.append(keys)
        frequency.update(keys)
    count = max(1, len(methods))
    scores = []
    for keys in method_keys:
        score = sum(
            min(8.0, math.log1p(count / max(1, frequency[key])))
            for key in keys & issue_keys
        )
        scores.append(score)
    return scores


def relation_scores(methods: list[Method], base_order: list[Method], alias_scores: list[float]) -> list[float]:
    relations = build_typed_namespace_graph(methods)
    index = {id(method): idx for idx, method in enumerate(methods)}
    base_indices = [index[id(method)] for method in base_order]
    base_rank = {idx: rank for rank, idx in enumerate(base_indices, start=1)}
    scores = [0.0 for _ in methods]
    seeds = set(base_indices[:15])
    alias_order = sorted(range(len(methods)), key=lambda idx: (-alias_scores[idx], base_rank[idx]))
    seeds.update(idx for idx in alias_order[:10] if alias_scores[idx] > 0)
    for seed in seeds:
        strength = 1.0 / math.sqrt(max(1, base_rank.get(seed, 30)))
        for target in relations.callees[seed]:
            scores[target] = max(scores[target], 1.15 * strength)
        for target in relations.callers[seed]:
            scores[target] = max(scores[target], 0.55 * strength)
        for target in relations.field_definers[seed]:
            scores[target] = max(scores[target], 1.65 * strength)
        for target in relations.field_users[seed]:
            scores[target] = max(scores[target], 0.80 * strength)
        for target in relations.shared_state[seed]:
            scores[target] = max(scores[target], 0.35 * strength)
        for target in relations.same_class[seed]:
            scores[target] = max(scores[target], 0.18 * strength)
    return scores


def gated_relation_scores(methods: list[Method], base_order: list[Method]) -> tuple[list[float], list[float]]:
    """Return high-precision field-definition and direct-callee evidence."""
    relations = build_typed_namespace_graph(methods)
    index = {id(method): idx for idx, method in enumerate(methods)}
    field_scores = [0.0 for _ in methods]
    call_scores = [0.0 for _ in methods]
    for rank, method in enumerate(base_order[:10], start=1):
        seed = index[id(method)]
        strength = 1.0 / math.sqrt(rank)
        for target in relations.field_definers[seed]:
            field_scores[target] = max(field_scores[target], strength)
        for target in relations.callees[seed]:
            if methods[target].file == method.file:
                call_scores[target] = max(call_scores[target], strength)
    return field_scores, call_scores


def gated_orders(
    methods: list[Method],
    base_order: list[Method],
    alias_scores: list[float],
) -> dict[str, list[Method]]:
    index = {id(method): idx for idx, method in enumerate(methods)}
    base_indices = [index[id(method)] for method in base_order]
    base_rank = rank_map(base_indices)
    field_scores, call_scores = gated_relation_scores(methods, base_order)
    specs = (
        ("g15_alias2", 15, 2, False, False),
        ("g10_alias_field3", 10, 3, True, False),
        ("g5_alias_field3", 5, 3, True, False),
        ("g3_alias_field3", 3, 3, True, False),
        ("g10_alias_field_call3", 10, 3, True, True),
    )
    results = {}
    for name, fixed_head, limit, use_field, use_call in specs:
        eligible = []
        for idx in range(len(methods)):
            alias = alias_scores[idx]
            field = field_scores[idx] if use_field else 0.0
            call = call_scores[idx] if use_call else 0.0
            if alias < 3.5 and field < 0.70 and call < 0.70:
                continue
            eligible.append(idx)
        eligible.sort(key=lambda idx: (
            -(0.22 * alias_scores[idx] + 1.45 * field_scores[idx] + 0.75 * call_scores[idx]),
            base_rank[idx],
        ))
        head = base_indices[:fixed_head]
        selected = list(head)
        selected_set = set(selected)
        promoted = 0
        for idx in eligible:
            if idx in selected_set:
                continue
            selected.append(idx)
            selected_set.add(idx)
            promoted += 1
            if promoted >= limit:
                break
        for idx in base_indices:
            if len(selected) >= 20:
                break
            if idx not in selected_set:
                selected.append(idx)
                selected_set.add(idx)
        remainder = [idx for idx in base_indices if idx not in selected_set]
        results[name] = [methods[idx] for idx in [*selected, *remainder]]
    return results


def rank_map(order: list[int]) -> dict[int, int]:
    return {idx: rank for rank, idx in enumerate(order, start=1)}


def finalize_base_order(methods: list[Method], raw_order: list[Method]) -> list[Method]:
    """Reproduce the v7 tail-RRF finalizer before applying v9 exploration."""
    pool = raw_order[:100]
    fixed = pool[:10]
    fixed_ids = {id(method) for method in fixed}
    metric_getters = [
        lambda method: method.stable_score,
        lambda method: method.graph_score,
        lambda method: method.local_score,
    ]
    if any(method.history_score > 0 for method in pool):
        metric_getters.append(lambda method: method.history_score)
    rank_maps = []
    for getter in metric_getters:
        order = sorted(pool, key=lambda method: (-getter(method), method.file, method.start))
        rank_maps.append({id(method): rank for rank, method in enumerate(order, start=1)})
    tail = [method for method in pool if id(method) not in fixed_ids]
    tail.sort(key=lambda method: (
        -sum(1.0 / (60.0 + ranks[id(method)]) for ranks in rank_maps),
        -method.stable_score,
        method.file,
        method.start,
    ))
    selected = [*fixed, *tail[:10]]
    selected_ids = {id(method) for method in selected}
    return [*selected, *(method for method in raw_order if id(method) not in selected_ids)]


def candidate_orders(methods: list[Method], problem: str, base_order: list[Method]) -> dict[str, list[Method]]:
    index = {id(method): idx for idx, method in enumerate(methods)}
    base_indices = [index[id(method)] for method in base_order]
    base_ranks = rank_map(base_indices)
    alias_scores = semantic_alias_scores(methods, problem)
    relation = relation_scores(methods, base_order, alias_scores)
    by_file: dict[str, list[int]] = defaultdict(list)
    for idx, method in enumerate(methods):
        by_file[method.file].append(idx)

    file_views = [
        sorted(by_file, key=lambda name: (-max(methods[idx].file_rank_score for idx in by_file[name]), name)),
        sorted(by_file, key=lambda name: (min(base_ranks[idx] for idx in by_file[name]), name)),
        sorted(by_file, key=lambda name: (-max(alias_scores[idx] for idx in by_file[name]), name)),
        sorted(by_file, key=lambda name: (-max(relation[idx] for idx in by_file[name]), name)),
    ]
    file_rank_maps = [{name: rank for rank, name in enumerate(order, start=1)} for order in file_views]
    file_score = {
        name: (
            1.7 / (8.0 + file_rank_maps[0][name])
            + 1.0 / (12.0 + file_rank_maps[1][name])
            + (1.2 / (8.0 + file_rank_maps[2][name]) if max(alias_scores[idx] for idx in by_file[name]) > 0 else 0.0)
            + (1.0 / (10.0 + file_rank_maps[3][name]) if max(relation[idx] for idx in by_file[name]) > 0 else 0.0)
        )
        for name in by_file
    }
    file_order = sorted(by_file, key=lambda name: (-file_score[name], name))
    file_rank = {name: rank for rank, name in enumerate(file_order, start=1)}

    results = gated_orders(methods, base_order, alias_scores)
    for config in CONFIGS:
        local_orders: dict[str, list[int]] = {}
        local_rank: dict[int, int] = {}
        for file_name, indices in by_file.items():
            local_views = [
                sorted(indices, key=lambda idx: base_ranks[idx]),
                sorted(indices, key=lambda idx: (-methods[idx].local_score, methods[idx].start)),
                sorted(indices, key=lambda idx: (-alias_scores[idx], base_ranks[idx])),
                sorted(indices, key=lambda idx: (-relation[idx], base_ranks[idx])),
            ]
            local_maps = [rank_map(order) for order in local_views]
            order = sorted(
                indices,
                key=lambda idx: (
                    -(
                        1.0 / (8.0 + local_maps[0][idx])
                        + 1.2 / (6.0 + local_maps[1][idx])
                        + (config.alias_weight / (4.0 + local_maps[2][idx]) if alias_scores[idx] > 0 else 0.0)
                        + (config.relation_weight / (5.0 + local_maps[3][idx]) if relation[idx] > 0 else 0.0)
                    ),
                    base_ranks[idx],
                ),
            )
            local_orders[file_name] = order
            for rank, idx in enumerate(order, start=1):
                local_rank[idx] = rank

        exploration = sorted(
            range(len(methods)),
            key=lambda idx: (
                -(
                    2.8 / (8.0 + file_rank[methods[idx].file])
                    + 2.2 / (4.0 + local_rank[idx])
                    + config.alias_weight * 0.09 * alias_scores[idx]
                    + config.relation_weight * 0.16 * relation[idx]
                ),
                base_ranks[idx],
            ),
        )
        head = base_indices[:config.fixed_head]
        required = set(head)
        for file_name in file_order[:config.file_breadth]:
            if local_orders[file_name]:
                required.add(local_orders[file_name][0])
        for file_name in file_order[: min(3, config.file_breadth)]:
            if len(local_orders[file_name]) > 1:
                required.add(local_orders[file_name][1])
        slots = 20 - len(head)
        required_tail = [idx for idx in exploration if idx in required and idx not in head]
        if len(required_tail) > slots:
            required_tail = required_tail[:slots]
        selected = [*head, *required_tail]
        selected_set = set(selected)
        for idx in exploration:
            if len(selected) >= 20:
                break
            if idx not in selected_set:
                selected.append(idx)
                selected_set.add(idx)
        # Preserve the proven v7 order outside Top20. Exploration should alter
        # the decision pool, not replace the entire stable Top100 tail.
        remainder = [idx for idx in base_indices if idx not in selected_set]
        remainder_set = set(remainder)
        remainder.extend(idx for idx in exploration if idx not in selected_set and idx not in remainder_set)
        results[config.name] = [methods[idx] for idx in [*selected, *remainder]]
    return results


def split_name(instance_id: str) -> str:
    digest = hashlib.sha256(f"file-relation-v9|{instance_id}".encode()).digest()
    return "validation" if int.from_bytes(digest[:4], "big") % 3 == 0 else "heldout"


def write_instance(output: Path, instance_id: str, methods: list[Method], gold: list[str], unmapped: list[str]) -> dict:
    instance_dir = output / instance_id
    instance_dir.mkdir(parents=True, exist_ok=True)
    ranked = methods[:100]
    fields = [
        "candidate_id", "final_rank", "method", "file", "start", "end", "lines",
        "file_rank_score", "local_score", "graph_score", "history_score", "stable_score", "is_gold",
    ]
    with (instance_dir / "candidates.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for rank, method in enumerate(ranked, start=1):
            writer.writerow({
                "candidate_id": f"C{rank}", "final_rank": rank, "method": method.label,
                "file": method.file, "start": method.start, "end": method.end, "lines": method.lines,
                "file_rank_score": f"{method.file_rank_score:.6f}",
                "local_score": f"{method.local_score:.6f}", "graph_score": f"{method.graph_score:.6f}",
                "history_score": f"{method.history_score:.6f}",
                "stable_score": f"{method.stable_score:.6f}", "is_gold": int(method.is_gold),
            })
    hits = {f"top{k}": int(any(method.is_gold for method in ranked[:k])) for k in (1, 3, 5, 10, 20, 50, 100)}
    payload = {
        "instance_id": instance_id, "split": split_name(instance_id), **hits,
        "gold_methods": gold, "unmapped_patch_files": unmapped,
    }
    (instance_dir / "manifest.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def process(row: pd.Series, args: argparse.Namespace) -> dict[str, dict]:
    instance_id = str(row["instance_id"])
    repo = ensure_checkout(str(row["repo"]), str(row["base_commit"]), args.repo_cache)
    methods = extract_methods(repo)
    gold, unmapped = mark_gold(methods, str(row["patch"]))
    git_repo = args.repo_cache / str(row["repo"]).replace("/", "__")
    history = collect_history_evidence(git_repo, str(row["base_commit"]), str(row["problem_statement"]), args.history_commits)
    raw_order = rank_methods(methods, str(row["problem_statement"]), history)
    base_order = finalize_base_order(methods, raw_order)
    orders = candidate_orders(methods, str(row["problem_statement"]), base_order)
    orders["base_v7_rebuilt"] = base_order
    return {
        name: write_instance(args.output_dir / name, instance_id, order, gold, unmapped)
        for name, order in orders.items()
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="SWE-bench/SWE-bench_Lite")
    parser.add_argument("--split", default="test")
    parser.add_argument("--instances-file", type=Path)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--repo-cache", type=Path, default=Path(".cache/frugalloc/repos"))
    parser.add_argument("--dataset-cache", type=Path, default=Path(".cache/frugalloc/datasets"))
    parser.add_argument("--history-commits", type=int, default=600)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    frame = dataset_frame(args.dataset, args.split, args.dataset_cache)
    if args.instances_file:
        wanted = {line.strip() for line in args.instances_file.read_text(encoding="utf-8").splitlines() if line.strip()}
        frame = frame[frame["instance_id"].isin(wanted)]
    frame = frame.iloc[args.shard_index::args.shard_count]
    if args.limit > 0:
        frame = frame.head(args.limit)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summaries: dict[str, list[dict]] = defaultdict(list)
    for position, (_, row) in enumerate(frame.iterrows(), start=1):
        print(f"[{position}/{len(frame)}] {row['instance_id']}", flush=True)
        result = process(row, args)
        for name, summary in result.items():
            summaries[name].append(summary)
    for name, rows in summaries.items():
        with (args.output_dir / name / f"summary_shard{args.shard_index}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
