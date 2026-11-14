#!/usr/bin/env python3
"""Run the full static program-graph Stage 1 without protected rank prefixes."""

from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
import traceback
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from swebench_program_graph_v11 import (
    GRAPH_VERSION,
    GraphBundle,
    MethodRecord,
    build_local_graphs,
    build_repository_graph,
    graph_statistics,
    load_bundle,
    propagate_repository_evidence,
    save_bundle,
)
from swebench_stage1_file_relation_v9 import split_name
from swebench_stage1_static_graph_v10 import extract_line_anchors, source_path_matches
from swebench_static_stage1 import (
    dataset_frame,
    ensure_checkout,
    extract_methods,
    mark_gold,
    rank_methods,
)


@dataclass(frozen=True)
class FusionVariant:
    name: str
    weights: dict[str, float]


VARIANTS = (
    FusionVariant(
        "v11_text_file",
        {"lexical": 1.0, "entity": 1.6, "file": 1.25, "line": 2.0},
    ),
    FusionVariant(
        "v11_repo",
        {"lexical": 1.0, "entity": 1.6, "file": 1.25, "line": 2.0, "repository": 1.0},
    ),
    FusionVariant(
        "v11_pdg",
        {"lexical": 1.0, "entity": 1.6, "file": 1.25, "line": 2.0, "pdg": 1.25},
    ),
    FusionVariant(
        "v11_full",
        {
            "lexical": 1.0,
            "entity": 1.6,
            "file": 1.25,
            "line": 2.0,
            "repository": 1.0,
            "pdg": 1.25,
        },
    ),
    FusionVariant(
        "v11_full_equal",
        {
            "lexical": 1.0,
            "entity": 1.0,
            "file": 1.0,
            "line": 1.0,
            "repository": 1.0,
            "pdg": 1.0,
        },
    ),
    FusionVariant(
        "v11_complete_equal",
        {
            "bm25": 1.0,
            "lexical": 1.0,
            "entity": 1.0,
            "file": 1.0,
            "line": 1.0,
            "repository": 1.0,
            "pdg": 1.0,
        },
    ),
    FusionVariant(
        "v11_complete_pdg125",
        {
            "bm25": 1.0,
            "lexical": 1.0,
            "entity": 1.0,
            "file": 1.0,
            "line": 1.0,
            "repository": 1.0,
            "pdg": 1.25,
        },
    ),
    FusionVariant(
        "v11_complete_bm25_125",
        {
            "bm25": 1.25,
            "lexical": 1.0,
            "entity": 1.0,
            "file": 1.0,
            "line": 1.0,
            "repository": 1.0,
            "pdg": 1.0,
        },
    ),
)


def normalize(values: list[float]) -> list[float]:
    if not values:
        return []
    finite = [value for value in values if math.isfinite(value)]
    if not finite:
        return [0.0] * len(values)
    low = min(finite)
    high = max(finite)
    if high <= low:
        return [0.0] * len(values)
    return [
        (value - low) / (high - low) if math.isfinite(value) else 0.0
        for value in values
    ]


def file_channel(methods) -> list[float]:
    by_file: dict[str, list[int]] = defaultdict(list)
    for idx, method in enumerate(methods):
        by_file[method.file].append(idx)
    file_scores = normalize([
        max(methods[idx].file_score for idx in indices)
        for indices in by_file.values()
    ])
    normalized_file = dict(zip(by_file, file_scores))
    result = [0.0] * len(methods)
    for file_name, indices in by_file.items():
        local = sorted(
            indices,
            key=lambda idx: (
                -(methods[idx].lexical_score + methods[idx].behavior_score + methods[idx].entity_score),
                methods[idx].start,
            ),
        )
        local_rank = {idx: rank for rank, idx in enumerate(local, start=1)}
        for idx in indices:
            result[idx] = (
                0.78 * normalized_file[file_name]
                + 0.22 / math.sqrt(local_rank[idx])
            )
    return result


def line_channel(methods, problem: str) -> list[float]:
    scores = [0.0] * len(methods)
    for path, line, weight, _ in extract_line_anchors(problem):
        for idx, method in enumerate(methods):
            if source_path_matches(method.file, path) and method.start <= line <= method.end:
                scores[idx] = max(scores[idx], weight)
    return scores


def build_bundle(
    instance_id: str,
    repo: Path,
    problem: str,
) -> GraphBundle:
    methods = extract_methods(repo)
    # rank_methods populates independent lexical/entity/file feature fields.
    # Its returned protected ordering is deliberately ignored in V11.
    rank_methods(methods, problem)
    repository_graph, method_nodes = build_repository_graph(repo, methods)
    repository_scores = propagate_repository_evidence(
        repository_graph,
        method_nodes,
        methods,
        problem,
    )
    local_graphs, pdg_scores = build_local_graphs(repo, methods, problem)
    channels = {
        "bm25": normalize([method.baseline_score for method in methods]),
        "lexical": normalize([
            method.lexical_score + method.behavior_score
            for method in methods
        ]),
        "entity": normalize([method.entity_score for method in methods]),
        "file": normalize(file_channel(methods)),
        "line": normalize(line_channel(methods, problem)),
        "repository": normalize(repository_scores),
        "pdg": normalize(pdg_scores),
    }
    records = [
        MethodRecord(
            label=method.label,
            file=method.file,
            qualname=method.qualname,
            signature=method.signature,
            start=method.start,
            end=method.end,
            lines=method.lines,
        )
        for method in methods
    ]
    statistics = graph_statistics(repository_graph, local_graphs)
    statistics["methods"] = len(methods)
    statistics["files"] = len({method.file for method in methods})
    statistics["classes"] = len({
        (method.file, method.class_name)
        for method in methods
        if method.class_name
    })
    return GraphBundle(
        version=GRAPH_VERSION,
        instance_id=instance_id,
        methods=records,
        channels=channels,
        repository_graph=repository_graph,
        local_graphs=local_graphs,
        statistics=statistics,
    )


def add_bm25_channel(bundle: GraphBundle, repo: Path, problem: str) -> None:
    methods = extract_methods(repo)
    rank_methods(methods, problem)
    by_key: dict[tuple[str, int, int], float] = {}
    for method in methods:
        key = (method.label, method.start, method.end)
        by_key[key] = max(by_key.get(key, float("-inf")), method.baseline_score)
    raw = [
        by_key.get((method.label, method.start, method.end), 0.0)
        for method in bundle.methods
    ]
    bundle.channels["bm25"] = normalize(raw)


def channel_rank_maps(bundle: GraphBundle) -> dict[str, dict[int, int]]:
    ranks: dict[str, dict[int, int]] = {}
    for channel, scores in bundle.channels.items():
        order = [
            idx
            for idx in sorted(
                range(len(bundle.methods)),
                key=lambda idx: (
                    -scores[idx],
                    bundle.methods[idx].file,
                    bundle.methods[idx].start,
                    bundle.methods[idx].signature,
                ),
            )
            if scores[idx] > 0
        ]
        ranks[channel] = {
            idx: rank
            for rank, idx in enumerate(order, start=1)
        }
    return ranks


def fuse(bundle: GraphBundle, variant: FusionVariant) -> tuple[list[int], list[float]]:
    rank_maps = channel_rank_maps(bundle)
    scores = [0.0] * len(bundle.methods)
    for idx in range(len(bundle.methods)):
        scores[idx] = sum(
            weight / (60.0 + rank_maps[channel][idx])
            for channel, weight in variant.weights.items()
            if idx in rank_maps[channel]
        )
    order = sorted(
        range(len(bundle.methods)),
        key=lambda idx: (
            -scores[idx],
            bundle.methods[idx].file,
            bundle.methods[idx].start,
            bundle.methods[idx].signature,
        ),
    )
    # A repeated conditional definition may have the same method label and
    # must not consume multiple candidate positions.
    seen: set[str] = set()
    unique: list[int] = []
    duplicates: list[int] = []
    for idx in order:
        label = bundle.methods[idx].label
        if label in seen:
            duplicates.append(idx)
        else:
            seen.add(label)
            unique.append(idx)
    return [*unique, *duplicates], scores


def gold_labels(bundle: GraphBundle, patch: str, repository: Path | None = None) -> set[str]:
    from swebench_static_stage1 import (
        method_touched_by_patch,
        patch_added_old_line_texts,
        patch_changed_old_line_events,
    )

    changed = patch_changed_old_line_events(patch)
    added_texts = patch_added_old_line_texts(patch) if repository is not None else {}
    source_cache: dict[str, list[str] | None] = {}

    def body_insertion_at_method_end(method, line: int) -> bool:
        if repository is None or line != method.end + 1:
            return False
        if method.file not in source_cache:
            try:
                source_cache[method.file] = (repository / method.file).read_text(
                    encoding="utf-8", errors="replace"
                ).splitlines()
            except OSError:
                source_cache[method.file] = None
        source_lines = source_cache[method.file]
        if not source_lines or not 1 <= method.start <= len(source_lines):
            return False
        definition = source_lines[method.start - 1]
        definition_indent = len(definition) - len(definition.lstrip(" \t"))
        for added_line, text in added_texts.get(method.file, ()):
            if added_line != line or not text.strip():
                continue
            indent = len(text) - len(text.lstrip(" \t"))
            stripped = text.lstrip()
            # A body statement after the old final line belongs to this
            # method. A sibling ``def``/``class`` at the same indentation
            # does not, avoiding assignment of a new declaration to the
            # preceding method.
            if indent > definition_indent and not stripped.startswith(
                ("def ", "async def ", "class ")
            ):
                return True
        return False

    return {
        method.label
        for method in bundle.methods
        if method_touched_by_patch(method.start, method.end, changed.get(method.file, []))
        or any(
            body_insertion_at_method_end(method, line)
            for line, kind in changed.get(method.file, [])
            if kind == "add"
        )
    }


def write_variant(
    output_root: Path,
    bundle: GraphBundle,
    variant: FusionVariant,
    order: list[int],
    fusion_scores: list[float],
    gold: set[str],
    top_k: int,
    cache_path: Path,
) -> dict:
    instance_dir = output_root / variant.name / bundle.instance_id
    instance_dir.mkdir(parents=True, exist_ok=True)
    ranked = order[:top_k]
    fields = [
        "candidate_id",
        "final_rank",
        "method",
        "file",
        "start",
        "end",
        "lines",
        "fusion_score",
        *[f"{name}_score" for name in bundle.channels],
        "is_gold",
    ]
    with (instance_dir / "candidates.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for rank, idx in enumerate(ranked, start=1):
            method = bundle.methods[idx]
            row = {
                "candidate_id": f"C{rank}",
                "final_rank": rank,
                "method": method.label,
                "file": method.file,
                "start": method.start,
                "end": method.end,
                "lines": method.lines,
                "fusion_score": f"{fusion_scores[idx]:.9f}",
                "is_gold": int(method.label in gold),
            }
            for name, values in bundle.channels.items():
                row[f"{name}_score"] = f"{values[idx]:.9f}"
            writer.writerow(row)
    hits = {
        f"top{k}": int(any(bundle.methods[idx].label in gold for idx in ranked[:k]))
        for k in (1, 3, 5, 10, 20, 50, 100)
        if k <= top_k
    }
    manifest = {
        "instance_id": bundle.instance_id,
        "split": split_name(bundle.instance_id),
        "stage1_version": GRAPH_VERSION,
        "fusion_variant": variant.name,
        "fusion_weights": variant.weights,
        "protected_prefix": 0,
        "forced_promotions": 0,
        "method_count": len(bundle.methods),
        "gold_methods": sorted(gold),
        "graph_cache": str(cache_path),
        "graph_statistics": bundle.statistics,
        **hits,
    }
    (instance_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    return manifest


def process(row: pd.Series, args: argparse.Namespace) -> dict[str, dict]:
    instance_id = str(row["instance_id"])
    cache_path = args.graph_cache / f"{instance_id}.pkl.gz"
    bundle = None
    repo = None
    if cache_path.exists() and not args.rebuild_cache:
        try:
            bundle = load_bundle(cache_path)
        except (OSError, EOFError, ValueError, pickle.UnpicklingError):
            cache_path.unlink(missing_ok=True)
    if bundle is None:
        repo = ensure_checkout(str(row["repo"]), str(row["base_commit"]), args.repo_cache)
        bundle = build_bundle(instance_id, repo, str(row["problem_statement"]))
        save_bundle(bundle, cache_path)
    elif "bm25" not in bundle.channels:
        repo = ensure_checkout(str(row["repo"]), str(row["base_commit"]), args.repo_cache)
        add_bm25_channel(bundle, repo, str(row["problem_statement"]))
        save_bundle(bundle, cache_path)
    gold = gold_labels(bundle, str(row["patch"]))
    selected = {
        variant.name: variant
        for variant in VARIANTS
        if not args.variants or variant.name in args.variants
    }
    if args.variants:
        unknown = set(args.variants) - set(selected)
        if unknown:
            raise ValueError(f"Unknown variants: {sorted(unknown)}")
    result: dict[str, dict] = {}
    for variant in selected.values():
        order, fusion_scores = fuse(bundle, variant)
        result[variant.name] = write_variant(
            args.output_dir,
            bundle,
            variant,
            order,
            fusion_scores,
            gold,
            args.top_k,
            cache_path,
        )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="SWE-bench/SWE-bench_Lite")
    parser.add_argument("--split", default="test")
    parser.add_argument("--instances-file", type=Path)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--repo-cache", type=Path, default=Path(".cache/frugalloc/repos"))
    parser.add_argument("--dataset-cache", type=Path, default=Path(".cache/frugalloc/datasets"))
    parser.add_argument("--graph-cache", type=Path, default=Path(".cache/frugalloc/graphs"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--variants", nargs="*", default=[])
    parser.add_argument("--rebuild-cache", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    frame = dataset_frame(args.dataset, args.split, args.dataset_cache)
    if args.instances_file:
        wanted = {
            line.strip().lstrip("\ufeff")
            for line in args.instances_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        frame = frame[frame["instance_id"].isin(wanted)]
    if args.limit > 0:
        frame = frame.head(args.limit)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.graph_cache.mkdir(parents=True, exist_ok=True)
    summaries: dict[str, list[dict]] = defaultdict(list)
    failures: list[dict] = []
    for position, (_, row) in enumerate(frame.iterrows(), start=1):
        instance_id = str(row["instance_id"])
        print(f"[{position}/{len(frame)}] {instance_id}", flush=True)
        try:
            result = process(row, args)
        except Exception as exc:
            failure = {
                "instance_id": instance_id,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
            failures.append(failure)
            print(f"FAILED {instance_id}: {failure['error']}", flush=True)
            continue
        for name, summary in result.items():
            summaries[name].append(summary)
            stats = summary["graph_statistics"]
            print(
                f"  {name}: T20={summary.get('top20', 0)} "
                f"repo={stats['repository_nodes']}n/{stats['repository_edges']}e "
                f"pdg={stats['local_method_graphs']}m "
                f"cfg={stats['cfg_edges']} cdg={stats['cdg_edges']} ddg={stats['ddg_edges']}",
                flush=True,
            )
    for name, rows in summaries.items():
        path = args.output_dir / name / "summary.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        flat_rows = [
            {
                key: value
                for key, value in row.items()
                if key not in {"fusion_weights", "gold_methods", "graph_statistics"}
            }
            for row in rows
        ]
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(flat_rows[0]))
            writer.writeheader()
            writer.writerows(flat_rows)
    (args.output_dir / "failures.json").write_text(
        json.dumps(failures, indent=2),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
