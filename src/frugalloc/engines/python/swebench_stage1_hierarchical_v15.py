#!/usr/bin/env python3
"""V15: file-first, method-second static fault localization.

The first level ranks repository files using issue/file lexical evidence,
aggregated method evidence, line anchors, and cross-file graph propagation.
The second level ranks methods contrastively inside each file. A soft
hierarchical prior is fused with V13-R evidence, so no fixed per-file quota or
hard file cutoff is used.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import traceback
import warnings
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from swebench_program_graph_v11 import GraphBundle, load_bundle
from swebench_stage1_file_relation_v9 import split_name
from swebench_stage1_interproc_v13a import InterproceduralAnalyzer
from swebench_stage1_multichannel_v14 import (
    callback_registration_channel,
    content_symbol_scores,
    failure_modes,
    method_name_scores,
    query_conditioned_structure,
)
from swebench_stage1_program_graph_v11 import gold_labels, normalize
from swebench_stage1_recall_v13r import (
    RecallConfig,
    base_rank,
    build_features,
    exact_issue_scores,
    method_symbol_index,
    recall_order,
)
from swebench_static_stage1 import dataset_frame, split_identifier


warnings.filterwarnings("ignore", category=SyntaxWarning)

VERSION = "swebench-static-hierarchical-v15"
RANK_CUTOFFS = (1, 3, 5, 10, 20, 50, 100)
FILE_CUTOFFS = (1, 3, 5, 10, 20)

V13R_REFERENCE = RecallConfig(
    name="v13r_reference",
    fallback_seeds=10,
    anchor_limit=400,
    depth=2,
    candidate_pool=100,
    causal_threshold=0.28,
    semantic_threshold=0.55,
    recall_weight=0.18,
    minimum_context=0.40,
    incumbent_bonus=0.03,
)


@dataclass(frozen=True)
class HierarchyConfig:
    name: str
    hierarchy_weight: float
    dynamic_confidence: bool = True
    rrf_k: float = 20.0
    strategy: str = "soft"


@dataclass
class HierarchyFeatures:
    file_order: list[str]
    file_scores: dict[str, float]
    file_evidence: dict[str, dict[str, float]]
    local_scores: list[float]
    hierarchy_scores: list[float]
    name_scores: list[float]
    symbol_scores: list[float]
    causal_scores: list[float]
    structure_scores: list[float]
    callback_scores: list[float]
    file_confidence: float


CONFIGS = (
    HierarchyConfig("v15_off", 0.0),
    HierarchyConfig("v15_w05", 0.05),
    HierarchyConfig("v15_w10", 0.10),
    HierarchyConfig("v15_w18", 0.18),
    HierarchyConfig("v15_w28", 0.28),
    HierarchyConfig("v15_w40", 0.40),
    HierarchyConfig("v15_w60", 0.60),
    HierarchyConfig("v15_w85", 0.85),
    HierarchyConfig("v15_w28_fixed", 0.28, dynamic_confidence=False),
    HierarchyConfig("v15_w40_fixed", 0.40, dynamic_confidence=False),
    HierarchyConfig("v15_gate_w15", 0.15, strategy="file_gate"),
    HierarchyConfig("v15_gate_w30", 0.30, strategy="file_gate"),
    HierarchyConfig("v15_gate_w50", 0.50, strategy="file_gate"),
    HierarchyConfig("v15_gate_w80", 0.80, strategy="file_gate"),
    HierarchyConfig("v15_gate_w120", 1.20, strategy="file_gate"),
)


def method_files(bundle: GraphBundle) -> dict[str, list[int]]:
    result: dict[str, list[int]] = defaultdict(list)
    for idx, method in enumerate(bundle.methods):
        result[method.file].append(idx)
    return dict(result)


def top_aggregate(values: list[float], indices: list[int], limit: int = 3) -> float:
    ranked = sorted((values[idx] for idx in indices), reverse=True)[:limit]
    if not ranked:
        return 0.0
    return ranked[0] + 0.30 * sum(ranked[1:]) / max(1, len(ranked) - 1)


def file_lexical_scores(
    bundle: GraphBundle,
    analyzer: InterproceduralAnalyzer,
) -> tuple[dict[str, float], dict[str, float]]:
    by_file = method_files(bundle)
    issue = (
        analyzer.issue_tokens
        | analyzer.strong_tokens
        | analyzer.method_symbols
    )
    strong = analyzer.strong_tokens | analyzer.method_symbols
    file_tokens: dict[str, set[str]] = {}
    frequency: Counter[str] = Counter()
    for file_name, indices in by_file.items():
        tokens = set(split_identifier(file_name))
        for idx in indices:
            method = bundle.methods[idx]
            tokens.update(split_identifier(method.qualname))
        file_tokens[file_name] = tokens
        frequency.update(tokens)
    file_count = max(1, len(file_tokens))
    lexical_raw: dict[str, float] = {}
    path_raw: dict[str, float] = {}
    for file_name, tokens in file_tokens.items():
        overlap = tokens & issue
        lexical_raw[file_name] = (
            sum(
                (2.0 if token in strong else 1.0)
                * math.log1p(file_count / max(1, frequency[token]))
                for token in overlap
            )
            / math.sqrt(max(3, len(tokens)))
        )
        path_tokens = set(split_identifier(file_name))
        path_raw[file_name] = sum(
            2.5 if token in strong else 1.0
            for token in path_tokens & issue
        ) / math.sqrt(max(2, len(path_tokens)))
    names = list(by_file)
    lexical = dict(zip(names, normalize([lexical_raw[name] for name in names])))
    path = dict(zip(names, normalize([path_raw[name] for name in names])))
    return lexical, path


def cross_file_graph(
    bundle: GraphBundle,
) -> dict[str, list[tuple[str, str, float]]]:
    graph = bundle.repository_graph
    method_count = len(bundle.methods)
    adjacency: dict[str, dict[tuple[str, str], float]] = defaultdict(dict)

    file_node_labels = {
        idx: label
        for idx, (kind, label) in enumerate(zip(graph.node_types, graph.node_labels))
        if kind == "file"
    }
    for source, target in graph.edges.get("imports", ()):
        if source not in file_node_labels or target not in file_node_labels:
            continue
        left, right = file_node_labels[source], file_node_labels[target]
        adjacency[left][(right, "imports")] = 0.64
        adjacency[right][(left, "imported_by")] = 0.22

    call_counts: Counter[tuple[str, str]] = Counter()
    for source, target in graph.edges.get("calls", ()):
        if source >= method_count or target >= method_count:
            continue
        source_file = bundle.methods[source].file
        target_file = bundle.methods[target].file
        if source_file != target_file:
            call_counts[(source_file, target_file)] += 1
    outgoing: Counter[str] = Counter(left for left, _ in call_counts)
    incoming: Counter[str] = Counter(right for _, right in call_counts)
    for (left, right), count in call_counts.items():
        support = math.log1p(count)
        adjacency[left][(right, "calls_into")] = min(
            0.92, 0.54 * support / math.sqrt(max(1, outgoing[left]))
        )
        adjacency[right][(left, "called_from")] = min(
            0.32, 0.20 * support / math.sqrt(max(1, incoming[right]))
        )
    return {
        source: [
            (target, relation, weight)
            for (target, relation), weight in targets.items()
        ]
        for source, targets in adjacency.items()
    }


def propagate_file_scores(
    raw: dict[str, float],
    adjacency: dict[str, list[tuple[str, str, float]]],
) -> tuple[dict[str, float], dict[str, str]]:
    support = {name: 0.0 for name in raw}
    reason = {name: "" for name in raw}
    seeds = sorted(raw, key=lambda name: (-raw[name], name))[:30]
    queue = deque((name, raw[name], 0) for name in seeds if raw[name] >= 0.18)
    best = {(name, 0): raw[name] for name in seeds}
    while queue:
        source, value, depth = queue.popleft()
        if depth >= 2:
            continue
        for target, relation, weight in adjacency.get(source, ()):
            propagated = value * weight * (0.76 ** depth)
            state = (target, depth + 1)
            if propagated <= best.get(state, 0.0):
                continue
            best[state] = propagated
            queue.append((target, propagated, depth + 1))
            if propagated > support.get(target, 0.0):
                support[target] = propagated
                reason[target] = f"{relation}@{depth + 1}"
    names = list(raw)
    normalized = normalize([support[name] for name in names])
    return dict(zip(names, normalized)), reason


def within_file_normalize(
    by_file: dict[str, list[int]],
    values: list[float],
) -> list[float]:
    result = [0.0] * len(values)
    for indices in by_file.values():
        normalized = normalize([values[idx] for idx in indices])
        for idx, value in zip(indices, normalized):
            result[idx] = value
    return result


def build_hierarchy_features(
    bundle: GraphBundle,
    analyzer: InterproceduralAnalyzer,
    exact: list[float],
    causal: list[float],
) -> HierarchyFeatures:
    by_file = method_files(bundle)
    name_scores = method_name_scores(analyzer)
    symbol_scores, _, _ = content_symbol_scores(analyzer)
    structure_scores, _ = query_conditioned_structure(
        bundle,
        analyzer,
        symbol_scores,
        exact,
        failure_modes(analyzer.problem),
    )
    callback_scores, _ = callback_registration_channel(
        bundle, analyzer, symbol_scores, exact
    )
    lexical_file, path_file = file_lexical_scores(bundle, analyzer)
    file_channel = bundle.channels.get("file", [0.0] * len(bundle.methods))
    repository = bundle.channels.get("repository", [0.0] * len(bundle.methods))
    entity = bundle.channels.get("entity", [0.0] * len(bundle.methods))
    line = bundle.channels.get("line", [0.0] * len(bundle.methods))
    pdg = bundle.channels.get("pdg", [0.0] * len(bundle.methods))

    component: dict[str, dict[str, float]] = {}
    raw: dict[str, float] = {}
    for file_name, indices in by_file.items():
        values = {
            "lexical": lexical_file[file_name],
            "path": path_file[file_name],
            "file": max(file_channel[idx] for idx in indices),
            "repository": max(repository[idx] for idx in indices),
            "line": max(line[idx] for idx in indices),
            "name": top_aggregate(name_scores, indices),
            "entity": top_aggregate(entity, indices),
            "causal": top_aggregate(causal, indices),
            "structure": top_aggregate(structure_scores, indices),
        }
        component[file_name] = values
        raw[file_name] = (
            0.19 * values["lexical"]
            + 0.16 * values["path"]
            + 0.17 * values["file"]
            + 0.08 * values["repository"]
            + 0.13 * values["line"]
            + 0.12 * values["name"]
            + 0.07 * values["entity"]
            + 0.06 * values["causal"]
            + 0.02 * values["structure"]
        )

    graph_support, graph_reason = propagate_file_scores(
        raw, cross_file_graph(bundle)
    )
    raw_normalized = dict(zip(raw, normalize(list(raw.values()))))
    file_scores = {
        file_name: 0.84 * raw_normalized[file_name] + 0.16 * graph_support[file_name]
        for file_name in raw
    }
    for file_name in component:
        component[file_name]["graph"] = graph_support[file_name]
        component[file_name]["score"] = file_scores[file_name]
        component[file_name]["graph_reason"] = graph_reason[file_name]
    file_order = sorted(file_scores, key=lambda name: (-file_scores[name], name))

    local_raw = [
        (
            0.18 * name_scores[idx]
            + 0.16 * symbol_scores[idx]
            + 0.18 * causal[idx]
            + 0.18 * structure_scores[idx]
            + 0.05 * callback_scores[idx]
            + 0.10 * entity[idx]
            + 0.08 * pdg[idx]
            + 0.05 * exact[idx]
            + 0.02 * line[idx]
        )
        for idx in range(len(bundle.methods))
    ]
    local_scores = within_file_normalize(by_file, local_raw)
    hierarchy_scores = normalize([
        file_scores[method.file] * (0.16 + 0.84 * local_scores[idx])
        for idx, method in enumerate(bundle.methods)
    ])

    top = [file_scores[name] for name in file_order[:5]]
    if len(top) >= 2:
        margin = top[0] - sum(top[1:]) / len(top[1:])
        confidence = min(1.35, max(0.65, 0.78 + 0.90 * margin))
    else:
        confidence = 1.0
    return HierarchyFeatures(
        file_order=file_order,
        file_scores=file_scores,
        file_evidence=component,
        local_scores=local_scores,
        hierarchy_scores=hierarchy_scores,
        name_scores=name_scores,
        symbol_scores=symbol_scores,
        causal_scores=causal,
        structure_scores=structure_scores,
        callback_scores=callback_scores,
        file_confidence=confidence,
    )


def rank_hierarchical(
    bundle: GraphBundle,
    reference_order: list[int],
    features: HierarchyFeatures,
    config: HierarchyConfig,
) -> tuple[list[int], list[float]]:
    reference_rank = {
        idx: rank for rank, idx in enumerate(reference_order, start=1)
    }
    hierarchy_order = sorted(
        range(len(bundle.methods)),
        key=lambda idx: (
            -features.hierarchy_scores[idx],
            reference_rank[idx],
            bundle.methods[idx].file,
            bundle.methods[idx].start,
        ),
    )
    hierarchy_rank = {
        idx: rank for rank, idx in enumerate(hierarchy_order, start=1)
    }
    confidence = features.file_confidence if config.dynamic_confidence else 1.0
    if config.strategy == "file_gate":
        file_rank = {
            name: rank for rank, name in enumerate(features.file_order, start=1)
        }
        eligible: list[int] = []
        promotion_confidence = [0.0] * len(bundle.methods)
        for idx, method in enumerate(bundle.methods):
            rank = file_rank[method.file]
            if rank > 5:
                continue
            producer_path = (
                features.causal_scores[idx] >= 0.70
                and features.local_scores[idx] >= 0.58
            )
            structure_path = (
                features.structure_scores[idx] >= 0.72
                and features.local_scores[idx] >= 0.42
                and features.name_scores[idx] >= 0.42
            )
            callback_path = (
                features.callback_scores[idx] >= 0.72
                and features.local_scores[idx] >= 0.50
            )
            boundary_path = (
                reference_rank[idx] <= 35
                and rank <= 3
                and features.local_scores[idx] >= 0.42
                and features.name_scores[idx] >= 0.55
            )
            if not (
                producer_path
                or structure_path
                or callback_path
                or boundary_path
            ):
                continue
            promotion_confidence[idx] = (
                0.30 * features.local_scores[idx]
                + 0.20 * features.name_scores[idx]
                + 0.20 * features.causal_scores[idx]
                + 0.20 * features.structure_scores[idx]
                + 0.10 * features.callback_scores[idx]
            ) * (1.0 / math.sqrt(rank))
            eligible.append(idx)
        promotion_order = sorted(
            eligible,
            key=lambda idx: (
                -promotion_confidence[idx],
                reference_rank[idx],
            ),
        )
        promotion_rank = {
            idx: rank for rank, idx in enumerate(promotion_order, start=1)
        }
        scores = [
            1.0 / (config.rrf_k + reference_rank[idx])
            + (
                config.hierarchy_weight
                * confidence
                * promotion_confidence[idx]
                / (config.rrf_k + promotion_rank[idx])
                if idx in promotion_rank
                else 0.0
            )
            for idx in range(len(bundle.methods))
        ]
    else:
        scores = [
            1.0 / (config.rrf_k + reference_rank[idx])
            + (
                config.hierarchy_weight
                * confidence
                * features.hierarchy_scores[idx]
                / (config.rrf_k + hierarchy_rank[idx])
            )
            for idx in range(len(bundle.methods))
        ]
    order = sorted(
        range(len(bundle.methods)),
        key=lambda idx: (
            -scores[idx],
            reference_rank[idx],
            bundle.methods[idx].file,
            bundle.methods[idx].start,
        ),
    )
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


def hit_metrics(order: list[int], bundle: GraphBundle, gold: set[str]) -> dict[str, int]:
    return {
        f"top{k}": int(any(bundle.methods[idx].label in gold for idx in order[:k]))
        for k in RANK_CUTOFFS
    }


def file_hit_metrics(file_order: list[str], gold: set[str]) -> dict[str, int]:
    gold_files = {label.split("::", 1)[0] for label in gold}
    return {
        f"file_top{k}": int(any(name in gold_files for name in file_order[:k]))
        for k in FILE_CUTOFFS
    }


def process_instance(
    row: pd.Series,
    graph_cache: Path,
    configs: tuple[HierarchyConfig, ...],
    metrics_only: bool,
) -> dict:
    instance_id = str(row["instance_id"])
    bundle = load_bundle(graph_cache / f"{instance_id}.pkl.gz")
    problem = str(row["problem_statement"])
    gold = gold_labels(bundle, str(row["patch"]))
    analyzer = InterproceduralAnalyzer(bundle, problem)
    exact = exact_issue_scores(analyzer)
    method_symbols, frequency = method_symbol_index(analyzer)
    reference_features = build_features(
        analyzer, V13R_REFERENCE, exact, method_symbols, frequency
    )
    reference_order, _ = recall_order(bundle, reference_features, V13R_REFERENCE)
    hierarchy = build_hierarchy_features(
        bundle, analyzer, exact, reference_features.causal
    )
    record = {
        "instance_id": instance_id,
        "split": split_name(instance_id),
        "gold_methods": sorted(gold),
        "v13r_reference": hit_metrics(reference_order, bundle, gold),
        "file_metrics": file_hit_metrics(hierarchy.file_order, gold),
        "file_confidence": hierarchy.file_confidence,
        "configs": {},
    }
    for config in configs:
        order, scores = rank_hierarchical(
            bundle, reference_order, hierarchy, config
        )
        result = hit_metrics(order, bundle, gold)
        if not metrics_only:
            positions = {idx: rank for rank, idx in enumerate(order, start=1)}
            gold_indices = [
                idx
                for idx, method in enumerate(bundle.methods)
                if method.label in gold
            ]
            result.update({
                "candidate_methods": [bundle.methods[idx].label for idx in order[:100]],
                "candidate_scores": [scores[idx] for idx in order[:100]],
                "gold_diagnostics": [
                    {
                        "method": bundle.methods[idx].label,
                        "rank": positions[idx],
                        "file_rank": hierarchy.file_order.index(
                            bundle.methods[idx].file
                        ) + 1,
                        "file_score": hierarchy.file_scores[bundle.methods[idx].file],
                        "local_score": hierarchy.local_scores[idx],
                        "hierarchy_score": hierarchy.hierarchy_scores[idx],
                        "name_score": hierarchy.name_scores[idx],
                        "symbol_score": hierarchy.symbol_scores[idx],
                        "causal_score": hierarchy.causal_scores[idx],
                        "structure_score": hierarchy.structure_scores[idx],
                        "callback_score": hierarchy.callback_scores[idx],
                    }
                    for idx in gold_indices
                ],
            })
        record["configs"][config.name] = result
    if not metrics_only:
        record["top_files"] = [
            {
                "rank": rank,
                "file": file_name,
                **hierarchy.file_evidence[file_name],
            }
            for rank, file_name in enumerate(hierarchy.file_order[:20], start=1)
        ]
    return record


def summarize(records: list[dict], names: list[str]) -> dict:
    methods: dict[str, dict[str, int]] = {}
    for name in ["v13r_reference", *names]:
        rows = [
            record["v13r_reference"]
            if name == "v13r_reference"
            else record["configs"][name]
            for record in records
        ]
        methods[name] = {
            "instances": len(rows),
            **{
                f"top{k}": sum(int(row[f"top{k}"]) for row in rows)
                for k in RANK_CUTOFFS
            },
        }
    mappable = [record for record in records if record["gold_methods"]]
    files = {
        "instances": len(records),
        "mappable_instances": len(mappable),
        **{
            f"file_top{k}": sum(
                int(record["file_metrics"][f"file_top{k}"])
                for record in records
            )
            for k in FILE_CUTOFFS
        },
    }
    return {"methods": methods, "files": files}


def selection_key(metrics: dict[str, int], reference: dict[str, int]) -> tuple[int, ...]:
    return (
        metrics["top20"] - reference["top20"],
        metrics["top100"] - reference["top100"],
        metrics["top50"] - reference["top50"],
        metrics["top10"] - reference["top10"],
        metrics["top5"] - reference["top5"],
        metrics["top1"] - reference["top1"],
        metrics["top3"] - reference["top3"],
    )


def write_selected(
    output_dir: Path,
    records: list[dict],
    config: HierarchyConfig,
) -> None:
    rows: list[dict] = []
    for record in records:
        selected = record["configs"][config.name]
        instance_dir = output_dir / "selected" / record["instance_id"]
        instance_dir.mkdir(parents=True, exist_ok=True)
        gold = set(record["gold_methods"])
        with (instance_dir / "candidates.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            fields = ["candidate_id", "final_rank", "method", "fusion_score", "is_gold"]
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for rank, (method, score) in enumerate(
                zip(selected["candidate_methods"], selected["candidate_scores"]),
                start=1,
            ):
                writer.writerow({
                    "candidate_id": f"C{rank}",
                    "final_rank": rank,
                    "method": method,
                    "fusion_score": f"{score:.9f}",
                    "is_gold": int(method in gold),
                })
        manifest = {
            "instance_id": record["instance_id"],
            "split": record["split"],
            "stage1_version": VERSION,
            "config": asdict(config),
            "gold_methods": record["gold_methods"],
            "file_metrics": record["file_metrics"],
            "file_confidence": record["file_confidence"],
            **{key: selected[key] for key in (f"top{k}" for k in RANK_CUTOFFS)},
            "gold_diagnostics": selected["gold_diagnostics"],
            "top_files": record["top_files"],
        }
        (instance_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        rows.append({
            key: value
            for key, value in manifest.items()
            if key not in {
                "config", "gold_methods", "gold_diagnostics",
                "top_files", "file_metrics",
            }
        })
    with (output_dir / "selected" / "summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="SWE-bench/SWE-bench_Lite")
    parser.add_argument("--split", default="test")
    parser.add_argument("--dataset-cache", type=Path, default=Path(".cache/frugalloc/datasets"))
    parser.add_argument("--graph-cache", type=Path, default=Path(".cache/frugalloc/graphs"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--instances-file", type=Path)
    parser.add_argument(
        "--subset", choices=["all", "validation", "heldout"], default="all"
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--metrics-only", action="store_true")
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
    if args.subset != "all":
        frame = frame[
            frame["instance_id"].map(
                lambda instance_id: split_name(str(instance_id)) == args.subset
            )
        ]
    if args.limit > 0:
        frame = frame.head(args.limit)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    records_path = args.output_dir / "records.jsonl"
    records: list[dict] = []
    completed: set[str] = set()
    if args.resume and records_path.exists():
        for line in records_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                records.append(record)
                completed.add(record["instance_id"])
    failures: list[dict] = []
    with records_path.open("a" if args.resume else "w", encoding="utf-8") as output:
        for position, (_, row) in enumerate(frame.iterrows(), start=1):
            instance_id = str(row["instance_id"])
            if instance_id in completed:
                continue
            print(f"[{position}/{len(frame)}] {instance_id}", flush=True)
            try:
                record = process_instance(
                    row, args.graph_cache, CONFIGS, args.metrics_only
                )
            except Exception as exc:
                failures.append({
                    "instance_id": instance_id,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                })
                print(f"  FAILED: {type(exc).__name__}: {exc}", flush=True)
                continue
            records.append(record)
            output.write(json.dumps(record) + "\n")
            output.flush()
            best = max(record["configs"][config.name]["top20"] for config in CONFIGS)
            print(
                f"  fileT5={record['file_metrics']['file_top5']} "
                f"V13R-T20={record['v13r_reference']['top20']} "
                f"best-V15-T20={best}",
                flush=True,
            )

    validation = [record for record in records if record["split"] == "validation"]
    heldout = [record for record in records if record["split"] != "validation"]
    names = [config.name for config in CONFIGS]
    validation_summary = summarize(validation, names)
    heldout_summary = summarize(heldout, names)
    full_summary = summarize(records, names)
    selected = max(
        CONFIGS,
        key=lambda config: selection_key(
            validation_summary["methods"][config.name],
            validation_summary["methods"]["v13r_reference"],
        ),
    )
    report = {
        "version": VERSION,
        "uses_model": False,
        "executes_tests": False,
        "uses_gold_for_ranking": False,
        "selection_split": "validation",
        "instances": len(records),
        "selected_config": asdict(selected),
        "selection_key": selection_key(
            validation_summary["methods"][selected.name],
            validation_summary["methods"]["v13r_reference"],
        ),
        "validation": validation_summary,
        "heldout": heldout_summary,
        "full": full_summary,
        "failures": failures,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    if records and not args.metrics_only:
        write_selected(args.output_dir, records, selected)
    print(json.dumps({
        "selected_config": selected.name,
        "validation_file": validation_summary["files"],
        "validation": validation_summary["methods"][selected.name],
        "validation_reference": validation_summary["methods"]["v13r_reference"],
        "heldout": heldout_summary["methods"][selected.name],
        "heldout_reference": heldout_summary["methods"]["v13r_reference"],
        "failures": len(failures),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
