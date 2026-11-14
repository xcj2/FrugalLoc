#!/usr/bin/env python3
"""V13-R: recall-first, evidence-gated static Stage 1.

The ranker combines direct issue anchors, query-conditioned interprocedural
backward slices, and rare-symbol feedback. Gold patches are used only after
ranking for evaluation. No model or test execution is involved.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import traceback
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from swebench_program_graph_v11 import GraphBundle, load_bundle
from swebench_stage1_file_relation_v9 import split_name
from swebench_stage1_interproc_v13a import (
    BASE_VARIANT,
    InterproceduralAnalyzer,
    MethodEvidence,
    backward_slice,
)
from swebench_stage1_program_graph_v11 import fuse, gold_labels, normalize
from swebench_static_stage1 import (
    HistoryEvidence,
    collect_history_evidence,
    dataset_frame,
    split_identifier,
)


VERSION = "swebench-static-recall-v13r"


@dataclass(frozen=True)
class RecallConfig:
    name: str
    fallback_seeds: int
    anchor_limit: int
    depth: int
    candidate_pool: int
    causal_threshold: float
    semantic_threshold: float
    recall_weight: float
    minimum_context: float = 0.45
    incumbent_bonus: float = 0.0
    direct_anchor_weight: float = 0.0
    scoring_mode: str = "linear"
    diversity_penalty: float = 0.0
    callable_references: bool = False
    global_promotion_bonus: float = 0.0


@dataclass
class RecallFeatures:
    causal: list[float]
    semantic: list[float]
    context: list[float]
    exact: list[float]
    feedback: list[float]
    qualified: list[bool]
    evidence: list[MethodEvidence]
    rare_symbols: list[str]
    anchors: int


def terminal_symbol(value: str) -> str:
    return value.rsplit(".", 1)[-1].lower()


def base_rank(bundle: GraphBundle) -> tuple[list[int], list[float], dict[int, int]]:
    order, raw = fuse(bundle, BASE_VARIANT)
    return order, normalize(raw), {idx: rank for rank, idx in enumerate(order, start=1)}


def add_history_channel(
    bundle: GraphBundle,
    history: HistoryEvidence,
) -> None:
    line = bundle.channels.get("line", [0.0] * len(bundle.methods))
    entity = bundle.channels.get("entity", [0.0] * len(bundle.methods))
    source_files = {
        method.file
        for idx, method in enumerate(bundle.methods)
        if line[idx] > 0 or entity[idx] >= 0.70
    }
    cochange_support: dict[str, float] = defaultdict(float)
    for source in source_files:
        for target, value in history.cochange.get(source, {}).items():
            cochange_support[target] = max(cochange_support[target], value)
    raw = [
        (
            0.62 * history.file_message_score.get(method.file, 0.0)
            + 0.23 * history.file_change_score.get(method.file, 0.0)
            + 0.15 * cochange_support.get(method.file, 0.0)
        )
        for method in bundle.methods
    ]
    bundle.channels["history"] = normalize(raw)


def exact_issue_scores(
    analyzer: InterproceduralAnalyzer,
) -> list[float]:
    issue_symbols = analyzer.strong_tokens | analyzer.method_symbols
    values: list[float] = []
    for method in analyzer.bundle.methods:
        tokens = set(split_identifier(
            f"{method.file} {method.qualname} {method.signature}"
        ))
        overlap = tokens & issue_symbols
        values.append(min(1.0, len(overlap) / 2.0))
    return values


def method_symbol_index(
    analyzer: InterproceduralAnalyzer,
) -> tuple[list[set[str]], Counter[str]]:
    method_symbols: list[set[str]] = [set() for _ in analyzer.bundle.methods]
    document_frequency: Counter[str] = Counter()
    for method_index, graph in analyzer.graphs.items():
        values: set[str] = set()
        for names in graph.definitions.values():
            values.update(terminal_symbol(name) for name in names)
        for names in graph.uses.values():
            values.update(terminal_symbol(name) for name in names)
        values.update(split_identifier(analyzer.bundle.methods[method_index].qualname))
        values = {
            symbol
            for symbol in values
            if len(symbol) >= 4
            and symbol not in {"self", "args", "kwargs", "none", "true", "false"}
        }
        method_symbols[method_index] = values
        document_frequency.update(values)
    return method_symbols, document_frequency


def anchor_indices(
    analyzer: InterproceduralAnalyzer,
    config: RecallConfig,
    order: list[int],
    exact: list[float],
) -> tuple[list[int], dict[int, float]]:
    bundle = analyzer.bundle
    line = bundle.channels.get("line", [0.0] * len(bundle.methods))
    entity = bundle.channels.get("entity", [0.0] * len(bundle.methods))
    pdg = bundle.channels.get("pdg", [0.0] * len(bundle.methods))
    lexical = bundle.channels.get("lexical", [0.0] * len(bundle.methods))
    bm25 = bundle.channels.get("bm25", [0.0] * len(bundle.methods))
    history = bundle.channels.get("history", [0.0] * len(bundle.methods))
    base_position = {idx: rank for rank, idx in enumerate(order, start=1)}
    candidates = set(order[:config.fallback_seeds])
    candidates.update(
        idx
        for idx in range(len(bundle.methods))
        if line[idx] > 0
        or exact[idx] > 0
        or entity[idx] >= 0.55
        or pdg[idx] >= 0.70
        or (
            history[idx] >= 0.72
            and max(entity[idx], lexical[idx], bm25[idx]) >= 0.45
        )
    )
    strengths: dict[int, float] = {}
    for idx in candidates:
        direct_score = max(analyzer.direct_roots(idx).values(), default=0.0)
        rank_signal = 1.0 / math.sqrt(base_position[idx])
        strength = max(
            direct_score,
            line[idx],
            exact[idx],
            0.80 * entity[idx],
            0.72 * pdg[idx],
            0.45 * lexical[idx],
            0.76 * history[idx],
            rank_signal if base_position[idx] <= config.fallback_seeds else 0.0,
        )
        has_direct_anchor = (
            direct_score >= 0.35
            or line[idx] > 0
            or exact[idx] > 0
            or base_position[idx] <= config.fallback_seeds
            or (
                history[idx] >= 0.72
                and max(entity[idx], lexical[idx], bm25[idx]) >= 0.45
            )
        )
        if has_direct_anchor:
            strengths[idx] = strength
    ranked = sorted(
        strengths,
        key=lambda idx: (
            -strengths[idx],
            base_position[idx],
            bundle.methods[idx].file,
            bundle.methods[idx].start,
        ),
    )
    ranked = ranked[:config.anchor_limit]
    return ranked, {idx: strengths[idx] for idx in ranked}


def causal_evidence(
    analyzer: InterproceduralAnalyzer,
    anchors: list[int],
    strengths: dict[int, float],
    depth: int,
    exact: list[float] | None = None,
    direct_anchor_weight: float = 0.0,
    callable_references: bool = False,
) -> tuple[list[float], list[MethodEvidence], dict[int, dict[int, float]]]:
    evidence = [MethodEvidence() for _ in analyzer.bundle.methods]
    source_contributions: dict[int, dict[int, float]] = defaultdict(dict)
    if direct_anchor_weight > 0:
        exact = exact or [0.0] * len(analyzer.bundle.methods)
        line = analyzer.bundle.channels.get(
            "line",
            [0.0] * len(analyzer.bundle.methods),
        )
        for idx in anchors:
            direct_score = max(analyzer.direct_roots(idx).values(), default=0.0)
            anchor_score = max(exact[idx], line[idx], direct_score)
            if exact[idx] < 0.5 and line[idx] <= 0 and direct_score < 0.5:
                continue
            seeded = direct_anchor_weight * anchor_score
            source_contributions[idx][idx] = seeded
            evidence[idx] = MethodEvidence(
                score=seeded,
                direct_score=direct_score,
                best_relation="direct_issue_anchor",
                source_method=idx,
                statement="",
                depth=0,
            )
    queue = deque((idx, strengths[idx], 0, idx) for idx in anchors)
    best_state = {
        (idx, 0, idx): strengths[idx]
        for idx in anchors
    }
    while queue:
        source, value, current_depth, anchor = queue.popleft()
        if current_depth >= depth:
            continue
        dependencies = analyzer.dependencies(
            source,
            allow_fallback=current_depth > 0 or source in anchors[:10],
            allow_callable_references=callable_references,
        )
        for dependency in dependencies:
            propagated = value * dependency.weight * (0.84 ** current_depth)
            next_depth = current_depth + 1
            state = (dependency.target, next_depth, anchor)
            if propagated <= best_state.get(state, 0.0):
                continue
            best_state[state] = propagated
            queue.append((dependency.target, propagated, next_depth, anchor))
            source_contributions[dependency.target][anchor] = max(
                source_contributions[dependency.target].get(anchor, 0.0),
                propagated,
            )
            if propagated > evidence[dependency.target].score:
                evidence[dependency.target] = MethodEvidence(
                    score=propagated,
                    direct_score=max(
                        analyzer.direct_roots(dependency.target).values(),
                        default=0.0,
                    ),
                    best_relation=dependency.relation,
                    source_method=source,
                    statement=dependency.statement,
                    depth=next_depth,
                )
    return normalize([item.score for item in evidence]), evidence, source_contributions


def rare_symbol_feedback(
    analyzer: InterproceduralAnalyzer,
    anchors: list[int],
    strengths: dict[int, float],
    method_symbols: list[set[str]],
    frequency: Counter[str],
) -> tuple[list[float], list[str]]:
    support: dict[str, float] = defaultdict(float)
    anchor_count: Counter[str] = Counter()
    method_count = len(analyzer.bundle.methods)
    maximum_frequency = max(5, int(math.sqrt(method_count) / 4))

    for method_index in anchors:
        graph = analyzer.graphs.get(method_index)
        if graph is None:
            continue
        roots = analyzer.direct_roots(method_index)
        if not roots:
            continue
        sliced = backward_slice(graph, roots, max_depth=3)
        symbols = {
            terminal_symbol(name)
            for node in sliced
            for name in (
                *graph.definitions.get(node, ()),
                *graph.uses.get(node, ()),
            )
        }
        symbols = {
            symbol
            for symbol in symbols
            if len(symbol) >= 4
            and 1 < frequency.get(symbol, 0) <= maximum_frequency
            and symbol not in {"self", "args", "kwargs", "value", "result", "object"}
        }
        for symbol in symbols:
            anchor_count[symbol] += 1
            idf = math.log((method_count + 1) / (frequency[symbol] + 1))
            support[symbol] = max(support[symbol], strengths[method_index] * idf)

    # A symbol needs either two independent anchors or an exact issue mention.
    issue_tokens = analyzer.issue_tokens | analyzer.strong_tokens
    selected = {
        symbol: value
        for symbol, value in support.items()
        if anchor_count[symbol] >= 2 or symbol in issue_tokens
    }
    raw = [
        max((selected.get(symbol, 0.0) for symbol in symbols), default=0.0)
        for symbols in method_symbols
    ]
    return normalize(raw), [
        symbol
        for symbol, _ in sorted(selected.items(), key=lambda item: (-item[1], item[0]))
    ]


def build_features(
    analyzer: InterproceduralAnalyzer,
    config: RecallConfig,
    exact: list[float],
    method_symbols: list[set[str]],
    frequency: Counter[str],
) -> RecallFeatures:
    bundle = analyzer.bundle
    order, _, _ = base_rank(bundle)
    anchors, strengths = anchor_indices(analyzer, config, order, exact)
    causal, evidence, source_contributions = causal_evidence(
        analyzer,
        anchors,
        strengths,
        config.depth,
        exact,
        config.direct_anchor_weight,
        config.callable_references,
    )
    feedback, rare_symbols = rare_symbol_feedback(
        analyzer,
        anchors,
        strengths,
        method_symbols,
        frequency,
    )
    semantic = [
        max(
            bundle.channels["entity"][idx],
            bundle.channels["pdg"][idx],
            0.72 * bundle.channels["lexical"][idx],
            exact[idx],
        )
        for idx in range(len(bundle.methods))
    ]
    history = bundle.channels.get("history", [0.0] * len(bundle.methods))
    context = [
        max(
            bundle.channels["file"][idx],
            bundle.channels["repository"][idx],
            history[idx],
        )
        for idx in range(len(bundle.methods))
    ]
    for idx, sources in source_contributions.items():
        if len(sources) >= 2 and evidence[idx].best_relation:
            evidence[idx].best_relation += "+multi_source"
    return RecallFeatures(
        causal=causal,
        semantic=semantic,
        context=context,
        exact=exact,
        feedback=feedback,
        qualified=[False] * len(bundle.methods),
        evidence=evidence,
        rare_symbols=rare_symbols,
        anchors=len(anchors),
    )


def qualified_candidates(
    features: RecallFeatures,
    config: RecallConfig,
) -> list[bool]:
    qualified: list[bool] = []
    for idx in range(len(features.causal)):
        causal_ok = features.causal[idx] >= config.causal_threshold
        semantic_ok = features.semantic[idx] >= config.semantic_threshold
        context_ok = features.context[idx] >= 0.52
        feedback_ok = features.feedback[idx] >= 0.50
        locality_ok = (
            features.context[idx] >= config.minimum_context
            or features.exact[idx] >= 1.0
        )
        independent_sources = "multi_source" in features.evidence[idx].best_relation
        qualified.append(
            (
                causal_ok
                and locality_ok
                and (semantic_ok or context_ok or feedback_ok)
                and (
                    independent_sources
                    or features.exact[idx] > 0
                    or feedback_ok
                    or features.semantic[idx] >= 0.78
                )
            )
            or (
                features.feedback[idx] >= 0.72
                and semantic_ok
                and context_ok
            )
        )
    return qualified


def recall_scores(
    features: RecallFeatures,
    qualified: list[bool],
    mode: str = "linear",
) -> list[float]:
    if mode == "lane_rrf":
        lanes = [
            [
                features.causal[idx]
                * features.semantic[idx]
                * max(0.25, features.context[idx])
                for idx in range(len(features.causal))
            ],
            [
                features.exact[idx]
                * features.semantic[idx]
                * max(0.25, features.context[idx])
                for idx in range(len(features.causal))
            ],
            [
                features.feedback[idx]
                * features.semantic[idx]
                * max(0.25, features.context[idx])
                for idx in range(len(features.causal))
            ],
        ]
        raw = [0.0] * len(features.causal)
        for lane in lanes:
            order = sorted(
                (
                    idx
                    for idx in range(len(lane))
                    if qualified[idx] and lane[idx] > 0
                ),
                key=lambda idx: (-lane[idx], idx),
            )
            for rank, idx in enumerate(order, start=1):
                raw[idx] += 1.0 / (20.0 + rank)
        for idx, item in enumerate(features.evidence):
            if not qualified[idx]:
                continue
            if "multi_source" in item.best_relation:
                raw[idx] += 1.0 / 24.0
            if "direct_issue_anchor" in item.best_relation:
                raw[idx] += 1.0 / 28.0
        return normalize(raw)

    raw = [
        (
            0.48 * features.causal[idx]
            + 0.20 * features.semantic[idx]
            + 0.14 * features.context[idx]
            + 0.10 * features.feedback[idx]
            + 0.08 * features.exact[idx]
        )
        if qualified[idx]
        else 0.0
        for idx in range(len(features.causal))
    ]
    return normalize(raw)


def recall_order(
    bundle: GraphBundle,
    features: RecallFeatures,
    config: RecallConfig,
) -> tuple[list[int], list[float]]:
    base_order, base_scores, ranks = base_rank(bundle)
    qualified = qualified_candidates(features, config)
    recall = recall_scores(features, qualified, config.scoring_mode)
    allowed = (
        set(base_order[:config.candidate_pool])
        if config.candidate_pool > 0
        else set(range(len(bundle.methods)))
    )
    scores = [
        base_scores[idx]
        + (
            config.recall_weight * recall[idx]
            if idx in allowed and qualified[idx]
            else 0.0
        )
        + (
            config.incumbent_bonus
            * (
                0.45 * features.semantic[idx]
                + 0.35 * features.context[idx]
                + 0.20 * features.feedback[idx]
            )
            if ranks[idx] <= 20
            else 0.0
        )
        for idx in range(len(bundle.methods))
    ]
    if config.global_promotion_bonus > 0:
        for idx in range(len(bundle.methods)):
            if ranks[idx] <= 100 or not qualified[idx]:
                continue
            multi_source = "multi_source" in features.evidence[idx].best_relation
            strong_global = (
                features.causal[idx] >= 0.78
                and features.semantic[idx] >= 0.70
                and features.context[idx] >= 0.35
                and (multi_source or features.exact[idx] >= 1.0)
                and (
                    features.feedback[idx] >= 0.70
                    or features.exact[idx] >= 1.0
                )
            )
            if strong_global:
                confidence = (
                    0.40 * features.causal[idx]
                    + 0.22 * features.semantic[idx]
                    + 0.14 * features.context[idx]
                    + 0.12 * features.feedback[idx]
                    + 0.12 * features.exact[idx]
                )
                scores[idx] += config.global_promotion_bonus * confidence
    order = sorted(
        range(len(bundle.methods)),
        key=lambda idx: (
            -scores[idx],
            ranks[idx],
            bundle.methods[idx].file,
            bundle.methods[idx].start,
        ),
    )
    if config.diversity_penalty > 0:
        search = order[: min(1000, len(order))]
        selected: list[int] = []
        remaining = set(search)
        selected_files: set[str] = set()
        selected_classes: set[tuple[str, str]] = set()
        selected_names: set[str] = set()

        def redundancy_penalty(idx: int) -> float:
            method = bundle.methods[idx]
            class_key = (method.file, method.qualname.rsplit(".", 1)[0])
            terminal = method.qualname.rsplit(".", 1)[-1]
            if class_key in selected_classes:
                return config.diversity_penalty
            if terminal in selected_names:
                return 0.65 * config.diversity_penalty
            if method.file in selected_files:
                return 0.45 * config.diversity_penalty
            return 0.0

        while remaining and len(selected) < min(100, len(search)):
            best_idx = min(
                remaining,
                key=lambda idx: (
                    -(scores[idx] - redundancy_penalty(idx)),
                    ranks[idx],
                    bundle.methods[idx].file,
                    bundle.methods[idx].start,
                ),
            )
            selected.append(best_idx)
            remaining.remove(best_idx)
            method = bundle.methods[best_idx]
            selected_files.add(method.file)
            selected_classes.add(
                (method.file, method.qualname.rsplit(".", 1)[0])
            )
            selected_names.add(method.qualname.rsplit(".", 1)[-1])
        selected_set = set(selected)
        order = [*selected, *(idx for idx in order if idx not in selected_set)]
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


def hit_metrics(
    order: list[int],
    bundle: GraphBundle,
    gold: set[str],
) -> dict[str, int]:
    return {
        f"top{k}": int(any(bundle.methods[idx].label in gold for idx in order[:k]))
        for k in (1, 3, 5, 10, 20, 50, 100)
    }


def process_instance(
    row: pd.Series,
    graph_cache: Path,
    configs: list[RecallConfig],
    repo_cache: Path | None = None,
    history_commits: int = 0,
    metrics_only: bool = False,
) -> dict:
    instance_id = str(row["instance_id"])
    bundle = load_bundle(graph_cache / f"{instance_id}.pkl.gz")
    problem = str(row["problem_statement"])
    history_available = False
    if history_commits > 0 and repo_cache is not None:
        git_repo = repo_cache / str(row["repo"]).replace("/", "__")
        history = collect_history_evidence(
            git_repo,
            str(row["base_commit"]),
            problem,
            max_commits=history_commits,
        )
        add_history_channel(bundle, history)
        history_available = bool(history.file_message_score)
    gold = gold_labels(bundle, str(row["patch"]))
    base_order, _, _ = base_rank(bundle)
    analyzer = InterproceduralAnalyzer(bundle, problem)
    exact = exact_issue_scores(analyzer)
    method_symbols, frequency = method_symbol_index(analyzer)
    record = {
        "instance_id": instance_id,
        "split": split_name(instance_id),
        "gold_methods": sorted(gold),
        "history_available": history_available,
        "base": hit_metrics(base_order, bundle, gold),
        "configs": {},
    }
    feature_cache: dict[tuple[int, int, int, float, bool], RecallFeatures] = {}
    for config in configs:
        key = (
            config.fallback_seeds,
            config.anchor_limit,
            config.depth,
            config.direct_anchor_weight,
            config.callable_references,
        )
        if key not in feature_cache:
            feature_cache[key] = build_features(
                analyzer,
                config,
                exact,
                method_symbols,
                frequency,
            )
        features = feature_cache[key]
        qualified = qualified_candidates(features, config)
        order, scores = recall_order(bundle, features, config)
        result = hit_metrics(order, bundle, gold)
        if not metrics_only:
            result.update({
            "candidate_methods": [
                bundle.methods[idx].label
                for idx in order[:100]
            ],
            "candidate_scores": [scores[idx] for idx in order[:100]],
            "anchors": features.anchors,
            "rare_symbols": features.rare_symbols[:40],
            "evidence": {
                bundle.methods[idx].label: {
                    **asdict(features.evidence[idx]),
                    "causal": features.causal[idx],
                    "semantic": features.semantic[idx],
                    "context": features.context[idx],
                    "exact": features.exact[idx],
                    "feedback": features.feedback[idx],
                    "qualified": qualified[idx],
                }
                for idx in order[:20]
                if qualified[idx]
            },
            })
        record["configs"][config.name] = result
    return record


def summarize(records: list[dict], names: list[str]) -> dict[str, dict[str, int]]:
    result: dict[str, dict[str, int]] = {}
    for name in ["base", *names]:
        rows = [
            record["base"] if name == "base" else record["configs"][name]
            for record in records
        ]
        result[name] = {
            "instances": len(rows),
            **{
                f"top{k}": sum(int(row[f"top{k}"]) for row in rows)
                for k in (1, 3, 5, 10, 20, 50, 100)
            },
        }
    return result


def selection_key(metrics: dict[str, int], base: dict[str, int]) -> tuple[int, ...]:
    return (
        metrics["top20"] - base["top20"],
        metrics["top100"] - base["top100"],
        metrics["top50"] - base["top50"],
        metrics["top5"] - base["top5"],
        metrics["top1"] - base["top1"],
        metrics["top10"] - base["top10"],
        metrics["top3"] - base["top3"],
    )


def write_selected(
    output_dir: Path,
    records: list[dict],
    config: RecallConfig,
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
            **{
                key: selected[key]
                for key in ("top1", "top3", "top5", "top10", "top20", "top50", "top100")
            },
            "anchors": selected["anchors"],
            "rare_symbols": selected["rare_symbols"],
            "evidence": selected["evidence"],
        }
        (instance_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2),
            encoding="utf-8",
        )
        rows.append({
            key: value
            for key, value in manifest.items()
            if key not in {"config", "gold_methods", "rare_symbols", "evidence"}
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
    parser.add_argument("--repo-cache", type=Path, default=Path(".cache/frugalloc/repos"))
    parser.add_argument("--history-commits", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--instances-file", type=Path)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--fallback-seeds", type=int, nargs="+", default=[10, 20])
    parser.add_argument("--anchor-limits", type=int, nargs="+", default=[240, 400])
    parser.add_argument("--depths", type=int, nargs="+", default=[2])
    parser.add_argument("--candidate-pools", type=int, nargs="+", default=[100, 0])
    parser.add_argument("--causal-thresholds", type=float, nargs="+", default=[0.28, 0.42])
    parser.add_argument("--semantic-thresholds", type=float, nargs="+", default=[0.55, 0.70])
    parser.add_argument("--weights", type=float, nargs="+", default=[0.08, 0.12, 0.18, 0.25])
    parser.add_argument("--minimum-contexts", type=float, nargs="+", default=[0.45])
    parser.add_argument("--incumbent-bonuses", type=float, nargs="+", default=[0.0, 0.03, 0.06])
    parser.add_argument("--direct-anchor-weights", type=float, nargs="+", default=[0.0])
    parser.add_argument("--scoring-modes", nargs="+", choices=["linear", "lane_rrf"], default=["linear"])
    parser.add_argument("--diversity-penalties", type=float, nargs="+", default=[0.0])
    parser.add_argument("--callable-references", type=int, nargs="+", choices=[0, 1], default=[0])
    parser.add_argument("--global-promotion-bonuses", type=float, nargs="+", default=[0.0])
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
    if args.limit > 0:
        frame = frame.head(args.limit)
    configs = [
        RecallConfig(
            name=(
                f"v13r_s{seeds}_a{anchors}_d{depth}_p{pool}"
                f"_c{causal:g}_m{semantic:g}_w{weight:g}"
                f"_x{minimum_context:g}_b{incumbent_bonus:g}"
                f"_q{direct_anchor_weight:g}"
                f"_f{scoring_mode}"
                f"_v{diversity_penalty:g}"
                f"_h{callable_references}"
                f"_g{global_promotion_bonus:g}"
            ),
            fallback_seeds=seeds,
            anchor_limit=anchors,
            depth=depth,
            candidate_pool=pool,
            causal_threshold=causal,
            semantic_threshold=semantic,
            recall_weight=weight,
            minimum_context=minimum_context,
            incumbent_bonus=incumbent_bonus,
            direct_anchor_weight=direct_anchor_weight,
            scoring_mode=scoring_mode,
            diversity_penalty=diversity_penalty,
            callable_references=bool(callable_references),
            global_promotion_bonus=global_promotion_bonus,
        )
        for seeds in args.fallback_seeds
        for anchors in args.anchor_limits
        for depth in args.depths
        for pool in args.candidate_pools
        for causal in args.causal_thresholds
        for semantic in args.semantic_thresholds
        for weight in args.weights
        for minimum_context in args.minimum_contexts
        for incumbent_bonus in args.incumbent_bonuses
        for direct_anchor_weight in args.direct_anchor_weights
        for scoring_mode in args.scoring_modes
        for diversity_penalty in args.diversity_penalties
        for callable_references in args.callable_references
        for global_promotion_bonus in args.global_promotion_bonuses
    ]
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
    mode = "a" if args.resume else "w"
    with records_path.open(mode, encoding="utf-8") as output:
        for position, (_, row) in enumerate(frame.iterrows(), start=1):
            instance_id = str(row["instance_id"])
            if instance_id in completed:
                continue
            print(f"[{position}/{len(frame)}] {instance_id}", flush=True)
            try:
                record = process_instance(
                    row,
                    args.graph_cache,
                    configs,
                    repo_cache=args.repo_cache,
                    history_commits=args.history_commits,
                    metrics_only=args.metrics_only,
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
            best = max(
                record["configs"][config.name]["top20"]
                for config in configs
            )
            print(f"  baseT20={record['base']['top20']} bestT20={best}", flush=True)

    validation = [record for record in records if record["split"] == "validation"]
    heldout = [record for record in records if record["split"] != "validation"]
    names = [config.name for config in configs]
    validation_summary = summarize(validation, names)
    heldout_summary = summarize(heldout, names)
    full_summary = summarize(records, names)
    selected = max(
        configs,
        key=lambda config: (
            selection_key(
                validation_summary[config.name],
                validation_summary["base"],
            ),
            -config.recall_weight,
            -config.anchor_limit,
            -config.depth,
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
        "selection_key": list(selection_key(
            validation_summary[selected.name],
            validation_summary["base"],
        )),
        "base": {
            "validation": validation_summary["base"],
            "heldout": heldout_summary["base"],
            "full": full_summary["base"],
        },
        "selected": {
            "validation": validation_summary[selected.name],
            "heldout": heldout_summary[selected.name],
            "full": full_summary[selected.name],
        },
        "all_validation": validation_summary,
        "all_heldout": heldout_summary,
        "all_full": full_summary,
        "failures": failures,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    (args.output_dir / "failures.json").write_text(
        json.dumps(failures, indent=2),
        encoding="utf-8",
    )
    if records and not args.metrics_only:
        write_selected(args.output_dir, records, selected)
    print(json.dumps({
        "selected_config": report["selected_config"],
        "selection_key": report["selection_key"],
        "base": report["base"],
        "selected": report["selected"],
        "failures": len(failures),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
