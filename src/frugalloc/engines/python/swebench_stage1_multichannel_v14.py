#!/usr/bin/env python3
"""V14: static multi-channel discovery and hierarchical method ranking.

This experiment reuses the complete V11 graph cache. It adds query-conditioned
callback/registration, override, field-producer, exception/output, and
file-local contrastive channels. It does not execute tests, call a model, train
on patches, or use gold labels before ranking.
"""

from __future__ import annotations

import argparse
import ast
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
from swebench_stage1_interproc_v13a import (
    InterproceduralAnalyzer,
    backward_slice,
    parse_direct_statement,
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


VERSION = "swebench-static-multichannel-v14"
RANK_CUTOFFS = (1, 3, 5, 10, 20, 50, 100)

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
class V14Config:
    name: str
    base_weight: float
    symbol_weight: float
    producer_weight: float
    structure_weight: float
    callback_weight: float
    local_weight: float
    role_weight: float
    rrf_k: float = 20.0
    strategy: str = "direct"
    gate_count: int = 0
    promotion_weight: float = 0.0


@dataclass
class V14Features:
    name: list[float]
    symbol: list[float]
    producer: list[float]
    structure: list[float]
    callback: list[float]
    local: list[float]
    role: list[float]
    failure_modes: list[str]
    relation_reasons: list[set[str]]


CONFIGS = (
    V14Config("v14_balanced", 1.00, 1.25, 1.15, 0.90, 0.70, 1.35, 0.55),
    V14Config("v14_discovery", 0.70, 1.35, 1.35, 1.25, 1.00, 1.20, 0.65),
    V14Config("v14_local", 0.85, 1.15, 1.00, 0.70, 0.70, 1.80, 0.70),
    V14Config("v14_conservative", 1.45, 1.00, 0.90, 0.55, 0.45, 1.10, 0.40),
    V14Config(
        "v14_gate_off", 0, 0, 0, 0, 0, 0, 0,
        strategy="gated", gate_count=4, promotion_weight=0.0,
    ),
    V14Config(
        "v14_gate2_w10", 0, 0, 0, 0, 0, 0, 0,
        strategy="gated", gate_count=2, promotion_weight=0.10,
    ),
    V14Config(
        "v14_gate2_w18", 0, 0, 0, 0, 0, 0, 0,
        strategy="gated", gate_count=2, promotion_weight=0.18,
    ),
    V14Config(
        "v14_gate2_w28", 0, 0, 0, 0, 0, 0, 0,
        strategy="gated", gate_count=2, promotion_weight=0.28,
    ),
    V14Config(
        "v14_gate3_w25", 0, 0, 0, 0, 0, 0, 0,
        strategy="gated", gate_count=3, promotion_weight=0.25,
    ),
    V14Config(
        "v14_gate3_w40", 0, 0, 0, 0, 0, 0, 0,
        strategy="gated", gate_count=3, promotion_weight=0.40,
    ),
    V14Config(
        "v14_typed_w10", 0, 0, 0, 0, 0, 0, 0,
        strategy="typed_gate", promotion_weight=0.10,
    ),
    V14Config(
        "v14_typed_w25", 0, 0, 0, 0, 0, 0, 0,
        strategy="typed_gate", promotion_weight=0.25,
    ),
    V14Config(
        "v14_typed_w45", 0, 0, 0, 0, 0, 0, 0,
        strategy="typed_gate", promotion_weight=0.45,
    ),
    V14Config(
        "v14_typed_w70", 0, 0, 0, 0, 0, 0, 0,
        strategy="typed_gate", promotion_weight=0.70,
    ),
)


ROLE_TERMS = {
    "exception": {
        "raise", "error", "exception", "fail", "failure", "invalid", "validate",
        "check", "assert", "parse",
    },
    "output": {
        "output", "display", "render", "print", "repr", "str", "format",
        "serialize", "dump", "draw", "write", "convert", "escape",
    },
    "state": {
        "state", "missing", "update", "set", "add", "remove", "save", "load",
        "cache", "store", "delete", "create", "init",
    },
    "dispatch": {
        "callback", "handler", "plugin", "register", "dispatch", "visitor",
        "hook", "decorator", "override", "implementation",
    },
}


def failure_modes(problem: str) -> list[str]:
    tokens = set(split_identifier(problem))
    scores = {
        mode: sum(
            1
            for token in tokens
            if token in terms
            or any(
                len(term) >= 4 and token.startswith(term)
                for term in terms
            )
        )
        for mode, terms in ROLE_TERMS.items()
    }
    selected = [
        mode
        for mode, score in sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        if score > 0
    ]
    return selected[:2] or ["general"]


def content_symbol_scores(
    analyzer: InterproceduralAnalyzer,
) -> tuple[list[float], list[set[str]], Counter[str]]:
    method_tokens: list[set[str]] = []
    frequency: Counter[str] = Counter()
    ignored = {
        "self", "args", "kwargs", "none", "true", "false", "value", "result",
        "object", "return", "class", "function", "method",
    }
    for idx, method in enumerate(analyzer.bundle.methods):
        values = set(split_identifier(
            f"{method.file} {method.qualname} {method.signature}"
        ))
        graph = analyzer.graphs.get(idx)
        if graph is not None:
            for names in graph.definitions.values():
                values.update(split_identifier(" ".join(names)))
            for names in graph.uses.values():
                values.update(split_identifier(" ".join(names)))
            for text in graph.statement_text.values():
                values.update(split_identifier(text[:1000]))
        values = {
            token for token in values
            if len(token) >= 3 and token not in ignored
        }
        method_tokens.append(values)
        frequency.update(values)

    issue = (
        analyzer.issue_tokens
        | analyzer.strong_tokens
        | analyzer.method_symbols
    ) - ignored
    method_count = max(1, len(method_tokens))
    raw: list[float] = []
    for tokens in method_tokens:
        overlap = tokens & issue
        score = sum(
            math.log1p(method_count / max(1, frequency[token]))
            for token in overlap
        )
        raw.append(score / math.sqrt(max(4, len(tokens))))
    return normalize(raw), method_tokens, frequency


def method_name_scores(analyzer: InterproceduralAnalyzer) -> list[float]:
    issue = (
        analyzer.issue_tokens
        | analyzer.strong_tokens
        | analyzer.method_symbols
    )
    strong = analyzer.strong_tokens | analyzer.method_symbols
    raw: list[float] = []
    for method in analyzer.bundle.methods:
        name_tokens = set(split_identifier(
            f"{method.file.rsplit('/', 1)[-1]} {method.qualname}"
        ))
        overlap = name_tokens & issue
        score = sum(
            2.5 if token in strong else 1.0
            for token in overlap
        )
        raw.append(score / math.sqrt(max(2, len(name_tokens))))
    return normalize(raw)


def method_groups(bundle: GraphBundle) -> tuple[dict[str, list[int]], dict[tuple[str, str], list[int]]]:
    by_file: dict[str, list[int]] = defaultdict(list)
    by_class: dict[tuple[str, str], list[int]] = defaultdict(list)
    for idx, method in enumerate(bundle.methods):
        by_file[method.file].append(idx)
        class_name = method.qualname.rsplit(".", 1)[0] if "." in method.qualname else ""
        if class_name:
            by_class[(method.file, class_name)].append(idx)
    return dict(by_file), dict(by_class)


def graph_relation_maps(
    bundle: GraphBundle,
) -> tuple[
    dict[int, list[tuple[int, str, float]]],
    dict[int, set[int]],
    dict[int, set[int]],
]:
    method_count = len(bundle.methods)
    adjacency: dict[int, list[tuple[int, str, float]]] = defaultdict(list)

    callers: dict[int, set[int]] = defaultdict(set)
    callees: dict[int, set[int]] = defaultdict(set)
    for source, target in bundle.repository_graph.edges.get("calls", ()):
        if source < method_count and target < method_count:
            callers[target].add(source)
            callees[source].add(target)

    for source, targets in callees.items():
        ambiguity = math.sqrt(max(1, len(targets)))
        for target in targets:
            adjacency[source].append((target, "callee", 0.92 / ambiguity))
            reverse_ambiguity = math.sqrt(max(1, len(callers[target])))
            adjacency[target].append((source, "caller", 0.34 / reverse_ambiguity))

    overrides: dict[int, set[int]] = defaultdict(set)
    implementations: dict[int, set[int]] = defaultdict(set)
    for child, parent in bundle.repository_graph.edges.get("overrides", ()):
        if child < method_count and parent < method_count:
            overrides[child].add(parent)
            implementations[parent].add(child)
    for child, parents in overrides.items():
        for parent in parents:
            adjacency[child].append((parent, "base_method", 0.52))
            ambiguity = math.sqrt(max(1, len(implementations[parent])))
            adjacency[parent].append((child, "implementation", 0.94 / ambiguity))

    readers: dict[int, set[int]] = defaultdict(set)
    writers: dict[int, set[int]] = defaultdict(set)
    for method, field in bundle.repository_graph.edges.get("reads_field", ()):
        if method < method_count:
            readers[field].add(method)
    for method, field in bundle.repository_graph.edges.get("writes_field", ()):
        if method < method_count:
            writers[field].add(method)
    for field, field_readers in readers.items():
        field_writers = writers.get(field, set())
        if len(field_readers) > 80 or len(field_writers) > 80:
            continue
        for reader in field_readers:
            for writer in field_writers - {reader}:
                adjacency[reader].append((
                    writer,
                    "field_producer",
                    0.86 / math.sqrt(max(1, len(field_writers))),
                ))
        for writer in field_writers:
            for reader in field_readers - {writer}:
                adjacency[writer].append((
                    reader,
                    "field_consumer",
                    0.28 / math.sqrt(max(1, len(field_readers))),
                ))
    return dict(adjacency), dict(callers), dict(callees)


def query_conditioned_structure(
    bundle: GraphBundle,
    analyzer: InterproceduralAnalyzer,
    symbol: list[float],
    exact: list[float],
    modes: list[str],
) -> tuple[list[float], list[set[str]]]:
    base_order, _, base_positions = base_rank(bundle)
    line = bundle.channels.get("line", [0.0] * len(bundle.methods))
    entity = bundle.channels.get("entity", [0.0] * len(bundle.methods))
    pdg = bundle.channels.get("pdg", [0.0] * len(bundle.methods))
    adjacency, _, _ = graph_relation_maps(bundle)
    seed_scores = [
        max(
            line[idx],
            exact[idx],
            symbol[idx],
            0.78 * entity[idx],
            0.70 * pdg[idx],
            0.22 / math.sqrt(base_positions[idx]),
        )
        for idx in range(len(bundle.methods))
    ]
    seeds = sorted(
        range(len(bundle.methods)),
        key=lambda idx: (-seed_scores[idx], base_positions[idx]),
    )[:400]
    support = [0.0] * len(bundle.methods)
    reasons = [set() for _ in bundle.methods]
    queue = deque((idx, seed_scores[idx], 0) for idx in seeds if seed_scores[idx] >= 0.18)
    best = {(idx, 0): seed_scores[idx] for idx in seeds}
    mode_set = set(modes)
    while queue:
        source, value, depth = queue.popleft()
        if depth >= 2:
            continue
        for target, relation, weight in adjacency.get(source, ()):
            adjusted = weight
            if "exception" in mode_set and relation == "callee":
                adjusted *= 1.12
            if "state" in mode_set and relation == "field_producer":
                adjusted *= 1.18
            if "dispatch" in mode_set and relation == "implementation":
                adjusted *= 1.16
            propagated = value * adjusted * (0.78 ** depth)
            state = (target, depth + 1)
            if propagated <= best.get(state, 0.0):
                continue
            best[state] = propagated
            queue.append((target, propagated, depth + 1))
            if propagated > support[target]:
                support[target] = propagated
                reasons[target] = {f"{relation}@{depth + 1}"}
            elif propagated >= 0.85 * support[target]:
                reasons[target].add(f"{relation}@{depth + 1}")
    return normalize(support), reasons


def callback_registration_channel(
    bundle: GraphBundle,
    analyzer: InterproceduralAnalyzer,
    symbol: list[float],
    exact: list[float],
) -> tuple[list[float], list[set[str]]]:
    by_terminal: dict[str, set[int]] = defaultdict(set)
    for idx, method in enumerate(bundle.methods):
        by_terminal[method.qualname.rsplit(".", 1)[-1].lower()].add(idx)
    raw = [0.0] * len(bundle.methods)
    reasons = [set() for _ in bundle.methods]
    anchor_strength = [
        max(symbol[idx], exact[idx], max(analyzer.direct_roots(idx).values(), default=0.0))
        for idx in range(len(bundle.methods))
    ]
    anchors = sorted(
        range(len(bundle.methods)),
        key=lambda idx: -anchor_strength[idx],
    )[:300]
    for source in anchors:
        if anchor_strength[source] < 0.18:
            continue
        graph = analyzer.graphs.get(source)
        if graph is None:
            continue
        roots = analyzer.direct_roots(source)
        nodes = backward_slice(graph, roots, max_depth=3) if roots else {}
        if not nodes:
            nodes = {
                node: 0.30
                for node in graph.statement_text
                if graph.nodes[node][0] in {"Return", "Raise", "Assign", "Expr"}
            }
        for node, node_score in nodes.items():
            text = graph.statement_text.get(node, "")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                parsed = parse_direct_statement(text)
            called = {name.rsplit(".", 1)[-1].lower() for name in parsed.calls}
            used = {
                name.rsplit(".", 1)[-1].lower()
                for name in graph.uses.get(node, ())
            }
            for name in used - called:
                targets = by_terminal.get(name, set())
                if not targets or len(targets) > 8:
                    continue
                for target in targets - {source}:
                    same_file = bundle.methods[target].file == bundle.methods[source].file
                    value = (
                        anchor_strength[source]
                        * node_score
                        * (0.92 if same_file else 0.62)
                        / math.sqrt(len(targets))
                    )
                    if value > raw[target]:
                        raw[target] = value
                    reasons[target].add("callback_or_registration")
    return normalize(raw), reasons


def role_channel(
    bundle: GraphBundle,
    analyzer: InterproceduralAnalyzer,
    modes: list[str],
) -> list[float]:
    mode_set = set(modes)
    raw: list[float] = []
    for idx, method in enumerate(bundle.methods):
        terminal = set(split_identifier(method.qualname.rsplit(".", 1)[-1]))
        graph = analyzer.graphs.get(idx)
        kinds = Counter()
        if graph is not None:
            kinds.update(graph.nodes[node][0] for node in graph.statement_text)
        score = 0.0
        if "exception" in mode_set:
            score += 0.65 * int(kinds["Raise"] > 0)
            score += 0.12 * len(terminal & ROLE_TERMS["exception"])
        if "output" in mode_set:
            score += 0.48 * int(kinds["Return"] > 0)
            score += 0.16 * len(terminal & ROLE_TERMS["output"])
        if "state" in mode_set:
            score += 0.30 * int(kinds["Assign"] + kinds["AnnAssign"] > 0)
            score += 0.16 * len(terminal & ROLE_TERMS["state"])
        if "dispatch" in mode_set:
            score += 0.18 * len(terminal & ROLE_TERMS["dispatch"])
        raw.append(score)
    return normalize(raw)


def local_contrastive_channel(
    bundle: GraphBundle,
    name: list[float],
    symbol: list[float],
    producer: list[float],
    structure: list[float],
    callback: list[float],
    role: list[float],
) -> list[float]:
    by_file, by_class = method_groups(bundle)
    file_base = bundle.channels.get("file", [0.0] * len(bundle.methods))
    repository = bundle.channels.get("repository", [0.0] * len(bundle.methods))
    pdg = bundle.channels.get("pdg", [0.0] * len(bundle.methods))
    entity = bundle.channels.get("entity", [0.0] * len(bundle.methods))
    raw = [0.0] * len(bundle.methods)
    class_strength: dict[tuple[str, str], float] = {}
    for key, indices in by_class.items():
        values = sorted(
            (
                max(symbol[idx], producer[idx], structure[idx], callback[idx])
                for idx in indices
            ),
            reverse=True,
        )
        class_strength[key] = values[0] + 0.25 * sum(values[1:3])
    for file_name, indices in by_file.items():
        evidence = sorted(
            (
                max(
                    symbol[idx],
                    producer[idx],
                    structure[idx],
                    callback[idx],
                    entity[idx],
                )
                for idx in indices
            ),
            reverse=True,
        )
        file_strength = max(
            max(file_base[idx] for idx in indices),
            max(repository[idx] for idx in indices),
            evidence[0] + 0.20 * sum(evidence[1:3]),
        )
        for idx in indices:
            method = bundle.methods[idx]
            class_name = method.qualname.rsplit(".", 1)[0] if "." in method.qualname else ""
            class_score = class_strength.get((file_name, class_name), 0.0)
            method_score = (
                0.20 * name[idx]
                + 0.24 * symbol[idx]
                + 0.24 * producer[idx]
                + 0.14 * structure[idx]
                + 0.08 * callback[idx]
                + 0.10 * pdg[idx]
                + 0.10 * role[idx]
            )
            raw[idx] = (
                max(0.20, file_strength)
                * (0.18 + 0.62 * method_score + 0.20 * class_score)
            )
    return normalize(raw)


def build_v14_features(
    bundle: GraphBundle,
    analyzer: InterproceduralAnalyzer,
    exact: list[float],
    producer: list[float],
) -> V14Features:
    modes = failure_modes(analyzer.problem)
    name = method_name_scores(analyzer)
    symbol, _, _ = content_symbol_scores(analyzer)
    structure, structure_reasons = query_conditioned_structure(
        bundle, analyzer, symbol, exact, modes
    )
    callback, callback_reasons = callback_registration_channel(
        bundle, analyzer, symbol, exact
    )
    role = role_channel(bundle, analyzer, modes)
    local = local_contrastive_channel(
        bundle, name, symbol, producer, structure, callback, role
    )
    relation_reasons = [
        structure_reasons[idx] | callback_reasons[idx]
        for idx in range(len(bundle.methods))
    ]
    return V14Features(
        name=name,
        symbol=symbol,
        producer=producer,
        structure=structure,
        callback=callback,
        local=local,
        role=role,
        failure_modes=modes,
        relation_reasons=relation_reasons,
    )


def lane_rank_scores(values: list[float], k: float) -> list[float]:
    positive = [idx for idx, value in enumerate(values) if value > 0]
    positive.sort(key=lambda idx: (-values[idx], idx))
    result = [0.0] * len(values)
    for rank, idx in enumerate(positive, start=1):
        result[idx] = 1.0 / (k + rank)
    return result


def rank_v14(
    bundle: GraphBundle,
    features: V14Features,
    config: V14Config,
    reference_order: list[int],
) -> tuple[list[int], list[float]]:
    if config.strategy in {"gated", "typed_gate"}:
        reference_rank = {
            idx: rank for rank, idx in enumerate(reference_order, start=1)
        }
        qualified: list[int] = []
        confidence = [0.0] * len(bundle.methods)
        for idx in range(len(bundle.methods)):
            independent = (
                int(features.symbol[idx] >= 0.60)
                + int(features.producer[idx] >= 0.58)
                + int(features.structure[idx] >= 0.58)
                + int(features.callback[idx] >= 0.58)
            )
            relation = max(
                features.producer[idx],
                features.structure[idx],
                features.callback[idx],
            )
            required = config.gate_count + int(reference_rank[idx] > 100)
            if config.strategy == "gated":
                accepted = (
                    independent >= required
                    and relation >= 0.58
                    and features.local[idx] >= 0.48
                )
            else:
                relations = features.relation_reasons[idx]
                producer_path = (
                    features.producer[idx] >= 0.78
                    and features.local[idx] >= 0.78
                    and features.role[idx] >= 0.45
                )
                structural_path = (
                    features.structure[idx] >= 0.72
                    and features.local[idx] >= 0.50
                    and features.role[idx] >= 0.65
                    and (
                        features.name[idx] >= 0.52
                        or features.producer[idx] >= 0.70
                    )
                    and any(
                        reason.startswith((
                            "callee@",
                            "field_producer@",
                            "implementation@",
                        ))
                        for reason in relations
                    )
                )
                callback_path = (
                    features.callback[idx] >= 0.72
                    and features.symbol[idx] >= 0.35
                    and features.local[idx] >= 0.55
                )
                accepted = producer_path or structural_path or callback_path
                if reference_rank[idx] > 100:
                    accepted = accepted and (
                        features.local[idx] >= 0.78
                        and max(
                            features.producer[idx],
                            features.structure[idx],
                            features.callback[idx],
                        ) >= 0.80
                    )
                required = 2
            if not accepted:
                continue
            values = sorted(
                (
                    features.name[idx],
                    features.symbol[idx],
                    features.producer[idx],
                    features.structure[idx],
                    features.callback[idx],
                ),
                reverse=True,
            )
            confidence[idx] = (
                0.58 * sum(values[:required]) / required
                + 0.30 * features.local[idx]
                + 0.12 * features.role[idx]
            )
            qualified.append(idx)
        evidence_order = sorted(
            qualified,
            key=lambda idx: (-confidence[idx], reference_rank[idx]),
        )
        evidence_rank = {
            idx: rank for rank, idx in enumerate(evidence_order, start=1)
        }
        scores = [
            1.0 / (config.rrf_k + reference_rank[idx])
            + (
                config.promotion_weight
                * confidence[idx]
                / (config.rrf_k + evidence_rank[idx])
                if idx in evidence_rank
                else 0.0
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
    else:
        base_order, _, _ = base_rank(bundle)
        base_lane = [0.0] * len(bundle.methods)
        for rank, idx in enumerate(base_order, start=1):
            base_lane[idx] = 1.0 / (config.rrf_k + rank)
        lanes = (
            (config.base_weight, base_lane),
            (config.symbol_weight, lane_rank_scores(features.name, config.rrf_k)),
            (config.symbol_weight, lane_rank_scores(features.symbol, config.rrf_k)),
            (config.producer_weight, lane_rank_scores(features.producer, config.rrf_k)),
            (config.structure_weight, lane_rank_scores(features.structure, config.rrf_k)),
            (config.callback_weight, lane_rank_scores(features.callback, config.rrf_k)),
            (config.local_weight, lane_rank_scores(features.local, config.rrf_k)),
            (config.role_weight, lane_rank_scores(features.role, config.rrf_k)),
        )
        scores = [
            sum(weight * lane[idx] for weight, lane in lanes)
            for idx in range(len(bundle.methods))
        ]
        base_position = {idx: rank for rank, idx in enumerate(base_order, start=1)}
        order = sorted(
            range(len(bundle.methods)),
            key=lambda idx: (
                -scores[idx],
                base_position[idx],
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


def process_instance(
    row: pd.Series,
    graph_cache: Path,
    configs: tuple[V14Config, ...],
    metrics_only: bool,
) -> dict:
    instance_id = str(row["instance_id"])
    bundle = load_bundle(graph_cache / f"{instance_id}.pkl.gz")
    problem = str(row["problem_statement"])
    gold = gold_labels(bundle, str(row["patch"]))
    base_order, _, _ = base_rank(bundle)
    analyzer = InterproceduralAnalyzer(bundle, problem)
    exact = exact_issue_scores(analyzer)
    method_symbols, frequency = method_symbol_index(analyzer)
    reference_features = build_features(
        analyzer, V13R_REFERENCE, exact, method_symbols, frequency
    )
    reference_order, _ = recall_order(bundle, reference_features, V13R_REFERENCE)
    features = build_v14_features(
        bundle, analyzer, exact, reference_features.causal
    )
    record = {
        "instance_id": instance_id,
        "split": split_name(instance_id),
        "gold_methods": sorted(gold),
        "failure_modes": features.failure_modes,
        "base": hit_metrics(base_order, bundle, gold),
        "v13r_reference": hit_metrics(reference_order, bundle, gold),
        "configs": {},
    }
    for config in configs:
        order, scores = rank_v14(bundle, features, config, reference_order)
        result = hit_metrics(order, bundle, gold)
        if not metrics_only:
            order_position = {
                idx: rank for rank, idx in enumerate(order, start=1)
            }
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
                        "rank": order_position[idx],
                        "score": scores[idx],
                        "name": features.name[idx],
                        "symbol": features.symbol[idx],
                        "producer": features.producer[idx],
                        "structure": features.structure[idx],
                        "callback": features.callback[idx],
                        "local": features.local[idx],
                        "role": features.role[idx],
                        "relations": sorted(features.relation_reasons[idx]),
                    }
                    for idx in gold_indices
                ],
                "evidence": {
                    bundle.methods[idx].label: {
                        "symbol": features.symbol[idx],
                        "name": features.name[idx],
                        "producer": features.producer[idx],
                        "structure": features.structure[idx],
                        "callback": features.callback[idx],
                        "local": features.local[idx],
                        "role": features.role[idx],
                        "relations": sorted(features.relation_reasons[idx]),
                    }
                    for idx in order[:20]
                },
            })
        record["configs"][config.name] = result
    return record


def summarize(records: list[dict], names: list[str]) -> dict[str, dict[str, int]]:
    result: dict[str, dict[str, int]] = {}
    for name in ["base", "v13r_reference", *names]:
        rows = [
            record[name] if name in {"base", "v13r_reference"} else record["configs"][name]
            for record in records
        ]
        result[name] = {
            "instances": len(rows),
            **{
                f"top{k}": sum(int(row[f"top{k}"]) for row in rows)
                for k in RANK_CUTOFFS
            },
        }
    return result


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


def write_selected(output_dir: Path, records: list[dict], config: V14Config) -> None:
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
            "failure_modes": record["failure_modes"],
            **{key: selected[key] for key in (f"top{k}" for k in RANK_CUTOFFS)},
            "evidence": selected["evidence"],
        }
        (instance_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        rows.append({
            key: value
            for key, value in manifest.items()
            if key not in {"config", "gold_methods", "evidence", "failure_modes"}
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
        "--subset",
        choices=["all", "validation", "heldout"],
        default="all",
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
                f"  V13R-T20={record['v13r_reference']['top20']} "
                f"best-V14-T20={best}",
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
            validation_summary[config.name],
            validation_summary["v13r_reference"],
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
            validation_summary[selected.name],
            validation_summary["v13r_reference"],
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
        "validation": validation_summary[selected.name],
        "validation_reference": validation_summary["v13r_reference"],
        "heldout": heldout_summary[selected.name],
        "heldout_reference": heldout_summary["v13r_reference"],
        "full": full_summary[selected.name],
        "full_reference": full_summary["v13r_reference"],
        "failures": len(failures),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
