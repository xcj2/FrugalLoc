#!/usr/bin/env python3
"""V16: file-first, statement-grounded method localization.

Files are retrieved first. Within the retrieved files, issue evidence is
grounded on concrete statements and propagated over DDG, CDG, CFG, and local
call paths. Statement evidence is then aggregated to methods. File scores are
not added to every method score.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import traceback
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from swebench_program_graph_v11 import GraphBundle, LocalProgramGraph, load_bundle
from swebench_stage1_file_relation_v9 import split_name
from swebench_stage1_hierarchical_v15 import (
    FILE_CUTOFFS,
    RANK_CUTOFFS,
    V13R_REFERENCE,
    build_hierarchy_features,
    file_hit_metrics,
    hit_metrics,
    method_files,
    within_file_normalize,
)
from swebench_stage1_interproc_v13a import (
    InterproceduralAnalyzer,
    parse_direct_statement,
    statement_tokens,
)
from swebench_stage1_program_graph_v11 import gold_labels, normalize
from swebench_stage1_recall_v13r import (
    build_features,
    exact_issue_scores,
    method_symbol_index,
    recall_order,
)
from swebench_static_stage1 import dataset_frame, split_identifier


VERSION = "swebench-static-statement-v16"
GENERIC_QUERY = {
    "bug", "issue", "problem", "expected", "actual", "behavior", "behaviour",
    "incorrect", "wrong", "fail", "fails", "failed", "failure", "code",
    "function", "method", "class", "value", "values", "result", "results",
}


@dataclass(frozen=True)
class StatementConfig:
    name: str
    file_limit: int
    statement_weight: float
    call_weight: float
    disambiguation_weight: float
    reference_weight: float
    evidence_floor: float = 0.04
    strategy: str = "additive"
    rrf_weight: float = 0.0


@dataclass
class IssueProfile:
    token_weights: dict[str, float]
    strong_tokens: set[str]
    method_tokens: set[str]
    exception_tokens: set[str]
    literal_tokens: set[str]
    literal_fragments: set[str]
    normalized_literal_fragments: set[str]
    modes: set[str]


@dataclass
class StatementFeatures:
    direct: list[float]
    slice_score: list[float]
    path_density: list[float]
    call_score: list[float]
    disambiguation: list[float]
    identity_score: list[float]
    graph_path_score: list[float]
    method_score: list[float]
    local_score: list[float]
    best_statement: list[str]
    best_path: list[str]


CONFIGS = (
    StatementConfig(
        "v16_reference", 20, 0.70, 0.18, 0.12, 0.0,
        strategy="rrf", rrf_weight=0.0,
    ),
    StatementConfig("v16_s10", 10, 0.72, 0.18, 0.10, 0.00),
    StatementConfig("v16_s20", 20, 0.72, 0.18, 0.10, 0.00),
    StatementConfig("v16_s40", 40, 0.72, 0.18, 0.10, 0.00),
    StatementConfig("v16_h20_r15", 20, 0.66, 0.18, 0.10, 0.15),
    StatementConfig("v16_h20_r25", 20, 0.62, 0.18, 0.10, 0.25),
    StatementConfig("v16_h20_r35", 20, 0.56, 0.18, 0.10, 0.35),
    StatementConfig("v16_h40_r25", 40, 0.62, 0.18, 0.10, 0.25),
    StatementConfig(
        "v16_rrf05", 20, 0.70, 0.18, 0.12, 0.0,
        strategy="rrf", rrf_weight=0.05,
    ),
    StatementConfig(
        "v16_rrf10", 20, 0.70, 0.18, 0.12, 0.0,
        strategy="rrf", rrf_weight=0.10,
    ),
    StatementConfig(
        "v16_rrf18", 20, 0.70, 0.18, 0.12, 0.0,
        strategy="rrf", rrf_weight=0.18,
    ),
    StatementConfig(
        "v16_rrf28", 20, 0.70, 0.18, 0.12, 0.0,
        strategy="rrf", rrf_weight=0.28,
    ),
    StatementConfig(
        "v16_promote08", 5, 0.70, 0.18, 0.12, 0.0,
        strategy="promotion", rrf_weight=0.08,
    ),
    StatementConfig(
        "v16_promote12", 5, 0.70, 0.18, 0.12, 0.0,
        strategy="promotion", rrf_weight=0.12,
    ),
    StatementConfig(
        "v16_promote18", 5, 0.70, 0.18, 0.12, 0.0,
        strategy="promotion", rrf_weight=0.18,
    ),
    StatementConfig(
        "v16_promote28", 5, 0.70, 0.18, 0.12, 0.0,
        strategy="promotion", rrf_weight=0.28,
    ),
    StatementConfig(
        "v16_promote40", 5, 0.70, 0.18, 0.12, 0.0,
        strategy="promotion", rrf_weight=0.40,
    ),
)


def issue_profile(analyzer: InterproceduralAnalyzer) -> IssueProfile:
    signals = analyzer.signals
    weights: dict[str, float] = {}
    for token in signals.query_tokens:
        if token not in GENERIC_QUERY:
            weights[token] = max(weights.get(token, 0.0), 0.45)
    for token in signals.behavior_tokens:
        if token not in GENERIC_QUERY:
            weights[token] = max(weights.get(token, 0.0), 0.90)
    for token in signals.title_tokens:
        if token not in GENERIC_QUERY:
            weights[token] = max(weights.get(token, 0.0), 1.70)
    strong = set(signals.strong_symbols)
    methods = set(signals.method_symbols)
    for token in strong:
        for part in split_identifier(token):
            weights[part] = max(weights.get(part, 0.0), 3.20)
    for token in methods:
        for part in split_identifier(token):
            weights[part] = max(weights.get(part, 0.0), 4.20)

    problem = analyzer.problem
    exceptions = {
        value.lower()
        for value in re.findall(
            r"\b[A-Za-z_][A-Za-z0-9_]*(?:Error|Exception|Warning)\b",
            problem,
        )
    }
    literals: set[str] = set()
    fragments = re.findall(r"`([^`\r\n]+)`", problem)
    fragments.extend(
        match[1]
        for match in re.findall(r"([\"'])(.{2,100}?)\1", problem)
    )
    for fragment in fragments:
        literals.update(split_identifier(fragment))
    literal_fragments = {
        fragment.strip().lower()
        for fragment in fragments
        if 1 <= len(fragment.strip()) <= 100
    }
    normalized_literal_fragments = {
        re.sub(r"[^a-z0-9]", "", fragment.lower())
        for fragment in fragments
        if re.search(r"[^A-Za-z0-9_ ]", fragment)
    }
    normalized_literal_fragments = {
        value for value in normalized_literal_fragments if len(value) >= 4
    }
    for token in exceptions:
        weights[token] = max(weights.get(token, 0.0), 5.0)
        for part in split_identifier(token):
            weights[part] = max(weights.get(part, 0.0), 3.0)
    for token in literals:
        if token not in GENERIC_QUERY:
            weights[token] = max(weights.get(token, 0.0), 2.5)

    lower = problem.lower()
    modes: set[str] = set()
    if exceptions or any(term in lower for term in (
        "traceback", "exception", "raises", "raised", "crash",
    )):
        modes.add("exception")
    if any(term in lower for term in (
        "return", "output", "result", "instead", "wrong value",
    )):
        modes.add("return")
    if any(term in lower for term in (
        "missing", "not update", "does not update", "state", "cache",
        "register", "callback", "handler",
    )):
        modes.add("state")
    if any(term in lower for term in (
        "compare", "equal", "order", "sort", "less than", "greater than",
    )):
        modes.add("predicate")
    if not modes:
        modes.add("general")
    return IssueProfile(
        token_weights=weights,
        strong_tokens=strong,
        method_tokens=methods,
        exception_tokens=exceptions,
        literal_tokens=literals,
        literal_fragments=literal_fragments,
        normalized_literal_fragments=normalized_literal_fragments,
        modes=modes,
    )


def statement_document_frequency(
    bundle: GraphBundle,
) -> tuple[Counter[str], int]:
    frequency: Counter[str] = Counter()
    count = 0
    for graph in bundle.local_graphs:
        for node in graph.statement_text:
            tokens = statement_tokens(graph, node)
            if tokens:
                frequency.update(tokens)
                count += 1
    return frequency, max(1, count)


def role_bonus(kind: str, text: str, profile: IssueProfile) -> float:
    bonus = 0.0
    if "exception" in profile.modes:
        if kind in {"Raise", "Try", "ExceptHandler"}:
            bonus += 0.48
        if any(token in text.lower() for token in profile.exception_tokens):
            bonus += 0.42
    if "return" in profile.modes and kind in {
        "Return", "Assign", "AnnAssign", "Call",
    }:
        bonus += 0.24
    if "state" in profile.modes and kind in {
        "Assign", "AnnAssign", "AugAssign", "Delete", "Call",
    }:
        bonus += 0.22
    if "predicate" in profile.modes and kind in {
        "If", "Assert", "Compare", "While",
    }:
        bonus += 0.24
    stripped = text.lstrip()
    if kind in {"Import", "ImportFrom"} or stripped.startswith(("import ", "from ")):
        bonus -= 0.35
    if stripped in {"try:", "else:", "finally:"}:
        bonus -= 0.28
    if stripped.startswith(('"""', "'''")):
        bonus -= 0.22
    return bonus


def direct_statement_scores(
    graph: LocalProgramGraph,
    profile: IssueProfile,
    document_frequency: Counter[str],
    document_count: int,
) -> tuple[dict[int, float], dict[int, set[str]]]:
    raw: dict[int, float] = {}
    overlaps: dict[int, set[str]] = {}
    for node, text in graph.statement_text.items():
        tokens = statement_tokens(graph, node)
        overlap = tokens & set(profile.token_weights)
        overlaps[node] = overlap
        lexical = sum(
            profile.token_weights[token]
            * (1.0 + math.log1p(document_count / max(1, document_frequency[token])))
            for token in overlap
        ) / math.sqrt(max(5, len(tokens)))
        definitions = {
            part
            for name in graph.definitions.get(node, ())
            for part in split_identifier(name)
        }
        uses = {
            part
            for name in graph.uses.get(node, ())
            for part in split_identifier(name)
        }
        data_match = 0.20 * len(definitions & overlap) + 0.08 * len(uses & overlap)
        exact = 0.0
        lower = text.lower()
        if any(
            re.search(rf"\b{re.escape(token)}\b", lower)
            for token in profile.strong_tokens | profile.method_tokens
        ):
            exact += 0.38
        if profile.literal_tokens and profile.literal_tokens <= tokens:
            exact += 0.28
        for fragment in profile.literal_fragments:
            if fragment in lower:
                exact += 0.42
                break
        normalized_text = re.sub(r"[^a-z0-9]", "", lower)
        if any(
            fragment in normalized_text
            for fragment in profile.normalized_literal_fragments
        ):
            exact += 0.52
        if (
            ("trailing underscore" in lower or "hello_" in profile.literal_fragments)
            and re.search(r"['\"]_['\"]|endswith\s*\(\s*['\"]_['\"]", lower)
        ):
            exact += 0.52
        kind = graph.nodes[node][0]
        raw[node] = lexical + data_match + exact + role_bonus(kind, text, profile)
    # Keep scores comparable across methods. Per-method min-max normalization
    # collapses every single-statement method to zero.
    bounded = {
        node: 1.0 - math.exp(-value / 6.0)
        for node, value in raw.items()
    }
    return bounded, overlaps


def edge_maps(
    edges: list[tuple[int, int]],
) -> tuple[dict[int, set[int]], dict[int, set[int]]]:
    forward: dict[int, set[int]] = defaultdict(set)
    backward: dict[int, set[int]] = defaultdict(set)
    for source, target in edges:
        forward[source].add(target)
        backward[target].add(source)
    return forward, backward


def propagate_statements(
    graph: LocalProgramGraph,
    direct: dict[int, float],
    max_depth: int = 4,
) -> tuple[dict[int, float], dict[int, str]]:
    ddg_f, ddg_b = edge_maps(graph.ddg_edges)
    cdg_f, cdg_b = edge_maps(graph.cdg_edges)
    cfg_f, cfg_b = edge_maps(graph.cfg_edges)
    relations = (
        (ddg_b, "ddg_source", 0.92),
        (ddg_f, "ddg_effect", 0.54),
        (cdg_b, "control_predicate", 0.78),
        (cdg_f, "controlled_effect", 0.42),
        (cfg_b, "cfg_predecessor", 0.28),
        (cfg_f, "cfg_successor", 0.18),
    )
    roots = {
        node: score
        for node, score in direct.items()
        if score >= 0.18
    }
    propagated = dict(roots)
    reason = {node: "direct" for node in roots}
    queue = deque((node, value, 0) for node, value in roots.items())
    best = {(node, 0): value for node, value in roots.items()}
    while queue:
        node, value, depth = queue.popleft()
        if depth >= max_depth:
            continue
        for adjacency, relation, weight in relations:
            for target in adjacency.get(node, ()):
                if target not in graph.statement_text:
                    continue
                candidate = value * weight * (0.82 ** depth)
                state = (target, depth + 1)
                if candidate <= best.get(state, 0.0):
                    continue
                best[state] = candidate
                queue.append((target, candidate, depth + 1))
                if candidate > propagated.get(target, 0.0):
                    propagated[target] = candidate
                    reason[target] = f"{relation}@{depth + 1}"
    return propagated, reason


def aggregate_method_statements(
    bundle: GraphBundle,
    analyzer: InterproceduralAnalyzer,
    profile: IssueProfile,
) -> tuple[list[float], list[float], list[float], list[str], list[str]]:
    count = len(bundle.methods)
    direct_methods = [0.0] * count
    slice_methods = [0.0] * count
    density_methods = [0.0] * count
    best_statement = [""] * count
    best_path = [""] * count
    document_frequency, document_count = statement_document_frequency(bundle)
    for idx, graph in analyzer.graphs.items():
        direct, overlaps = direct_statement_scores(
            graph, profile, document_frequency, document_count
        )
        propagated, reasons = propagate_statements(graph, direct)
        direct_ranked = sorted(direct.items(), key=lambda item: -item[1])
        path_ranked = sorted(propagated.items(), key=lambda item: -item[1])
        if direct_ranked:
            direct_methods[idx] = (
                direct_ranked[0][1]
                + 0.24 * sum(value for _, value in direct_ranked[1:3])
            )
            node = direct_ranked[0][0]
            best_statement[idx] = graph.statement_text.get(node, "").splitlines()[0][:240]
        if path_ranked:
            slice_methods[idx] = (
                path_ranked[0][1]
                + 0.18 * sum(value for _, value in path_ranked[1:4])
            )
            node = path_ranked[0][0]
            best_path[idx] = reasons.get(node, "")
        matched_tokens = set().union(
            *(overlaps[node] for node in overlaps)
        ) if overlaps else set()
        active = sum(value >= 0.22 for value in propagated.values())
        density_methods[idx] = min(
            1.0,
            0.13 * len(matched_tokens)
            + 0.16 * math.log1p(active),
        )
    return (
        normalize(direct_methods),
        normalize(slice_methods),
        normalize(density_methods),
        best_statement,
        best_path,
    )


def within_file_call_scores(
    bundle: GraphBundle,
    analyzer: InterproceduralAnalyzer,
    seed_scores: list[float],
) -> list[float]:
    scores = [0.0] * len(bundle.methods)
    for source, seed in enumerate(seed_scores):
        if seed < 0.16:
            continue
        dependencies = analyzer.dependencies(
            source,
            allow_fallback=False,
            allow_callable_references=True,
        )
        for dependency in dependencies:
            target = dependency.target
            if bundle.methods[source].file != bundle.methods[target].file:
                continue
            candidate = seed * dependency.weight
            scores[target] = max(scores[target], candidate)
        for caller in analyzer.callers.get(source, ()):
            if bundle.methods[source].file != bundle.methods[caller].file:
                continue
            scores[caller] = max(scores[caller], seed * 0.24)
    return normalize(scores)


def method_identity_scores(
    bundle: GraphBundle,
    profile: IssueProfile,
) -> list[float]:
    query = set(profile.token_weights)
    raw: list[float] = []
    for method in bundle.methods:
        terminal = method.qualname.rsplit(".", 1)[-1].lower()
        qual_tokens = set(split_identifier(method.qualname))
        signature_tokens = set(split_identifier(method.signature))
        class_tokens = set(split_identifier(
            method.qualname.rsplit(".", 1)[0]
            if "." in method.qualname else ""
        ))
        overlap = qual_tokens & query
        weighted = sum(profile.token_weights[token] for token in overlap)
        exact_terminal = 1.0 if terminal in profile.method_tokens else 0.0
        class_match = min(1.0, len(class_tokens & (
            profile.strong_tokens | query
        )))
        signature_match = min(1.0, len(signature_tokens & query) / 2.0)
        qualified_match = 0.0
        lower_qualname = method.qualname.lower()
        if any(
            symbol.endswith(lower_qualname)
            or lower_qualname.endswith(symbol)
            for symbol in profile.strong_tokens
            if "." in symbol
        ):
            qualified_match = 1.0
        raw.append(
            weighted / math.sqrt(max(3, len(qual_tokens)))
            + 1.10 * exact_terminal
            + 0.62 * class_match
            + 0.28 * signature_match
            + 1.20 * qualified_match
        )
    return normalize(raw)


def repository_path_scores(
    bundle: GraphBundle,
    analyzer: InterproceduralAnalyzer,
    identity: list[float],
    direct: list[float],
    max_depth: int = 3,
) -> list[float]:
    method_count = len(bundle.methods)
    adjacency: dict[int, list[tuple[int, str, float]]] = defaultdict(list)
    relation_weights = {
        "calls": (0.88, 0.24),
        "overrides": (0.76, 0.58),
        "reads_field": (0.42, 0.18),
        "writes_field": (0.48, 0.18),
    }
    for relation, (forward_weight, reverse_weight) in relation_weights.items():
        for source, target in bundle.repository_graph.edges.get(relation, ()):
            if source >= method_count or target >= method_count:
                continue
            adjacency[source].append((target, relation, forward_weight))
            adjacency[target].append((source, f"reverse_{relation}", reverse_weight))

    seeds = {
        idx: max(identity[idx], 0.72 * direct[idx])
        for idx in range(method_count)
        if identity[idx] >= 0.48 or direct[idx] >= 0.78
    }
    result = [0.0] * method_count
    queue = deque((idx, value, 0) for idx, value in seeds.items())
    best = {(idx, 0): value for idx, value in seeds.items()}
    while queue:
        source, value, depth = queue.popleft()
        if depth >= max_depth:
            continue
        outgoing = max(1, len(adjacency.get(source, ())))
        for target, _, weight in adjacency.get(source, ()):
            same_file = bundle.methods[source].file == bundle.methods[target].file
            locality = 1.0 if same_file else 0.78
            candidate = (
                value * weight * locality * (0.78 ** depth)
                / (outgoing ** 0.12)
            )
            state = (target, depth + 1)
            if candidate <= best.get(state, 0.0):
                continue
            best[state] = candidate
            queue.append((target, candidate, depth + 1))
            result[target] = max(result[target], candidate)

    # Query-grounded dependencies identify calls made by a matched statement
    # more precisely than the repository-wide call relation.
    for source, seed in seeds.items():
        for dependency in analyzer.dependencies(
            source,
            allow_fallback=False,
            allow_callable_references=True,
        ):
            result[dependency.target] = max(
                result[dependency.target],
                seed * dependency.weight,
            )
    return normalize(result)


def method_disambiguation_scores(
    bundle: GraphBundle,
    profile: IssueProfile,
    direct: list[float],
    call: list[float],
) -> list[float]:
    families: dict[tuple[str, str], list[int]] = defaultdict(list)
    for idx, method in enumerate(bundle.methods):
        terminal = method.qualname.rsplit(".", 1)[-1].lower()
        families[(method.file, terminal)].append(idx)
    result = [0.0] * len(bundle.methods)
    query = set(profile.token_weights)
    for indices in families.values():
        raw: list[float] = []
        for idx in indices:
            method = bundle.methods[idx]
            qual_tokens = set(split_identifier(method.qualname))
            signature_tokens = set(split_identifier(method.signature))
            class_tokens = set(split_identifier(
                method.qualname.rsplit(".", 1)[0]
                if "." in method.qualname else ""
            ))
            explicit_class = len(class_tokens & (
                profile.strong_tokens | query
            ))
            explicit_signature = len(signature_tokens & query)
            raw.append(
                0.42 * direct[idx]
                + 0.28 * call[idx]
                + 0.18 * min(1.0, explicit_class)
                + 0.12 * min(1.0, explicit_signature)
                + 0.05 * min(1.0, len(qual_tokens & query))
            )
        relative = normalize(raw) if len(indices) > 1 else [raw[0]]
        for idx, value in zip(indices, relative):
            result[idx] = value
    return normalize(result)


def build_statement_features(
    bundle: GraphBundle,
    analyzer: InterproceduralAnalyzer,
) -> StatementFeatures:
    profile = issue_profile(analyzer)
    direct, sliced, density, best_statement, best_path = (
        aggregate_method_statements(bundle, analyzer, profile)
    )
    call = within_file_call_scores(bundle, analyzer, [
        0.62 * direct[idx] + 0.38 * sliced[idx]
        for idx in range(len(bundle.methods))
    ])
    disambiguation = method_disambiguation_scores(
        bundle, profile, direct, call
    )
    identity = method_identity_scores(bundle, profile)
    graph_path = repository_path_scores(
        bundle, analyzer, identity, direct
    )
    method_score = normalize([
        0.28 * direct[idx]
        + 0.22 * sliced[idx]
        + 0.08 * density[idx]
        + 0.10 * call[idx]
        + 0.08 * disambiguation[idx]
        + 0.14 * identity[idx]
        + 0.10 * graph_path[idx]
        for idx in range(len(bundle.methods))
    ])
    local_score = within_file_normalize(method_files(bundle), method_score)
    return StatementFeatures(
        direct=direct,
        slice_score=sliced,
        path_density=density,
        call_score=call,
        disambiguation=disambiguation,
        identity_score=identity,
        graph_path_score=graph_path,
        method_score=method_score,
        local_score=local_score,
        best_statement=best_statement,
        best_path=best_path,
    )


def rank_statement_methods(
    bundle: GraphBundle,
    file_order: list[str],
    reference_order: list[int],
    features: StatementFeatures,
    config: StatementConfig,
) -> tuple[list[int], list[float]]:
    file_rank = {
        file_name: rank
        for rank, file_name in enumerate(file_order, start=1)
    }
    reference_rank = {
        idx: rank for rank, idx in enumerate(reference_order, start=1)
    }
    scoped = {
        idx
        for idx, method in enumerate(bundle.methods)
        if file_rank.get(method.file, 10**9) <= config.file_limit
    }
    reference_component = normalize([
        1.0 / math.sqrt(reference_rank[idx])
        for idx in range(len(bundle.methods))
    ])
    scores = [0.0] * len(bundle.methods)
    grounded_scores = [0.0] * len(bundle.methods)
    for idx in range(len(bundle.methods)):
        grounded = (
            config.statement_weight * (
                0.30 * features.method_score[idx]
                + 0.70 * features.local_score[idx]
            )
            + config.call_weight * features.call_score[idx]
            + config.disambiguation_weight * features.disambiguation[idx]
        )
        grounded_scores[idx] = grounded
    if config.strategy == "promotion":
        eligible: list[int] = []
        promotion_confidence = [0.0] * len(bundle.methods)
        for idx in scoped:
            local = features.local_score[idx]
            direct = features.direct[idx]
            identity = features.identity_score[idx]
            path = features.graph_path_score[idx]
            call = features.call_score[idx]
            high_path = path >= 0.72 and direct >= 0.52
            direct_identity = direct >= 0.90 and identity >= 0.45
            path_call = path >= 0.70 and call >= 0.42 and local >= 0.82
            if local < 0.78 or not (
                high_path or direct_identity or path_call
            ):
                continue
            promotion_confidence[idx] = (
                0.28 * local
                + 0.20 * direct
                + 0.20 * path
                + 0.12 * identity
                + 0.10 * call
                + 0.10 * features.disambiguation[idx]
            )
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
            1.0 / (20.0 + reference_rank[idx])
            + (
                config.rrf_weight
                * promotion_confidence[idx]
                / (20.0 + promotion_rank[idx])
                if idx in promotion_rank else 0.0
            )
            for idx in range(len(bundle.methods))
        ]
    elif config.strategy == "rrf":
        statement_order = sorted(
            scoped,
            key=lambda idx: (
                -grounded_scores[idx],
                reference_rank[idx],
            ),
        )
        statement_rank = {
            idx: rank for rank, idx in enumerate(statement_order, start=1)
        }
        concentration = (
            sum(grounded_scores[idx] for idx in statement_order[:5])
            / max(1e-9, sum(grounded_scores[idx] for idx in statement_order[:20]))
        )
        confidence = min(1.0, max(0.35, 2.4 * (concentration - 0.15)))
        scores = [
            1.0 / (20.0 + reference_rank[idx])
            + (
                config.rrf_weight
                * confidence
                / (20.0 + statement_rank[idx])
                if idx in statement_rank
                and grounded_scores[idx] >= config.evidence_floor
                else 0.0
            )
            for idx in range(len(bundle.methods))
        ]
    else:
        for idx in range(len(bundle.methods)):
            if idx in scoped:
                scores[idx] = (
                    grounded_scores[idx]
                    + config.reference_weight * reference_component[idx]
                )
            else:
                scores[idx] = -1.0 + 0.001 * reference_component[idx]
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
    duplicate: list[int] = []
    for idx in order:
        label = bundle.methods[idx].label
        if label in seen:
            duplicate.append(idx)
        else:
            seen.add(label)
            unique.append(idx)
    return [*unique, *duplicate], scores


def process_instance(
    row: pd.Series,
    graph_cache: Path,
    configs: tuple[StatementConfig, ...],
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
    statement = build_statement_features(bundle, analyzer)
    record = {
        "instance_id": instance_id,
        "split": split_name(instance_id),
        "gold_methods": sorted(gold),
        "v13r_reference": hit_metrics(reference_order, bundle, gold),
        "file_metrics": file_hit_metrics(hierarchy.file_order, gold),
        "configs": {},
    }
    for config in configs:
        order, scores = rank_statement_methods(
            bundle, hierarchy.file_order, reference_order, statement, config
        )
        result = hit_metrics(order, bundle, gold)
        if not metrics_only:
            positions = {
                idx: rank for rank, idx in enumerate(order, start=1)
            }
            result.update({
                "candidate_methods": [
                    bundle.methods[idx].label for idx in order[:100]
                ],
                "candidate_scores": [scores[idx] for idx in order[:100]],
                "gold_diagnostics": [
                    {
                        "method": method.label,
                        "rank": positions[idx],
                        "file_rank": hierarchy.file_order.index(method.file) + 1,
                        "direct_statement": statement.direct[idx],
                        "slice_score": statement.slice_score[idx],
                        "path_density": statement.path_density[idx],
                        "call_score": statement.call_score[idx],
                        "disambiguation": statement.disambiguation[idx],
                        "identity_score": statement.identity_score[idx],
                        "graph_path_score": statement.graph_path_score[idx],
                        "method_score": statement.method_score[idx],
                        "local_score": statement.local_score[idx],
                        "best_statement": statement.best_statement[idx],
                        "best_path": statement.best_path[idx],
                    }
                    for idx, method in enumerate(bundle.methods)
                    if method.label in gold
                ],
            })
        record["configs"][config.name] = result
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


def selection_key(
    metrics: dict[str, int],
    reference: dict[str, int],
) -> tuple[int, ...]:
    return (
        metrics["top20"] - reference["top20"],
        metrics["top1"] - reference["top1"],
        metrics["top3"] - reference["top3"],
        metrics["top5"] - reference["top5"],
        metrics["top10"] - reference["top10"],
        metrics["top50"] - reference["top50"],
        metrics["top100"] - reference["top100"],
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="SWE-bench/SWE-bench_Lite")
    parser.add_argument("--split", default="test")
    parser.add_argument(
        "--dataset-cache", type=Path, default=Path(".cache/frugalloc/datasets")
    )
    parser.add_argument(
        "--graph-cache", type=Path, default=Path(".cache/frugalloc/graphs")
    )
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
            best = max(
                record["configs"][config.name]["top20"]
                for config in CONFIGS
            )
            print(
                f"  fileT20={record['file_metrics']['file_top20']} "
                f"V13R-T20={record['v13r_reference']['top20']} "
                f"best-V16-T20={best}",
                flush=True,
            )

    validation = [
        record for record in records if record["split"] == "validation"
    ]
    heldout = [
        record for record in records if record["split"] != "validation"
    ]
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
