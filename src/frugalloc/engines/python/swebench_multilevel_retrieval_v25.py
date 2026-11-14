#!/usr/bin/env python3
"""Independent function and statement discovery for the V25 pipeline."""

from __future__ import annotations

import math
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass, field

from swebench_program_graph_v11 import GraphBundle
from swebench_stage1_graph_router_v22 import build_method_adjacency
from swebench_stage1_program_graph_v11 import normalize
from swebench_stage1_statement_v16 import StatementFeatures
from swebench_static_stage1 import extract_issue_signals, split_identifier


METHOD_RELATIONS = (
    "callers",
    "callees",
    "data_producers",
    "data_consumers",
    "overrides",
    "same_class",
)


@dataclass
class MethodEvidence:
    origins: list[str] = field(default_factory=list)
    behavior_terms: list[str] = field(default_factory=list)
    graph_paths: list[str] = field(default_factory=list)
    statements: list[str] = field(default_factory=list)
    relations: list[str] = field(default_factory=list)
    file_probability: float = 0.0


@dataclass
class MethodRetrievalResult:
    pool: list[int]
    channels: dict[str, list[float]]
    static_scores: list[float]
    evidence: dict[int, MethodEvidence]

    def serializable(self, bundle: GraphBundle) -> dict:
        return {
            "pool": [bundle.methods[index].label for index in self.pool],
            "channels": {
                name: {
                    bundle.methods[index].label: values[index]
                    for index in self.pool
                }
                for name, values in self.channels.items()
            },
            "static_scores": {
                bundle.methods[index].label: self.static_scores[index]
                for index in self.pool
            },
            "evidence": {
                bundle.methods[index].label: asdict(self.evidence[index])
                for index in self.pool
            },
        }


@dataclass(frozen=True)
class StatementCandidate:
    key: str
    method_index: int
    node_id: int
    file: str
    start: int
    end: int
    kind: str
    text: str


@dataclass
class StatementEvidence:
    terms: list[str] = field(default_factory=list)
    definitions: list[str] = field(default_factory=list)
    uses: list[str] = field(default_factory=list)
    relations: list[str] = field(default_factory=list)
    method_probability: float = 0.0


@dataclass
class StatementRetrievalResult:
    pool: list[StatementCandidate]
    static_scores: dict[str, float]
    evidence: dict[str, StatementEvidence]
    adjacency: dict[str, list[tuple[str, str, float]]]

    def serializable(self) -> dict:
        return {
            "pool": [asdict(candidate) for candidate in self.pool],
            "static_scores": self.static_scores,
            "evidence": {
                key: asdict(value) for key, value in self.evidence.items()
            },
            "adjacency": self.adjacency,
        }


def _scale_list(values: list[float]) -> list[float]:
    return normalize(values)


def _bm25(
    documents: dict[int, Counter[str]],
    query: list[str],
) -> tuple[dict[int, float], dict[int, list[str]]]:
    if not documents:
        return {}, {}
    query_counts = Counter(query)
    document_frequency: Counter[str] = Counter()
    for tokens in documents.values():
        document_frequency.update(tokens.keys())
    count = len(documents)
    average_length = max(
        1.0,
        sum(sum(tokens.values()) for tokens in documents.values()) / count,
    )
    raw: dict[int, float] = {}
    terms: dict[int, list[str]] = {}
    for key, tokens in documents.items():
        length = sum(tokens.values())
        contributions: list[tuple[float, str]] = []
        score = 0.0
        for token, query_weight in query_counts.items():
            frequency = tokens[token]
            if not frequency:
                continue
            inverse_document = math.log(
                1.0
                + (count - document_frequency[token] + 0.5)
                / (document_frequency[token] + 0.5)
            )
            denominator = frequency + 1.2 * (
                0.25 + 0.75 * length / average_length
            )
            contribution = (
                query_weight * inverse_document * frequency * 2.2 / denominator
            )
            score += contribution
            contributions.append((contribution, token))
        raw[key] = score
        terms[key] = [
            token
            for _, token in sorted(contributions, reverse=True)[:8]
        ]
    names = list(raw)
    scaled = normalize([raw[name] for name in names])
    return dict(zip(names, scaled)), terms


def _masked_method_query(problem: str) -> list[str]:
    signals = extract_issue_signals(problem)
    masked = set(signals.strong_symbols) | set(signals.method_symbols)
    for value in (*signals.qualified_symbols, *signals.file_hints):
        masked.update(split_identifier(value))
    query = [
        token
        for token in signals.behavior_tokens
        if token not in masked and len(token) > 1
    ]
    return query or [
        token
        for token in signals.query_tokens
        if token not in masked and len(token) > 1
    ]


def global_method_behavior(
    bundle: GraphBundle,
    problem: str,
) -> tuple[list[float], dict[int, list[str]]]:
    documents: dict[int, Counter[str]] = {}
    for index, method in enumerate(bundle.methods):
        tokens = Counter(split_identifier(method.qualname))
        tokens.update(split_identifier(method.signature))
        tokens.update(split_identifier(method.file))
        if index < len(bundle.local_graphs):
            for text in bundle.local_graphs[index].statement_text.values():
                tokens.update(split_identifier(text))
        documents[index] = tokens
    scores, terms = _bm25(documents, _masked_method_query(problem))
    return [scores.get(index, 0.0) for index in range(len(bundle.methods))], terms


def global_statement_method_scores(
    statement: StatementFeatures,
) -> list[float]:
    raw = [
        0.25 * statement.direct[index]
        + 0.24 * statement.slice_score[index]
        + 0.14 * statement.path_density[index]
        + 0.12 * statement.graph_path_score[index]
        + 0.10 * statement.call_score[index]
        + 0.08 * statement.identity_score[index]
        + 0.07 * statement.disambiguation[index]
        for index in range(len(statement.direct))
    ]
    return _scale_list(raw)


def _explicit_method_seeds(
    bundle: GraphBundle,
    problem: str,
) -> dict[int, float]:
    signals = extract_issue_signals(problem)
    short = set(signals.method_symbols)
    qualified = set(signals.qualified_symbols)
    frequency: Counter[str] = Counter(
        method.qualname.rsplit(".", 1)[-1].lower()
        for method in bundle.methods
    )
    seeds: dict[int, float] = {}
    for index, method in enumerate(bundle.methods):
        name = method.qualname.lower()
        leaf = name.rsplit(".", 1)[-1]
        if any(name.endswith(value) or value.endswith(name) for value in qualified):
            seeds[index] = 1.0
        elif leaf in short:
            seeds[index] = 0.72 / math.sqrt(max(1, frequency[leaf]))
    return seeds


def method_graph_support(
    bundle: GraphBundle,
    problem: str,
    behavior: list[float],
    statement_scores: list[float],
    max_depth: int = 2,
) -> tuple[list[float], dict[int, list[str]]]:
    adjacency = build_method_adjacency(bundle)
    relation_weights = {
        "callers": 0.36,
        "callees": 0.82,
        "data_producers": 0.90,
        "data_consumers": 0.68,
        "overrides": 0.70,
        "same_class": 0.14,
    }
    seeds = _explicit_method_seeds(bundle, problem)
    for index in sorted(
        range(len(bundle.methods)),
        key=lambda item: (
            -max(behavior[item], statement_scores[item]),
            bundle.methods[item].file,
            bundle.methods[item].start,
        ),
    )[:24]:
        seeds[index] = max(
            seeds.get(index, 0.0),
            0.55 * max(behavior[index], statement_scores[index]),
        )

    support = [0.0] * len(bundle.methods)
    paths: dict[int, list[tuple[float, str]]] = defaultdict(list)
    queue: deque[tuple[int, float, int, tuple[int, ...], str]] = deque()
    best: dict[tuple[int, int], float] = {}
    for index, value in sorted(seeds.items(), key=lambda item: -item[1])[:32]:
        if value >= 0.08:
            queue.append((index, value, 0, (index,), bundle.methods[index].label))
            best[(index, 0)] = value
    while queue:
        source, value, depth, visited, rendered = queue.popleft()
        if depth >= max_depth:
            continue
        for relation in METHOD_RELATIONS:
            targets = adjacency[relation][source]
            for target in sorted(targets)[:24]:
                if target in visited:
                    continue
                propagated = (
                    value * relation_weights[relation] * (0.76 ** depth)
                )
                if propagated < 0.025:
                    continue
                state = (target, depth + 1)
                if propagated <= best.get(state, 0.0):
                    continue
                best[state] = propagated
                path = (
                    f"{rendered} -> {relation}:"
                    f"{bundle.methods[target].label}"
                )
                support[target] = max(support[target], propagated)
                paths[target].append((propagated, path))
                queue.append(
                    (target, propagated, depth + 1, (*visited, target), path)
                )
    return _scale_list(support), {
        index: [text for _, text in sorted(values, reverse=True)[:3]]
        for index, values in paths.items()
    }


def _round_robin_indices(
    orders: list[list[int]],
    size: int,
) -> list[int]:
    selected: list[int] = []
    seen: set[int] = set()
    position = 0
    while len(selected) < size and any(position < len(order) for order in orders):
        for order in orders:
            if position >= len(order):
                continue
            index = order[position]
            if index not in seen:
                selected.append(index)
                seen.add(index)
                if len(selected) >= size:
                    break
        position += 1
    return selected


def build_method_retrieval(
    bundle: GraphBundle,
    problem: str,
    statement: StatementFeatures,
    file_probabilities: dict[str, float],
    pool_size: int = 64,
) -> MethodRetrievalResult:
    behavior, terms = global_method_behavior(bundle, problem)
    statement_scores = global_statement_method_scores(statement)
    graph, graph_paths = method_graph_support(
        bundle, problem, behavior, statement_scores
    )
    file_prior = _scale_list([
        file_probabilities.get(method.file, 0.0)
        for method in bundle.methods
    ])
    static = _scale_list([
        0.32 * behavior[index]
        + 0.32 * statement_scores[index]
        + 0.24 * graph[index]
        + 0.12 * file_prior[index]
        for index in range(len(bundle.methods))
    ])
    channel_values = {
        "behavior": behavior,
        "statement": statement_scores,
        "graph": graph,
        "file_prior": file_prior,
    }
    orders = [
        sorted(
            range(len(bundle.methods)),
            key=lambda index, values=values: (
                -values[index],
                bundle.methods[index].file,
                bundle.methods[index].start,
            ),
        )
        for values in channel_values.values()
    ]
    pool = _round_robin_indices(orders, pool_size)
    adjacency = build_method_adjacency(bundle)
    evidence: dict[int, MethodEvidence] = {}
    for index in pool:
        origins = [
            name
            for name, values in channel_values.items()
            if index in set(
                sorted(
                    range(len(bundle.methods)),
                    key=lambda item: -values[item],
                )[: max(12, pool_size // 3)]
            )
        ]
        relations = [
            f"{name}:{len(adjacency[name][index])}"
            for name in METHOD_RELATIONS
            if adjacency[name][index]
        ]
        statements = []
        if statement.best_statement[index]:
            statements.append(
                " ".join(statement.best_statement[index].split())[:180]
            )
        if index < len(bundle.local_graphs):
            local = bundle.local_graphs[index]
            statements.extend([
                " ".join(text.split())[:180]
                for _, text in sorted(local.statement_text.items())[:4]
                if " ".join(text.split())[:180] not in statements
            ])
        evidence[index] = MethodEvidence(
            origins=origins,
            behavior_terms=terms.get(index, []),
            graph_paths=graph_paths.get(index, []),
            statements=statements,
            relations=relations,
            file_probability=file_probabilities.get(
                bundle.methods[index].file, 0.0
            ),
        )
    return MethodRetrievalResult(
        pool=pool,
        channels=channel_values,
        static_scores=static,
        evidence=evidence,
    )


def method_relation_graph(
    bundle: GraphBundle,
    indices: set[int] | None = None,
) -> dict[int, list[tuple[int, str, float]]]:
    adjacency = build_method_adjacency(bundle)
    weights = {
        "callers": 0.32,
        "callees": 0.78,
        "data_producers": 0.88,
        "data_consumers": 0.66,
        "overrides": 0.62,
        "same_class": 0.10,
    }
    result: dict[int, list[tuple[int, str, float]]] = defaultdict(list)
    for source in range(len(bundle.methods)):
        if indices is not None and source not in indices:
            continue
        for relation in METHOD_RELATIONS:
            for target in adjacency[relation][source]:
                if indices is not None and target not in indices:
                    continue
                result[source].append((target, relation, weights[relation]))
    return dict(result)


def _statement_relations(local) -> dict[int, list[tuple[int, str, float]]]:
    result: dict[int, list[tuple[int, str, float]]] = defaultdict(list)
    for relation, edges, weight in (
        ("ddg", local.ddg_edges, 0.92),
        ("cdg", local.cdg_edges, 0.78),
        ("cfg", local.cfg_edges, 0.40),
    ):
        for source, target in edges:
            if source in local.statement_text and target in local.statement_text:
                result[source].append((target, relation, weight))
                reverse = "ddg_from" if relation == "ddg" else f"{relation}_from"
                result[target].append((source, reverse, weight * 0.55))
    return result


def build_statement_retrieval(
    bundle: GraphBundle,
    problem: str,
    method_order: list[int],
    method_probabilities: dict[int, float],
    pool_size: int = 100,
) -> StatementRetrievalResult:
    signals = extract_issue_signals(problem)
    query = Counter(signals.query_tokens)
    strong = set(signals.strong_symbols)
    candidates: list[StatementCandidate] = []
    raw: dict[str, float] = {}
    evidence: dict[str, StatementEvidence] = {}
    all_adjacency: dict[str, list[tuple[str, str, float]]] = defaultdict(list)
    method_rank = {
        index: rank for rank, index in enumerate(method_order, start=1)
    }

    for index, local in enumerate(bundle.local_graphs):
        method = bundle.methods[index]
        relations = _statement_relations(local)
        for node_id, text in local.statement_text.items():
            if node_id >= len(local.nodes):
                continue
            kind, start, end, _ = local.nodes[node_id]
            if start <= 0:
                continue
            key = f"{index}:{node_id}"
            tokens = Counter(split_identifier(text))
            overlap = set(tokens) & set(query)
            lexical = sum(
                query[token] * (2.0 if token in strong else 1.0)
                for token in overlap
            ) / math.sqrt(max(3, sum(tokens.values())))
            definitions = list(local.definitions.get(node_id, ()))
            uses = list(local.uses.get(node_id, ()))
            identity = len(
                set(split_identifier(" ".join((*definitions, *uses))))
                & strong
            )
            density = sum(weight for _, _, weight in relations.get(node_id, ()))
            method_probability = method_probabilities.get(index, 0.0)
            rank_support = 1.0 / math.sqrt(method_rank.get(index, 500))
            raw[key] = (
                0.42 * lexical
                + 0.18 * identity
                + 0.14 * density
                + 0.18 * method_probability
                + 0.08 * rank_support
            )
            candidate = StatementCandidate(
                key=key,
                method_index=index,
                node_id=node_id,
                file=method.file,
                start=start,
                end=end,
                kind=kind,
                text=" ".join(text.split())[:500],
            )
            candidates.append(candidate)
            evidence[key] = StatementEvidence(
                terms=sorted(overlap)[:8],
                definitions=definitions[:8],
                uses=uses[:8],
                relations=[
                    f"{relation}:{target}"
                    for target, relation, _ in relations.get(node_id, ())[:8]
                ],
                method_probability=method_probability,
            )
            for target, relation, weight in relations.get(node_id, ()):
                all_adjacency[key].append(
                    (f"{index}:{target}", relation, weight)
                )

    if not candidates:
        return StatementRetrievalResult([], {}, {}, {})
    keys = [candidate.key for candidate in candidates]
    normalized = dict(zip(keys, normalize([raw[key] for key in keys])))
    by_method: dict[int, list[StatementCandidate]] = defaultdict(list)
    for candidate in candidates:
        by_method[candidate.method_index].append(candidate)
    selected: list[StatementCandidate] = []
    seen: set[str] = set()
    # Preserve complete local context for the five strongest methods when it
    # fits. For unusually large methods, allocate source-ordered statements
    # round-robin so one method cannot consume the whole statement budget.
    context_budget = round(0.70 * pool_size)
    context_groups = [
        sorted(by_method.get(index, ()), key=lambda candidate: candidate.start)
        for index in method_order[:5]
    ]
    if sum(len(group) for group in context_groups) <= context_budget:
        context_order = [candidate for group in context_groups for candidate in group]
    else:
        context_order = []
        position = 0
        while len(context_order) < context_budget and any(
            position < len(group) for group in context_groups
        ):
            for group in context_groups:
                if position < len(group):
                    context_order.append(group[position])
                    if len(context_order) >= context_budget:
                        break
            position += 1
    for candidate in context_order:
        if candidate.key not in seen:
            selected.append(candidate)
            seen.add(candidate.key)

    # Give the next ten methods a smaller evidence-oriented allocation while
    # reserving at least ten percent of the pool for repository-wide fallback.
    scoped_limit = round(0.90 * pool_size)
    for index in method_order[5:15]:
        ordered = sorted(
            by_method.get(index, ()),
            key=lambda candidate: (
                -normalized[candidate.key],
                candidate.start,
            ),
        )
        for candidate in ordered[:5]:
            if candidate.key not in seen:
                selected.append(candidate)
                seen.add(candidate.key)
                if len(selected) >= scoped_limit:
                    break
        if len(selected) >= scoped_limit:
            break
    # Repository-wide fallback keeps strong statements outside the currently
    # leading methods eligible for the final statement ranker.
    for candidate in sorted(
        candidates,
        key=lambda item: (-normalized[item.key], item.file, item.start),
    ):
        if len(selected) >= pool_size:
            break
        if candidate.key not in seen:
            selected.append(candidate)
            seen.add(candidate.key)
    selected_keys = {candidate.key for candidate in selected}
    return StatementRetrievalResult(
        pool=selected[:pool_size],
        static_scores={
            key: value for key, value in normalized.items() if key in selected_keys
        },
        evidence={
            key: value for key, value in evidence.items() if key in selected_keys
        },
        adjacency={
            key: [
                edge for edge in edges if edge[0] in selected_keys
            ]
            for key, edges in all_adjacency.items()
            if key in selected_keys
        },
    )
