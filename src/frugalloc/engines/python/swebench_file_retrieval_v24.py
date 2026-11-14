#!/usr/bin/env python3
"""Multi-source file retrieval for coarse-to-fine fault localization.

The retriever deliberately separates symptom anchors from root-cause
evidence. Explicit issue entities seed structural tracing, while masked
behavior retrieval and lower-level method/statement evidence can discover
files that the issue never names.
"""

from __future__ import annotations

import math
import re
import subprocess
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass, field
from pathlib import Path

from swebench_program_graph_v11 import GraphBundle
from swebench_stage1_hierarchical_v15 import method_files
from swebench_stage1_program_graph_v11 import normalize
from swebench_stage1_statement_v16 import StatementFeatures
from swebench_static_stage1 import (
    extract_issue_signals,
    split_identifier,
)


CHANNEL_NAMES = (
    "identity",
    "implementation",
    "statement",
    "relation",
    "error",
)
POOL_CHANNEL_NAMES = (
    "identity",
    "implementation",
    "statement",
    "relation",
    "error",
)

RELATION_INVERSES = {
    "imports": "imported_by",
    "imported_by": "imports",
    "calls_into": "called_from",
    "called_from": "calls_into",
    "exception_source": "exception_to_caller",
    "exception_to_caller": "exception_source",
    "overrides": "overridden_by",
    "overridden_by": "overrides",
    "inherits": "inherited_by",
    "inherited_by": "inherits",
    "data_producer": "data_consumer",
    "data_consumer": "data_producer",
}

RELATION_FAMILIES = {
    relation: "|".join(sorted((relation, inverse)))
    for relation, inverse in RELATION_INVERSES.items()
}

RELATION_EDGE_LIMITS = {
    "inherits": 64,
    "inherited_by": 64,
    "overrides": 64,
    "overridden_by": 64,
    "data_producer": 32,
    "data_consumer": 32,
}


@dataclass
class FileEvidence:
    anchor_reasons: list[str] = field(default_factory=list)
    behavior_terms: list[str] = field(default_factory=list)
    structural_paths: list[str] = field(default_factory=list)
    implementation_lines: list[str] = field(default_factory=list)
    child_methods: list[str] = field(default_factory=list)


@dataclass
class MultiSourceFileResult:
    channels: dict[str, dict[str, float]]
    pool: list[str]
    static_scores: dict[str, float]
    evidence: dict[str, FileEvidence]
    masked_behavior_tokens: list[str]

    def serializable(self) -> dict:
        return {
            "channel_semantics": {
                "identity": "explicit symptom anchor",
                "implementation": "explicit implementation identity",
                "statement": "entity-masked global behavior retrieval",
                "relation": "anchor-conditioned cross-file trace",
                "error": "global method/statement backfill",
            },
            "pool": self.pool,
            "static_scores": self.static_scores,
            "masked_behavior_tokens": self.masked_behavior_tokens,
            "channels": self.channels,
            "evidence": {
                name: asdict(value) for name, value in self.evidence.items()
            },
        }


def _scaled(values: dict[str, float]) -> dict[str, float]:
    names = list(values)
    return dict(zip(names, normalize([values[name] for name in names])))


def _normalized_path(value: str) -> str:
    return value.replace("\\", "/").lower().lstrip("./")


def _path_suffix_matches(left: str, right: str) -> bool:
    """Match repository and traceback paths only at component boundaries."""
    left = _normalized_path(left)
    right = _normalized_path(right)
    return (
        left == right
        or left.endswith(f"/{right}")
        or right.endswith(f"/{left}")
    )


def relation_family(relation: str) -> str:
    normalized = re.sub(r"[^a-z_]", "", relation.lower())
    return RELATION_FAMILIES.get(normalized, normalized)


def relation_stratified_edges(
    edges: list[tuple[str, str, float]],
) -> list[tuple[str, str, float]]:
    """Retain evidence per relation so high-degree call edges cannot hide it."""
    grouped: dict[str, list[tuple[str, str, float]]] = defaultdict(list)
    for edge in edges:
        grouped[edge[1]].append(edge)
    selected: list[tuple[str, str, float]] = []
    for relation in sorted(grouped):
        limit = RELATION_EDGE_LIMITS.get(relation, 24)
        selected.extend(sorted(
            grouped[relation],
            key=lambda item: (-item[2], item[0]),
        )[:limit])
    return sorted(
        selected,
        key=lambda item: (-item[2], item[1], item[0]),
    )


def _module_like_hints(problem: str) -> tuple[set[str], set[str]]:
    """Extract module and configured backend names, including fenced examples."""
    dotted = {
        value.lower()
        for value in re.findall(
            r"\b[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+\b",
            problem,
        )
    }
    configured = {
        value.lower()
        for value in re.findall(
            r"\b(?:format|formatter|reader|writer|backend|plugin|renderer)"
            r"\s*=\s*[\"']([A-Za-z_][A-Za-z0-9_.-]+)[\"']",
            problem,
            flags=re.IGNORECASE,
        )
    }
    return dotted, configured


def _module_file_matches(file_name: str, dotted: str) -> bool:
    module_path = dotted.strip(".").replace(".", "/")
    if not module_path or any(part.startswith("__") for part in module_path.split("/")):
        return False
    normalized_file = _normalized_path(file_name)
    candidates = (
        f"{module_path}.py",
        f"{module_path}/__init__.py",
    )
    return any(
        normalized_file == candidate
        or normalized_file.endswith(f"/{candidate}")
        for candidate in candidates
    )


def masked_behavior_query(problem: str) -> list[str]:
    """Return behavior words after removing explicit code-entity vocabulary."""
    signals = extract_issue_signals(problem)
    masked: set[str] = set(signals.strong_symbols)
    masked.update(signals.method_symbols)
    for value in (*signals.qualified_symbols, *signals.file_hints):
        masked.update(split_identifier(value))
    tokens = [
        token
        for token in signals.behavior_tokens
        if token not in masked and len(token) > 1
    ]
    return tokens or [
        token
        for token in signals.query_tokens
        if token not in masked and len(token) > 1
    ]


def resolve_explicit_anchors(
    bundle: GraphBundle,
    problem: str,
    preserve_ambiguity_confidence: bool = False,
) -> tuple[dict[str, float], dict[str, list[str]]]:
    """Map explicit issue entities to files without treating them as causes."""
    signals = extract_issue_signals(problem)
    files = sorted({method.file for method in bundle.methods})
    reasons: dict[str, list[str]] = defaultdict(list)
    raw = {file_name: 0.0 for file_name in files}

    for hint in signals.file_hints:
        normalized_hint = _normalized_path(hint)
        for file_name in files:
            normalized_file = _normalized_path(file_name)
            if normalized_file == normalized_hint:
                raw[file_name] = max(raw[file_name], 1.0)
                reasons[file_name].append(f"file:{hint}")
            elif _path_suffix_matches(normalized_file, normalized_hint):
                raw[file_name] = max(raw[file_name], 0.92)
                reasons[file_name].append(f"file-suffix:{hint}")

    module_hints, configured_hints = _module_like_hints(problem)
    for hint in sorted(module_hints | configured_hints):
        for file_name in files:
            if not _module_file_matches(file_name, hint):
                continue
            # A configured backend names the intended implementation, while
            # traceback paths usually identify symptom locations.
            score = 1.18 if hint in configured_hints else 0.82
            raw[file_name] = max(raw[file_name], score)
            kind = "configured-module" if hint in configured_hints else "module"
            reasons[file_name].append(f"{kind}:{hint}")

    symbol_frequency: Counter[str] = Counter()
    class_frequency: Counter[str] = Counter()
    method_symbols: dict[int, set[str]] = {}
    class_symbols: dict[int, set[str]] = {}
    for index, method in enumerate(bundle.methods):
        symbols = {
            method.qualname.lower(),
            method.qualname.rsplit(".", 1)[-1].lower(),
        }
        method_symbols[index] = symbols
        symbol_frequency.update(symbols)
        # A class with no separately represented class node is still visible in
        # every qualified method name (``Class.method``).  Earlier versions only
        # indexed the full qualified name and the method suffix, so an issue that
        # explicitly named ``TextChoices`` could not resolve its defining file.
        # Keep class declarations as their own, ambiguity-normalized evidence.
        parts = method.qualname.split(".")
        classes = {part.lower() for part in parts[:-1] if part}
        class_symbols[index] = classes
        class_frequency.update(classes)

    explicit_entities = {
        value.lower()
        for value in (
            *signals.strong_symbols,
            *signals.method_symbols,
        )
        if value and value.lower() not in {
            "class", "object", "model", "base", "meta", "type",
            "value", "values", "result", "error", "exception",
        }
    }

    for index, method in enumerate(bundle.methods):
        symbols = method_symbols[index]
        qualified_name = method.qualname.lower()
        qualified_hits = [
            symbol
            for symbol in signals.qualified_symbols
            if qualified_name.endswith(symbol)
            or symbol.endswith(qualified_name)
        ]
        short_hits = symbols & set(signals.method_symbols)
        if qualified_hits:
            raw[method.file] = max(raw[method.file], 1.12)
            reasons[method.file].extend(
                f"qualified:{value}" for value in qualified_hits
            )
        for symbol in short_hits:
            ambiguity = max(1, symbol_frequency[symbol])
            score = 0.72 / math.sqrt(ambiguity)
            raw[method.file] = max(raw[method.file], score)
            reasons[method.file].append(f"method:{symbol}")
        for symbol in class_symbols[index] & explicit_entities:
            ambiguity = max(1, class_frequency[symbol])
            score = 0.86 / math.sqrt(ambiguity)
            raw[method.file] = max(raw[method.file], score)
            reasons[method.file].append(f"class:{symbol}")

    # Min-max normalization makes the strongest anchor equal to 1.0 even when
    # every match is an ambiguous short method name (for example ``all`` or
    # ``save``). In that case it erases the frequency penalty above and turns
    # weak reproduction-code mentions into high-confidence graph seeds. The
    # calibrated mode preserves the absolute ambiguity confidence and reuses
    # the existing 0.18 graph-expansion threshold as the reliability floor.
    anchor_scores = (
        {
            file_name: min(1.0, value) if value >= 0.18 else 0.0
            for file_name, value in raw.items()
        }
        if preserve_ambiguity_confidence
        else _scaled(raw)
    )
    return anchor_scores, {
        file_name: sorted(set(values))
        for file_name, values in reasons.items()
    }


def implementation_anchor_scores(
    files: list[str],
    reasons: dict[str, list[str]],
) -> dict[str, float]:
    """Separate root-oriented entities from traceback symptom locations."""
    raw: dict[str, float] = {}
    for file_name in files:
        value = 0.0
        for reason in reasons.get(file_name, ()):
            if reason.startswith("configured-module:"):
                value = max(value, 1.0)
            elif reason.startswith("qualified:"):
                value = max(value, 0.90)
            elif reason.startswith("class:"):
                value = max(value, 0.82)
            elif reason.startswith("module:"):
                value = max(value, 0.55)
        raw[file_name] = value
    return _scaled(raw)


def _file_documents(bundle: GraphBundle) -> dict[str, Counter[str]]:
    documents: dict[str, Counter[str]] = defaultdict(Counter)
    for index, method in enumerate(bundle.methods):
        documents[method.file].update(split_identifier(method.file))
        documents[method.file].update(split_identifier(method.qualname))
        documents[method.file].update(split_identifier(method.signature))
        if index < len(bundle.local_graphs):
            local = bundle.local_graphs[index]
            for text in local.statement_text.values():
                documents[method.file].update(split_identifier(text))
    return documents


def global_behavior_scores(
    bundle: GraphBundle,
    problem: str,
) -> tuple[dict[str, float], dict[str, list[str]], list[str]]:
    """BM25-like whole-repository retrieval using entity-masked behavior."""
    query = masked_behavior_query(problem)
    query_counts = Counter(query)
    documents = _file_documents(bundle)
    file_count = max(1, len(documents))
    document_frequency: Counter[str] = Counter()
    for tokens in documents.values():
        document_frequency.update(tokens.keys())
    average_length = (
        sum(sum(tokens.values()) for tokens in documents.values()) / file_count
    )
    average_length = max(1.0, average_length)

    raw: dict[str, float] = {}
    matched: dict[str, list[str]] = {}
    for file_name, tokens in documents.items():
        length = sum(tokens.values())
        contributions: list[tuple[float, str]] = []
        score = 0.0
        for token, query_weight in query_counts.items():
            frequency = tokens[token]
            if not frequency:
                continue
            inverse_document = math.log(
                1.0
                + (file_count - document_frequency[token] + 0.5)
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
        raw[file_name] = score
        matched[file_name] = [
            token
            for _, token in sorted(contributions, reverse=True)[:8]
        ]
    return _scaled(raw), matched, query


def anchor_conditioned_trace(
    bundle: GraphBundle,
    anchors: dict[str, float],
    max_depth: int = 3,
) -> tuple[dict[str, float], dict[str, list[str]]]:
    """Trace several structural branches from symptoms instead of one path."""
    files = sorted({method.file for method in bundle.methods})
    adjacency = complete_file_graph(bundle)
    support = {file_name: 0.0 for file_name in files}
    paths: dict[str, list[tuple[float, str]]] = defaultdict(list)
    queue: deque[tuple[str, float, int, tuple[str, ...], str]] = deque()
    best: dict[tuple[str, int], float] = {}

    seeds = sorted(anchors, key=lambda name: (-anchors[name], name))[:12]
    for file_name in seeds:
        if anchors[file_name] < 0.18:
            continue
        queue.append(
            (file_name, anchors[file_name], 0, (file_name,), file_name)
        )
        best[(file_name, 0)] = anchors[file_name]

    while queue:
        source, value, depth, visited, rendered_prefix = queue.popleft()
        if depth >= max_depth:
            continue
        edges = relation_stratified_edges(adjacency.get(source, ()))
        for target, relation, weight in edges:
            if target in visited:
                continue
            propagated = value * weight * (0.78 ** depth)
            if propagated < 0.025:
                continue
            state = (target, depth + 1)
            if propagated <= best.get(state, 0.0):
                continue
            best[state] = propagated
            rendered = f"{rendered_prefix} -> {relation}:{target}"
            paths[target].append((propagated, rendered))
            support[target] = max(support[target], propagated)
            queue.append(
                (
                    target,
                    propagated,
                    depth + 1,
                    (*visited, target),
                    rendered,
                )
            )

    rendered_paths = {
        file_name: [
            text
            for _, text in sorted(values, reverse=True)[:3]
        ]
        for file_name, values in paths.items()
    }
    return _scaled(support), rendered_paths


def complete_file_graph(
    bundle: GraphBundle,
) -> dict[str, list[tuple[str, str, float]]]:
    """Project repository relations onto files with causal direction labels."""
    graph = bundle.repository_graph
    method_count = len(bundle.methods)
    adjacency: dict[str, dict[tuple[str, str], float]] = defaultdict(dict)

    def add(source: str, target: str, relation: str, weight: float) -> None:
        if source == target:
            return
        key = (target, relation)
        adjacency[source][key] = max(weight, adjacency[source].get(key, 0.0))

    file_nodes = {
        node: label
        for node, (kind, label) in enumerate(
            zip(graph.node_types, graph.node_labels)
        )
        if kind == "file"
    }
    class_files = {
        node: label.split("::", 1)[0]
        for node, (kind, label) in enumerate(
            zip(graph.node_types, graph.node_labels)
        )
        if kind == "class" and "::" in label
    }

    for source, target in graph.edges.get("imports", ()):
        if source in file_nodes and target in file_nodes:
            left, right = file_nodes[source], file_nodes[target]
            add(left, right, "imports", 0.62)
            add(right, left, "imported_by", 0.20)

    raises = {
        local.method_index
        for local in bundle.local_graphs
        if any(
            re.search(r"\b(raise|throw)\b", text, re.IGNORECASE)
            for text in local.statement_text.values()
        )
    }
    call_counts: Counter[tuple[str, str]] = Counter()
    exception_counts: Counter[tuple[str, str]] = Counter()
    for source, target in graph.edges.get("calls", ()):
        if source >= method_count or target >= method_count:
            continue
        left = bundle.methods[source].file
        right = bundle.methods[target].file
        if left == right:
            continue
        call_counts[(left, right)] += 1
        if target in raises:
            exception_counts[(left, right)] += 1
    for (left, right), count in call_counts.items():
        strength = min(1.0, math.log1p(count) / 2.0)
        add(left, right, "calls_into", 0.58 + 0.30 * strength)
        add(right, left, "called_from", 0.24 + 0.16 * strength)
    for (left, right), count in exception_counts.items():
        strength = min(1.0, math.log1p(count) / 1.5)
        add(left, right, "exception_source", 0.72 + 0.20 * strength)
        add(right, left, "exception_to_caller", 0.30 + 0.15 * strength)

    for source, target in graph.edges.get("overrides", ()):
        if source >= method_count or target >= method_count:
            continue
        child = bundle.methods[source].file
        parent = bundle.methods[target].file
        add(child, parent, "overrides", 0.72)
        add(parent, child, "overridden_by", 0.48)

    for source, target in graph.edges.get("inherits", ()):
        if source in class_files and target in class_files:
            child, parent = class_files[source], class_files[target]
            add(child, parent, "inherits", 0.66)
            add(parent, child, "inherited_by", 0.34)

    readers: dict[int, set[str]] = defaultdict(set)
    writers: dict[int, set[str]] = defaultdict(set)
    for source, target in graph.edges.get("reads_field", ()):
        if source < method_count:
            readers[target].add(bundle.methods[source].file)
    for source, target in graph.edges.get("writes_field", ()):
        if source < method_count:
            writers[target].add(bundle.methods[source].file)
    for field_node in set(readers) | set(writers):
        for writer in writers[field_node]:
            for reader in readers[field_node]:
                add(reader, writer, "data_producer", 0.86)
                add(writer, reader, "data_consumer", 0.68)

    return {
        source: [
            (target, relation, weight)
            for (target, relation), weight in sorted(
                targets.items(),
                key=lambda item: (-item[1], item[0][0], item[0][1]),
            )
        ]
        for source, targets in adjacency.items()
    }


def explicit_issue_fragments(problem: str) -> dict[str, str]:
    """Return normalized implementation-like literals from an Issue."""
    fragments = set(re.findall(
        r"--[A-Za-z0-9][A-Za-z0-9_-]*",
        problem,
    ))
    fragments.update(re.findall(
        r"\b[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+\b",
        problem,
    ))
    fragments.update(re.findall(r"`([^`\r\n]{3,100})`", problem))
    return {
        re.sub(r"[^a-z0-9]", "", fragment.lower()): fragment
        for fragment in fragments
        if len(re.sub(r"[^a-z0-9]", "", fragment.lower())) >= 5
        and not re.search(r"\s", fragment)
    }


def repository_implementation_scores(
    bundle: GraphBundle,
    problem: str,
    repository: Path | None,
    commit: str | None,
) -> tuple[dict[str, float], dict[str, list[str]]]:
    """Find explicit Issue symbols in the exact repository revision.

    Method graphs omit module-level assignments, so a local ``git grep`` is
    used as a cheap, deterministic source index. Definitions are stronger
    than references; no project code is executed.
    """
    files = set(method_files(bundle))
    raw = {file_name: 0.0 for file_name in files}
    evidence: dict[str, list[str]] = defaultdict(list)
    fragments = explicit_issue_fragments(problem)
    if not repository or not commit or not repository.exists() or not fragments:
        return raw, evidence

    command = [
        "git",
        "-c",
        f"safe.directory={repository.as_posix()}",
        "-C",
        str(repository),
        "grep",
        "-n",
        "-I",
        "-F",
    ]
    for fragment in sorted(set(fragments.values())):
        command.extend(("-e", fragment))
    command.extend((commit, "--", "*.py"))
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return raw, evidence

    prefix = f"{commit}:"
    for output_line in completed.stdout.splitlines():
        if not output_line.startswith(prefix):
            continue
        remainder = output_line[len(prefix):]
        parts = remainder.split(":", 2)
        if len(parts) != 3:
            continue
        file_name, line_number, source = parts
        file_name = file_name.replace("\\", "/")
        if file_name not in files:
            continue
        matched = [
            original
            for original in fragments.values()
            if original.lower() in source.lower()
        ]
        if not matched:
            continue
        definition = any(
            re.match(
                rf"^{re.escape(original)}\s*(?::[^=]+)?=",
                source,
                re.IGNORECASE,
            )
            for original in matched
        )
        assignment = any(
            re.match(
                rf"^\s*{re.escape(original)}\s*(?::[^=]+)?=",
                source,
                re.IGNORECASE,
            )
            for original in matched
        )
        strength = 1.0 if definition else (0.78 if assignment else 0.45)
        raw[file_name] = max(raw[file_name], strength)
        label = "definition" if definition else ("assignment" if assignment else "reference")
        evidence[file_name].append(
            f"{label}:{line_number}:{' '.join(source.split())[:170]}"
        )

    for file_name, lines in evidence.items():
        evidence[file_name] = list(dict.fromkeys(lines))[:3]
    return raw, evidence


def lower_level_backfill(
    bundle: GraphBundle,
    statement: StatementFeatures,
    problem: str,
    method_limit: int = 120,
) -> tuple[dict[str, float], dict[str, list[str]]]:
    """Promote parent files of globally strong method and statement evidence."""
    method_scores: list[float] = []
    for index in range(len(bundle.methods)):
        method_scores.append(
            0.24 * statement.direct[index]
            + 0.24 * statement.slice_score[index]
            + 0.16 * statement.path_density[index]
            + 0.12 * statement.graph_path_score[index]
            + 0.10 * statement.call_score[index]
            + 0.08 * statement.identity_score[index]
            + 0.06 * statement.disambiguation[index]
        )
    ranked = sorted(
        range(len(bundle.methods)),
        key=lambda index: (
            -method_scores[index],
            bundle.methods[index].file,
            bundle.methods[index].start,
        ),
    )

    # Explicit implementation identifiers are sparse but high-value evidence.
    # Reserve their containing methods even when a repository-wide score cutoff
    # would otherwise hide them from the file-level model.
    normalized_fragments = explicit_issue_fragments(problem)
    explicit_matches: dict[int, list[str]] = defaultdict(list)
    for graph in bundle.local_graphs:
        text = " ".join(graph.statement_text.values()).lower()
        normalized_text = re.sub(r"[^a-z0-9]", "", text)
        for normalized, original in normalized_fragments.items():
            if normalized in normalized_text:
                explicit_matches[graph.method_index].append(original)

    order = ranked[:method_limit]
    selected = set(order)
    for index in sorted(
        explicit_matches,
        key=lambda candidate: (-method_scores[candidate], candidate),
    ):
        if index not in selected:
            order.append(index)
            selected.add(index)

    file_values: dict[str, list[tuple[bool, float, int, int, str]]] = defaultdict(list)
    global_rank = {index: rank for rank, index in enumerate(ranked, start=1)}
    for rank, index in enumerate(order, start=1):
        method = bundle.methods[index]
        actual_rank = global_rank[index]
        is_explicit = index in explicit_matches
        value = method_scores[index] + 0.10 / math.sqrt(actual_rank)
        if is_explicit:
            value += 0.10
        file_values[method.file].append(
            (is_explicit, value, actual_rank, index, method.label)
        )

    raw = {file_name: 0.0 for file_name in method_files(bundle)}
    children: dict[str, list[str]] = {}
    for file_name, values in file_values.items():
        score_top = sorted(values, key=lambda item: (-item[1], item[2]))[:3]
        raw[file_name] = (
            score_top[0][1]
            + 0.18 * sum(value for _, value, _, _, _ in score_top[1:])
        )
        values.sort(key=lambda item: (-item[0], -item[1], item[2]))
        top = values[:3]
        children[file_name] = [
            (
                f"rank{rank}:{label}|statement="
                f"{' '.join(statement.best_statement[index].split())[:160]}"
                + (
                    f"|explicit={','.join(sorted(set(explicit_matches[index])))}"
                    if is_explicit else ""
                )
            )
            for is_explicit, _, rank, index, label in top
        ]
    return _scaled(raw), children


def fuse_static_channels(
    channels: dict[str, dict[str, float]],
) -> dict[str, float]:
    """Fuse independent evidence while keeping symptom anchors conservative."""
    names = list(next(iter(channels.values()), {}))
    weights = {
        "identity": 0.00,
        "implementation": 0.12,
        "statement": 0.38,
        "relation": 0.34,
        "error": 0.28,
    }
    raw = {
        name: max(
            sum(
                weights[channel] * channels[channel].get(name, 0.0)
                for channel in CHANNEL_NAMES
            ),
            0.50 * channels["implementation"].get(name, 0.0),
        )
        for name in names
    }
    return _scaled(raw)


def _round_robin_pool(
    channels: dict[str, dict[str, float]],
    static_scores: dict[str, float],
    size: int,
) -> list[str]:
    selected: list[str] = []
    seen: set[str] = set()
    orders = {
        channel: sorted(values, key=lambda name: (-values[name], name))
        for channel, values in channels.items()
        if channel in POOL_CHANNEL_NAMES
    }
    quota = max(4, math.ceil(size / (len(POOL_CHANNEL_NAMES) * 2)))
    for position in range(quota):
        for channel in POOL_CHANNEL_NAMES:
            order = orders[channel]
            if position >= len(order):
                continue
            file_name = order[position]
            if file_name not in seen:
                selected.append(file_name)
                seen.add(file_name)
    for file_name in sorted(
        static_scores, key=lambda name: (-static_scores[name], name)
    ):
        if len(selected) >= size:
            break
        if file_name not in seen:
            selected.append(file_name)
            seen.add(file_name)
    return selected[:size]


def build_multisource_file_retrieval(
    bundle: GraphBundle,
    problem: str,
    statement: StatementFeatures,
    pool_size: int = 20,
    repository: Path | None = None,
    commit: str | None = None,
) -> MultiSourceFileResult:
    anchors, anchor_reasons = resolve_explicit_anchors(bundle, problem)
    anchor_implementation = implementation_anchor_scores(
        sorted(anchors), anchor_reasons
    )
    source_implementation, implementation_lines = (
        repository_implementation_scores(
            bundle, problem, repository, commit
        )
    )
    implementation = {
        file_name: max(
            anchor_implementation.get(file_name, 0.0),
            source_implementation.get(file_name, 0.0),
        )
        for file_name in method_files(bundle)
    }
    behavior, behavior_terms, query = global_behavior_scores(bundle, problem)
    structure, structural_paths = anchor_conditioned_trace(bundle, anchors)
    backfill, child_methods = lower_level_backfill(bundle, statement, problem)
    channels = {
        "identity": anchors,
        "implementation": implementation,
        "statement": behavior,
        "relation": structure,
        "error": backfill,
    }
    static_scores = fuse_static_channels(channels)
    pool = _round_robin_pool(channels, static_scores, pool_size)
    evidence = {
        file_name: FileEvidence(
            anchor_reasons=anchor_reasons.get(file_name, []),
            behavior_terms=behavior_terms.get(file_name, []),
            structural_paths=structural_paths.get(file_name, []),
            implementation_lines=implementation_lines.get(file_name, []),
            child_methods=child_methods.get(file_name, []),
        )
        for file_name in static_scores
    }
    return MultiSourceFileResult(
        channels=channels,
        pool=pool,
        static_scores=static_scores,
        evidence=evidence,
        masked_behavior_tokens=query,
    )
