"""Function-level responsibility discovery inside V4's top-ranked files.

This module deliberately separates *candidate discovery* from later LLM
ranking.  It never emits source statements.  AST and graph information is
reduced to function-level facts: declarations, control roles, exceptions,
state access, and directed interprocedural relations.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field

from swebench_multilevel_retrieval_v25 import MethodEvidence, MethodRetrievalResult, _bm25
from swebench_stage1_graph_router_v22 import build_method_adjacency
from swebench_static_stage1 import extract_issue_signals, split_identifier


NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# Python tracebacks use ``File \"...\", line N``.  The generic path pattern
# below is intentionally kept for prose such as ``pkg/file.py:42``.
PY_TRACE_RE = re.compile(r"\bFile\s+[\"'](?P<path>[^\"']+?\.py)[\"']\s*,\s*line\s+(?P<line>\d+)", re.I)
TRACE_RE = re.compile(r"(?P<path>[A-Za-z0-9_./\\-]+\.py)\s*(?::|,)\s*(?:line\s+)?(?P<line>\d+)", re.I)
EXCEPTION_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*(?:Error|Exception|Warning))\b")
CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
GENERIC = {
    "get", "set", "read", "write", "load", "save", "create", "update",
    "delete", "init", "call", "str", "repr", "self", "cls", "args",
    "kwargs", "true", "false", "none", "error", "exception", "result",
}


@dataclass
class FunctionProfile:
    declarations: set[str] = field(default_factory=set)
    calls: set[str] = field(default_factory=set)
    call_context: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    exceptions: set[str] = field(default_factory=set)
    state_names: set[str] = field(default_factory=set)
    roles: set[str] = field(default_factory=set)


def _normalized_tokens(value: str) -> set[str]:
    return {token for token in split_identifier(value) if token not in GENERIC}


def _issue_entities(problem: str) -> tuple[set[str], set[str], set[str], list[tuple[str, int]]]:
    """Return named APIs, exception names, state-like names, and trace lines."""
    signals = extract_issue_signals(problem)
    # A direct function anchor must come from code-shaped syntax.  In
    # particular, do not treat ordinary capitalized prose in an Issue title as
    # an API declaration: that created a very noisy "direct" tier in V4-A.
    symbols = {
        token.lower() for token in signals.method_symbols
        if token.lower() not in GENERIC and len(token) > 2
    }
    for fragment in re.findall(r"`([^`\r\n]+)`", problem):
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", fragment.strip().removesuffix("()")):
            symbols.add(fragment.strip().removesuffix("()").lower())
    exceptions = {match.lower() for match in EXCEPTION_RE.findall(problem)}
    # Uppercase/config/code-shaped identifiers often name the state or option
    # whose producer/consumer is relevant to the patch.
    state = {
        token.lower()
        for token in NAME_RE.findall(problem)
        if ("_" in token or token.isupper() or any(char.isupper() for char in token[1:]))
        and len(token) > 2
    }
    trace_lines: list[tuple[str, int]] = []
    for match in (*PY_TRACE_RE.finditer(problem), *TRACE_RE.finditer(problem)):
        path = match.group("path").replace("\\", "/").lstrip("./").lower()
        trace_lines.append((path, int(match.group("line"))))
    return symbols, exceptions, state, trace_lines


def _profiles(bundle) -> list[FunctionProfile]:
    """Build aggregate facts from cached local AST/PDG data; no code is retained."""
    profiles: list[FunctionProfile] = []
    for index, method in enumerate(bundle.methods):
        local = bundle.local_graphs[index]
        kinds = {str(node[0]).lower() for node in local.nodes}
        profile = FunctionProfile(
            declarations=_normalized_tokens(method.qualname) | _normalized_tokens(method.signature),
            roles={
                role for role, present in {
                    "raises": "raise" in kinds,
                    "handles": "try" in kinds,
                    "validates": bool({"if", "assert"} & kinds),
                    "returns": "return" in kinds,
                    "mutates": bool({"assign", "augassign", "annassign"} & kinds),
                    "dispatches": bool({"match", "with", "lambda"} & kinds),
                }.items() if present
            },
        )
        # These strings are consumed only to extract named AST-level facts.
        # They are never ranked as raw source and never returned to the model.
        for text in local.statement_text.values():
            profile.exceptions.update(value.lower() for value in EXCEPTION_RE.findall(text))
            context = _normalized_tokens(text)
            for value in CALL_RE.findall(text):
                value = value.lower()
                if value not in GENERIC:
                    profile.calls.add(value)
                    profile.call_context[value].update(context)
        profiles.append(profile)
    # State anchors are only class-field/config accesses from the repository
    # graph.  Local variables are intentionally excluded: they are statement
    # details and produced too many accidental matches.
    method_count = len(bundle.methods)
    for relation in ("reads_field", "writes_field"):
        for source, target in bundle.repository_graph.edges.get(relation, ()):
            if source < method_count and target < len(bundle.repository_graph.node_labels):
                profiles[source].state_names.update(
                    _normalized_tokens(bundle.repository_graph.node_labels[target])
                )
    return profiles


def _file_top_indices(bundle, file_probabilities: dict[str, float], file_topk: int) -> set[int]:
    files = [
        name for name, _ in sorted(file_probabilities.items(), key=lambda item: (-item[1], item[0]))[:file_topk]
    ]
    selected = set(files)
    return {index for index, method in enumerate(bundle.methods) if method.file in selected}


def _trace_anchor(method, trace_lines: list[tuple[str, int]]) -> bool:
    file_name = method.file.lower()
    for path, line in trace_lines:
        if (file_name.endswith(path) or path.endswith(file_name)) and method.start <= line <= method.end:
            return True
    return False


def _exact_anchor(method, profile: FunctionProfile, symbols: set[str]) -> bool:
    leaf = method.qualname.rsplit(".", 1)[-1].lower()
    return leaf in symbols


def _direct_evidence(bundle, profiles, problem: str, allowed: set[int]):
    symbols, exceptions, state, trace_lines = _issue_entities(problem)
    evidence: dict[int, set[str]] = defaultdict(set)
    exception_frequency = Counter(
        exception for index in allowed for exception in profiles[index].exceptions
    )
    for index in allowed:
        method, profile = bundle.methods[index], profiles[index]
        if _trace_anchor(method, trace_lines):
            evidence[index].add("trace location")
        if _exact_anchor(method, profile, symbols):
            evidence[index].add("named API declaration")
        # A ubiquitous ValueError/TypeError identifies a broad failure mode,
        # not a responsible function.  Rare, explicitly named exception types
        # retain direct-anchor status.
        if any(exception_frequency[value] <= 8 for value in exceptions & profile.exceptions):
            evidence[index].add("matching exception")
        if state & profile.state_names:
            evidence[index].add("named state access")
        # A bare call such as ``render()`` is not a responsibility fact: it
        # usually identifies a forwarding helper.  Retain call evidence only
        # when the same statement also carries a second Issue identifier,
        # e.g. ``feed.add_item(..., comments=item_comments)``.
    return evidence, symbols, exceptions, state


def _directed_paths(bundle, seeds: dict[int, set[str]], allowed: set[int], max_depth: int = 2, extra_callees=None):
    """Expand only from direct facts, preserving causal relation direction."""
    adjacency = build_method_adjacency(bundle)
    if extra_callees:
        # The base cache contains name-resolved calls.  An optional caller
        # supplies additional high-confidence receiver-type call edges.
        for source, targets in extra_callees.items():
            for target in targets:
                adjacency["callees"][source].add(target)
                adjacency["callers"][target].add(source)
    paths: dict[int, list[str]] = defaultdict(list)
    distance: dict[int, int] = {}
    queue: deque[tuple[int, int, str]] = deque()
    for source in sorted(seeds):
        distance[source] = 0
        queue.append((source, 0, bundle.methods[source].label))
    relation_order = ("overrides", "callees", "data_producers", "data_consumers", "callers", "same_class")
    # Existing adjacency names retain the orientation used by the cache:
    # callers -> callee is an implementation step; reader -> writer finds a
    # state producer.  Same-class is restricted to one hop and only as a
    # contextual fallback.
    for_relation = {
        "overrides": "implementation override",
        "callees": "calls implementation",
        "data_producers": "reads state written by",
        "data_consumers": "writes state read by",
        "callers": "called from",
        "same_class": "same class context",
    }
    while queue:
        source, depth, rendered = queue.popleft()
        if depth >= max_depth:
            continue
        for relation in relation_order:
            if relation == "same_class" and depth:
                continue
            for target in sorted(adjacency[relation][source]):
                if target not in allowed or target == source:
                    continue
                next_depth = depth + 1
                if next_depth > distance.get(target, 99):
                    continue
                if next_depth < distance.get(target, 99):
                    distance[target] = next_depth
                    queue.append((target, next_depth, bundle.methods[target].label))
                if len(paths[target]) < 3:
                    paths[target].append(f"{rendered} -> {for_relation[relation]} -> {bundle.methods[target].label}")
    return distance, paths


def _signature_backfill(bundle, problem: str, allowed: set[int]) -> tuple[list[int], dict[int, list[str]]]:
    signals = extract_issue_signals(problem)
    docs = {
        index: Counter(
            split_identifier(bundle.methods[index].qualname)
            + split_identifier(bundle.methods[index].signature)
            + split_identifier(bundle.methods[index].file)
        )
        for index in allowed
    }
    scores, terms = _bm25(docs, [token for token in signals.query_tokens if token not in GENERIC])
    order = sorted(allowed, key=lambda index: (-scores.get(index, 0.0), bundle.methods[index].file, bundle.methods[index].start))
    return order, terms


def build_function_responsibility_v4(
    bundle,
    problem: str,
    _statement,
    file_probabilities: dict[str, float],
    pool_size: int = 60,
    file_topk: int = 10,
    extra_callees=None,
    extra_direct=None,
    semantic_seeds=None,
    include_signature_backfill: bool = True,
) -> MethodRetrievalResult:
    """Discover a function pool with a deterministic evidence-priority ladder.

    The returned ``static_scores`` encode the ladder order only; they are not
    a weighted fusion score.  A later function-level LLM is responsible for
    semantic ranking of this pool.
    """
    profiles = _profiles(bundle)
    allowed = _file_top_indices(bundle, file_probabilities, file_topk)
    direct, _symbols, _exceptions, _state = _direct_evidence(bundle, profiles, problem, allowed)
    for index, reasons in (extra_direct or {}).items():
        if index in allowed:
            direct[index].update(reasons)
    distances, graph_paths = _directed_paths(bundle, direct, allowed, extra_callees=extra_callees)
    # Semantic seeds are deliberately kept separate from ``direct``.  They are
    # source-validated LLM evidence, not hard facts such as a stack location
    # or an explicitly named API declaration.  They may traverse the same
    # program graph, but never receive the hard-direct priority tier.
    semantic_seeds = {
        index: set(reasons)
        for index, reasons in (semantic_seeds or {}).items()
        if index in allowed and index not in direct
    }
    semantic_distances, semantic_paths = _directed_paths(
        bundle, semantic_seeds, allowed, extra_callees=extra_callees
    )
    backfill, terms = _signature_backfill(bundle, problem, allowed)

    file_rank = {
        name: rank for rank, (name, _) in enumerate(
            sorted(file_probabilities.items(), key=lambda item: (-item[1], item[0]))
        )
    }
    direct_quality = {
        index: (
            int("trace location" in reasons),
            # ``Class.method()`` in the Issue names an interface precisely;
            # it is stronger than a leaf-name coincidence such as ``filter``.
            int("named interface call" in reasons),
            # Issue-conditioned AST anchors distinguish a function that
            # implements the reported behavior from a thin dispatch wrapper.
            int("behavior root responsibility" in reasons),
            int("behavior dispatch interface" in reasons),
            int("behavior wrapper" not in reasons),
            int("named API declaration" in reasons),
            int(any(reason.startswith("omits issue-related parameter:") for reason in reasons)),
            int("matching exception" in reasons),
            int("named state access" in reasons),
            int("calls API with issue context" in reasons),
        )
        for index, reasons in direct.items()
    }
    backfill_rank = {index: rank for rank, index in enumerate(backfill)}

    def priority(index: int):
        method = bundle.methods[index]
        if index in direct:
            tier = 0
            detail = tuple(-value for value in direct_quality[index])
        elif index in distances:
            tier = 1 if distances[index] == 1 else 2
            detail = (distances[index],)
        else:
            tier = 3
            detail = (backfill_rank[index],)
        return (tier, detail, file_rank.get(method.file, 10_000), method.file, method.start)

    responsibility_order = sorted(
        (index for index in allowed if index in direct or index in distances),
        key=priority,
    )
    semantic_order = sorted(
        (index for index in allowed if index in semantic_seeds or index in semantic_distances),
        key=lambda index: (
            0 if index in semantic_seeds else 1 if semantic_distances[index] == 1 else 2,
            semantic_distances.get(index, 0),
            file_rank.get(bundle.methods[index].file, 10_000),
            bundle.methods[index].file,
            bundle.methods[index].start,
        ),
    )
    signature_order = backfill if include_signature_backfill else []
    responsibility_rank = {index: rank for rank, index in enumerate(responsibility_order, start=1)}
    signature_rank = {index: rank for rank, index in enumerate(signature_order, start=1)}

    # Candidate discovery uses three evidence hypotheses without a tuned
    # numeric fusion weight: hard static responsibility, source-validated
    # semantic responsibility, and lexical signature backfill.  The semantic
    # lane is an additional recall path; hard static evidence remains first in
    # each round and semantic evidence is never promoted to the direct tier.
    pool = []
    seen = set()
    lanes = [responsibility_order]
    if semantic_seeds:
        lanes.append(semantic_order)
    if include_signature_backfill:
        lanes.append(signature_order)
    lanes = tuple(lane for lane in lanes if lane)
    for position in range(max(len(lane) for lane in lanes)):
        for lane in lanes:
            if position >= len(lane):
                continue
            index = lane[position]
            if index not in seen:
                pool.append(index)
                seen.add(index)
            if len(pool) >= pool_size:
                break
        if len(pool) >= pool_size:
            break
    # Retain the lane-specific priority for reporting/evaluation.  It is not
    # used as a feature-weighted final score.
    order = pool + [index for index in sorted(allowed, key=priority) if index not in seen]
    static_scores = [0.0] * len(bundle.methods)
    for rank, index in enumerate(order):
        static_scores[index] = (len(order) - rank) / max(1, len(order))
    channels = {
        "direct_responsibility": [float(index in direct) for index in range(len(bundle.methods))],
        "directed_graph": [float(index in distances) for index in range(len(bundle.methods))],
        "semantic_anchor": [float(index in semantic_seeds) for index in range(len(bundle.methods))],
        "semantic_graph": [float(index in semantic_distances) for index in range(len(bundle.methods))],
        # These ranks retain the evidence order before round-robin sampling.
        # The pool order above is a recall policy, not a relevance judgment.
        "responsibility_rank": [float(responsibility_rank.get(index, 0)) for index in range(len(bundle.methods))],
        "signature_rank": [float(signature_rank.get(index, 0)) for index in range(len(bundle.methods))],
        "signature_backfill": [float(index in backfill_rank) for index in range(len(bundle.methods))],
    }
    evidence = {}
    for index in pool:
        relation_names = []
        if index in distances:
            relation_names.append(f"directed distance:{distances[index]}")
        if index in semantic_distances:
            relation_names.append(f"semantic distance:{semantic_distances[index]}")
        evidence[index] = MethodEvidence(
            origins=(
                sorted(direct.get(index, ()))
                or sorted(semantic_seeds.get(index, ()))
                or (["directed relation"] if index in distances else (["semantic relation"] if index in semantic_distances else ["signature backfill"]))
            ),
            behavior_terms=terms.get(index, [])[:5],
            graph_paths=(graph_paths.get(index, []) + semantic_paths.get(index, []))[:3],
            statements=[],
            relations=relation_names,
            file_probability=file_probabilities.get(bundle.methods[index].file, 0.0),
        )
    return MethodRetrievalResult(pool=pool, channels=channels, static_scores=static_scores, evidence=evidence)
