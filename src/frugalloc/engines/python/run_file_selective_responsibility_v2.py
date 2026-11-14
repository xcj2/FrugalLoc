#!/usr/bin/env python3
"""One-call V4 file reranking with precise, target-linked static facts.

V2 deliberately keeps the published V4 prompt and cards as its foundation.
It adds a fact only when an identifier explicitly present in the Issue is
connected to a concrete AST operation.  Cross-file relations must name the
Issue identifier that makes the relation relevant; generic graph proximity
and generic exception edges are not shown to the model.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from dataclasses import dataclass
import gc
import json
import math
import os
import random
import re
from pathlib import Path

import httpx
from openai import OpenAI

from swebench_fileonly_llm_rerank_v1 import (
    call_model,
    card as v1_card,
    hit,
    load_candidates,
    load_dataset,
    opaque_file_ids,
)
from swebench_fileonly_ownership_v4 import (
    build_prompt as v4_build_prompt,
    ownership_facts,
    ownership_symbols,
    source_at_revision,
    structure_compress_issue,
)
from swebench_program_graph_v11 import GraphBundle, load_bundle
from swebench_stage1_multilevel_v25 import MODEL
from swebench_static_stage1 import split_identifier


VERSION = "file-v4-precise-target-facts-v2"
VERSION_FUNCTION_CONSENSUS = "file-v4-precise-target-facts-function-consensus-v3"
VERSION_FUNCTION_DUAL = "file-v4-precise-target-facts-dual-function-v4"
MAX_ENHANCED_FILES = 8
MAX_DIRECTED_RELATIONS = 6
MAX_FUNCTION_SUMMARIES = 10
NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.IGNORECASE | re.DOTALL)
INLINE_RE = re.compile(r"`([^`\n]+)`")
EXCEPTION_RE = re.compile(r"\b[A-Z][A-Za-z0-9_]*(?:Error|Exception)\b")
PROSE_CALL_RE = re.compile(
    r"(?<![A-Za-z0-9_])((?:[A-Za-z_][A-Za-z0-9_]*\.)+[A-Za-z_][A-Za-z0-9_]*|\.[A-Za-z_][A-Za-z0-9_]*)\s*\("
)

TARGET_STOPWORDS = {
    "and", "assert", "class", "data", "else", "error", "exception",
    "false", "file", "for", "from", "function", "if", "import",
    "instance", "method", "model", "none", "object", "output", "pass",
    "python", "raise", "result", "return", "self", "should", "state",
    "true", "type", "value", "values", "while", "with", "yield",
    # Language/runtime helpers are common in reproduction snippets but do
    # not identify repository behavior.
    "getattr", "hasattr", "isinstance", "issubclass", "len", "list",
    "open", "print", "range", "repr", "setattr", "str", "super",
}


@dataclass(frozen=True)
class PreciseFact:
    tier: int
    line: int
    text: str
    symbols: frozenset[str]
    method: str = ""
    raised: frozenset[str] = frozenset()


def node_name(node: ast.AST | None) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = node_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    if isinstance(node, ast.Call):
        return node_name(node.func)
    if isinstance(node, ast.Subscript):
        return node_name(node.value)
    return ""


def name_forms(value: str) -> set[str]:
    """Return an exact dotted name and its leaf, never receiver variables."""
    lowered = value.strip().lower()
    if not lowered:
        return set()
    parts = [part.lower() for part in NAME_RE.findall(value)]
    result = {lowered}
    if parts:
        result.add(parts[-1])
    return {item for item in result if item and item not in TARGET_STOPWORDS}


def _parse_fragment(fragment: str) -> ast.AST | None:
    cleaned = "\n".join(
        line.removeprefix(">>> ").removeprefix("... ")
        for line in fragment.strip().splitlines()
    )
    if not cleaned:
        return None
    for candidate in (cleaned, f"_value = {cleaned}"):
        try:
            return ast.parse(candidate)
        except (SyntaxError, ValueError):
            continue
    return None


def explicit_issue_targets(problem: str) -> set[str]:
    """Extract only identifiers explicitly written by the Issue author.

    There is intentionally no synonym/bridge expansion.  Function calls,
    dotted API names, keyword arguments, traceback function names, explicit
    exceptions, and code-shaped quoted anchors are retained.
    """
    targets: set[str] = {value.lower() for value in EXCEPTION_RE.findall(problem)}
    # API calls are also frequently written in prose headings rather than in
    # Markdown code spans, e.g. ``QuerySet.defer()`` or ``.only()``.  Retain
    # only call-shaped names; harvesting arbitrary prose identifiers would
    # reintroduce the noisy keyword expansion this extractor intentionally
    # avoids.
    for value in PROSE_CALL_RE.findall(problem):
        targets.update(name_forms(value.lstrip(".")))
    fragments = [*INLINE_RE.findall(problem), *FENCE_RE.findall(problem)]
    for fragment in fragments:
        tree = _parse_fragment(fragment)
        if tree is not None:
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    targets.update(name_forms(node_name(node.func)))
                    targets.update(
                        keyword.arg.lower()
                        for keyword in node.keywords
                        if keyword.arg and keyword.arg.lower() not in TARGET_STOPWORDS
                    )
                # Do not retain every attribute or local variable from a
                # reproduction program.  Only invoked APIs and their keyword
                # arguments describe an observable operation.
        stripped = fragment.strip()
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", stripped):
            targets.update(name_forms(stripped))

    # Tracebacks often name the repository function without putting it in a
    # code span.  This pattern is narrower than harvesting every identifier.
    for value in re.findall(r"\bin\s+([A-Za-z_][A-Za-z0-9_]*)\s*$", problem, re.MULTILINE):
        if value.lower() not in TARGET_STOPWORDS:
            targets.add(value.lower())
    return {target for target in targets if len(target) >= 3 and target not in TARGET_STOPWORDS}


def source_operation_symbols(source: str) -> set[str]:
    """Collect symbols used as concrete operations in one candidate file."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return set()
    symbols: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            symbols.update(name_forms(node.name))
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            for assigned in assignment_names(node):
                symbols.update(name_forms(assigned))
    for function in ast.walk(tree):
        if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for node in scoped_nodes(function):
            if isinstance(node, ast.Call):
                symbols.update(name_forms(node_name(node.func)))
            elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                for assigned in assignment_names(node):
                    symbols.update(name_forms(assigned))
            elif isinstance(node, ast.Raise):
                symbols.update(name_forms(node_name(node.exc)))
            elif isinstance(node, (ast.If, ast.Assert, ast.Match)):
                test = getattr(node, "test", None)
                if test is not None:
                    for used in ast.walk(test):
                        if isinstance(used, (ast.Name, ast.Attribute)):
                            symbols.update(name_forms(node_name(used)))
    return symbols


def discriminative_targets(raw_targets: set[str], sources: dict[str, str]) -> set[str]:
    """Keep explicit targets that denote a selective candidate operation.

    This is an unsupervised document-frequency gate: a term must occur as a
    concrete operation in at least one candidate file and in no more than 20%
    of the fixed Top50.  A ubiquitous operation cannot distinguish files and
    remains available only through the original V4 evidence.
    """
    if not raw_targets or not sources:
        return set()
    frequency: Counter[str] = Counter()
    for source in sources.values():
        frequency.update(source_operation_symbols(source) & raw_targets)
    maximum = max(3, math.ceil(0.20 * len(sources)))
    return {
        target for target in raw_targets
        if 1 <= frequency[target] <= maximum
    }


def scoped_nodes(root: ast.AST):
    """Walk one function scope without attributing nested scopes to it."""
    stack = list(reversed(list(ast.iter_child_nodes(root))))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        yield node
        stack.extend(reversed(list(ast.iter_child_nodes(node))))


def target_hits(value: str, targets: set[str]) -> set[str]:
    return name_forms(value) & targets


def assignment_names(node: ast.AST) -> list[str]:
    if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        return [node_name(target) for target in targets]
    return []


def precise_source_fact(source: str, targets: set[str]) -> PreciseFact | None:
    """Return the strongest concrete operation tied to an explicit target."""
    if not source or not targets:
        return None
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return None

    candidates: list[PreciseFact] = []
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            hits = set().union(*(target_hits(name, targets) for name in assignment_names(node)))
            if hits:
                candidates.append(PreciseFact(
                    14, node.lineno, "defines module value " + ",".join(sorted(hits)[:3]),
                    frozenset(hits),
                ))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            hits = target_hits(node.name, targets)
            if hits:
                kind = "function" if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) else "class"
                candidates.append(PreciseFact(
                    13, node.lineno, f"defines {kind} {node.name}", frozenset(hits), node.name,
                ))

    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        calls: set[str] = set()
        writes: set[str] = set()
        raises: set[str] = set()
        guards: set[str] = set()
        for child in scoped_nodes(node):
            if isinstance(child, ast.Call):
                calls.update(target_hits(node_name(child.func), targets))
            if isinstance(child, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                for assigned in assignment_names(child):
                    writes.update(target_hits(assigned, targets))
            elif isinstance(child, ast.Raise):
                raises.update(target_hits(node_name(child.exc), targets))
            elif isinstance(child, (ast.If, ast.Assert, ast.Match)):
                test = getattr(child, "test", None)
                if test is not None:
                    for used in ast.walk(test):
                        if isinstance(used, (ast.Name, ast.Attribute)):
                            guards.update(target_hits(node_name(used), targets))

        name_match = target_hits(node.name, targets)
        operations = writes | raises | guards | calls
        if not operations:
            continue
        details = [f"method={node.name}"]
        if writes:
            details.append("writes=" + ",".join(sorted(writes)[:3]))
        if raises:
            details.append("raises=" + ",".join(sorted(raises)[:2]))
        if guards:
            details.append("tests=" + ",".join(sorted(guards)[:3]))
        if calls:
            details.append("calls=" + ",".join(sorted(calls)[:3]))
        tier = 12 if writes or raises else 11 if guards else 10
        candidates.append(PreciseFact(
            tier + int(bool(name_match)), node.lineno, "; ".join(details),
            frozenset(operations | name_match), node.name, frozenset(raises),
        ))

    if not candidates:
        return None
    return sorted(candidates, key=lambda fact: (-fact.tier, fact.line, fact.text))[0]


def choose_facts(facts: dict[str, PreciseFact]) -> dict[str, PreciseFact]:
    """Cap duplicate evidence while preserving the strongest exact matches."""
    chosen: dict[str, PreciseFact] = {}
    symbol_counts: Counter[str] = Counter()
    for file_name, fact in sorted(facts.items(), key=lambda item: (-item[1].tier, item[1].line, item[0])):
        if fact.symbols and all(symbol_counts[symbol] >= 3 for symbol in fact.symbols):
            continue
        chosen[file_name] = fact
        symbol_counts.update(fact.symbols)
        if len(chosen) >= MAX_ENHANCED_FILES:
            break
    return chosen


def method_leaf(qualname: str) -> str:
    return qualname.rsplit(".", 1)[-1].lower()


def specific_directed_relations(
    bundle: GraphBundle,
    selected: set[str],
    facts: dict[str, PreciseFact],
    reverse_ids: dict[str, str],
    targets: set[str],
) -> list[str]:
    """Render only call/override edges tied to a named Issue entity."""
    graph = bundle.repository_graph
    method_count = len(bundle.methods)
    candidates: list[tuple[int, str, str, str]] = []

    for source, target in graph.edges.get("calls", ()):
        if source >= method_count or target >= method_count:
            continue
        caller, callee = bundle.methods[source], bundle.methods[target]
        if caller.file == callee.file or caller.file not in selected or callee.file not in selected:
            continue
        callee_name = method_leaf(callee.qualname)
        callee_fact = facts.get(callee.file)
        exact_raises = (
            set(callee_fact.raised) & targets
            if callee_fact and method_leaf(callee_fact.method) == callee_name
            else set()
        )
        if exact_raises:
            symbol = sorted(exact_raises)[0]
            text = (
                f"{reverse_ids[caller.file]} --calls {callee.qualname}, which raises {symbol}--> "
                f"{reverse_ids[callee.file]}"
            )
            candidates.append((10, caller.file, callee.file, text))
        elif callee_name in targets:
            text = f"{reverse_ids[caller.file]} --calls {callee.qualname}--> {reverse_ids[callee.file]}"
            candidates.append((8, caller.file, callee.file, text))

    for child, parent in graph.edges.get("overrides", ()):
        if child >= method_count or parent >= method_count:
            continue
        left, right = bundle.methods[child], bundle.methods[parent]
        if left.file == right.file or left.file not in selected or right.file not in selected:
            continue
        symbol = method_leaf(left.qualname)
        if symbol in targets or method_leaf(right.qualname) in targets:
            text = f"{reverse_ids[left.file]} --overrides {left.qualname}--> {reverse_ids[right.file]}"
            candidates.append((9, left.file, right.file, text))

    result: list[str] = []
    for _, _, _, text in sorted(candidates, key=lambda item: (-item[0], item[1], item[2], item[3])):
        if text not in result:
            result.append(text)
        if len(result) >= MAX_DIRECTED_RELATIONS:
            break
    return result


def _positive_percentiles(values: list[float]) -> list[float]:
    """Rank non-zero scores without comparing incompatible score scales."""
    positive = sorted((value, index) for index, value in enumerate(values) if value > 0)
    result = [0.0] * len(values)
    if not positive:
        return result
    # Equal values receive the same conservative (lowest) percentile.
    first_position: dict[float, int] = {}
    for position, (value, _) in enumerate(positive, 1):
        first_position.setdefault(value, position)
    denominator = max(1, len(positive))
    for value, index in positive:
        result[index] = first_position[value] / denominator
    return result


def _method_static_operations(bundle: GraphBundle, index: int) -> list[str]:
    """Compress named repository relations and local control operations."""
    graph = bundle.repository_graph
    method_count = len(bundle.methods)
    fields_read: list[str] = []
    fields_written: list[str] = []
    callees: list[str] = []
    for source, target in graph.edges.get("reads_field", ()):
        if source == index:
            fields_read.append(graph.node_labels[target].rsplit(".", 1)[-1])
    for source, target in graph.edges.get("writes_field", ()):
        if source == index:
            fields_written.append(graph.node_labels[target].rsplit(".", 1)[-1])
    for source, target in graph.edges.get("calls", ()):
        if source == index and target < method_count:
            callees.append(bundle.methods[target].qualname)

    local = bundle.local_graphs[index]
    raises: list[str] = []
    branch_terms: Counter[str] = Counter()
    return_count = 0
    for node_id, text in local.statement_text.items():
        kind = local.nodes[node_id][0] if node_id < len(local.nodes) else ""
        one_line = " ".join(text.split())
        if kind == "Raise" or one_line.startswith("raise "):
            match = re.search(r"\braise\s+([A-Za-z_][A-Za-z0-9_.]*)", one_line)
            if match:
                raises.append(match.group(1))
        elif kind in {"If", "Assert", "Match"} or one_line.startswith(("if ", "assert ")):
            condition = one_line.split(":", 1)[0]
            for token in NAME_RE.findall(condition):
                lowered = token.lower()
                if lowered not in TARGET_STOPWORDS and len(lowered) >= 3:
                    branch_terms[lowered] += 1
        elif kind == "Return" or one_line.startswith("return"):
            return_count += 1

    parts: list[str] = []
    if fields_written:
        parts.append("writes=" + ",".join(sorted(set(fields_written))[:3]))
    if raises:
        parts.append("raises=" + ",".join(sorted(set(raises))[:2]))
    if branch_terms:
        parts.append("tests=" + ",".join(term for term, _ in branch_terms.most_common(3)))
    if fields_read and not fields_written:
        parts.append("reads=" + ",".join(sorted(set(fields_read))[:3]))
    if callees:
        parts.append("calls=" + ",".join(sorted(set(callees))[:3]))
    if return_count:
        parts.append(f"returns={return_count}")
    return parts[:4]


def consensus_function_summaries(
    bundle: GraphBundle,
    candidate_files: set[str],
    targets: set[str],
    limit: int = MAX_FUNCTION_SUMMARIES,
    functions_per_file: int = 2,
) -> tuple[dict[str, str], dict[str, dict]]:
    """Select functions supported by multiple independent static channels.

    The selection uses ranks, not learned or hand-tuned score weights.  A
    function must be in the top 5% of at least two of BM25, lexical, entity,
    Issue-line, and PDG channels.  File selection remains the original
    consensus rule.  Inside each selected file, an exact Issue-symbol lane
    and a consensus lane select complementary representative functions.
    """
    channels = tuple(
        name for name in ("bm25", "lexical", "entity", "line", "pdg")
        if name in bundle.channels
    )
    candidate_indices = [
        index for index, method in enumerate(bundle.methods)
        if method.file in candidate_files
    ]
    # Restrict rank consensus to the already fixed File Top50 boundary.  This
    # avoids materializing several repository-sized arrays for very large
    # graphs and also matches the actual file-reranking decision space.
    candidate_percentiles = {
        name: _positive_percentiles([
            bundle.channels[name][index] for index in candidate_indices
        ])
        for name in channels
    }
    percentiles = {
        name: {
            method_index: candidate_percentiles[name][local_index]
            for local_index, method_index in enumerate(candidate_indices)
        }
        for name in channels
    }
    best_by_file: dict[str, tuple[tuple, int]] = {}
    for index in candidate_indices:
        method = bundle.methods[index]
        values = [percentiles[name][index] for name in channels]
        support = sum(value >= 0.95 for value in values)
        if support < 2:
            continue
        very_strong = sum(value >= 0.99 for value in values)
        strongest = sorted(values, reverse=True)[:3]
        consensus = sum(strongest) / max(1, len(strongest))
        # Operation extraction scans relation indexes and local statements.
        # Delay it until after the small final set is selected; doing it here
        # once per repository method makes large graphs needlessly quadratic.
        key = (support, very_strong, consensus, -method.lines)
        previous = best_by_file.get(method.file)
        if previous is None or key > previous[0]:
            best_by_file[method.file] = (key, index)

    ranked = sorted(
        (
            (*key, file_name, index)
            for file_name, (key, index) in best_by_file.items()
        ),
        key=lambda item: (-item[0], -item[1], -item[2], -item[3], item[4]),
    )[:limit]
    summaries: dict[str, str] = {}
    audit: dict[str, dict] = {}
    exact_seed_indices = {
        method_index
        for method_index in candidate_indices
        if method_leaf(bundle.methods[method_index].qualname) in targets
    }
    implementation_support: Counter[int] = Counter()
    for relation in ("calls", "overrides"):
        for source, target in bundle.repository_graph.edges.get(relation, ()):
            if source in exact_seed_indices and target in candidate_indices:
                implementation_support[target] += 1

    for support, very_strong, consensus, _, file_name, index in ranked:
        file_indices = [
            method_index for method_index in candidate_indices
            if bundle.methods[method_index].file == file_name
        ]

        def consensus_key(method_index: int) -> tuple:
            values = [percentiles[name][method_index] for name in channels]
            strongest = sorted(values, reverse=True)[:3]
            return (
                sum(value >= 0.95 for value in values),
                sum(value >= 0.99 for value in values),
                sum(strongest) / max(1, len(strongest)),
                max(values, default=0.0),
                -bundle.methods[method_index].lines,
            )

        def exact_target_score(method_index: int) -> int:
            method = bundle.methods[method_index]
            leaf = method_leaf(method.qualname)
            tokens = {
                token.lower()
                for value in (method.qualname, method.signature)
                for token in split_identifier(value)
            }
            return (2 if leaf in targets else 0) + len(tokens & targets)

        representatives: list[int] = []
        exact_candidates = [item for item in file_indices if exact_target_score(item) > 0]
        if exact_candidates:
            representatives.append(max(
                exact_candidates,
                key=lambda item: (exact_target_score(item), consensus_key(item)),
            ))
        implementation_candidates = [
            item for item in file_indices if implementation_support[item] > 0
        ]
        if implementation_candidates:
            implementation = max(
                implementation_candidates,
                key=lambda item: (implementation_support[item], consensus_key(item)),
            )
            if implementation not in representatives:
                representatives.append(implementation)
        for item in sorted(file_indices, key=consensus_key, reverse=True):
            if item not in representatives:
                representatives.append(item)
            if len(representatives) >= functions_per_file:
                break

        rendered: list[str] = []
        function_audit: list[dict] = []
        for method_index in representatives[:functions_per_file]:
            method = bundle.methods[method_index]
            operations = _method_static_operations(bundle, method_index)
            text = f"{method.signature}"
            if operations:
                text += " [" + "; ".join(operations) + "]"
            rendered.append(text)
            function_audit.append({
                "function": method.qualname,
                "exact_target_score": exact_target_score(method_index),
                "incoming_issue_api_edges": implementation_support[method_index],
                "consensus_key": [round(float(value), 6) for value in consensus_key(method_index)],
            })
        summaries[file_name] = " || ".join(rendered)
        audit[file_name] = {
            "functions": function_audit,
            "supporting_channels": support,
            "very_strong_channels": very_strong,
            "consensus_percentile": round(consensus, 6),
        }
    return summaries, audit


def summarize(records: list[dict]) -> dict:
    valid = [row for row in records if not row.get("model_error")]
    return {
        "version": records[0].get("version", VERSION) if records else VERSION,
        "instances": len(records),
        "valid_model_instances": len(valid),
        "pool_hits": sum(row["pool_hit"] for row in records),
        **{f"top{k}": sum(row["metrics"][f"top{k}"] for row in valid) for k in (1, 3, 5, 10, 20)},
        "model_errors": sum(bool(row.get("model_error")) for row in records),
        "average_explicit_targets": sum(len(row.get("explicit_targets", ())) for row in valid) / max(1, len(valid)),
        "average_enhanced_files": sum(row.get("enhanced_file_count", 0) for row in valid) / max(1, len(valid)),
        "average_directed_relations": sum(row.get("directed_relation_count", 0) for row in valid) / max(1, len(valid)),
        "average_function_summaries": sum(row.get("function_summary_count", 0) for row in valid) / max(1, len(valid)),
        "average_tokens": {
            key: sum(row.get(key, 0) for row in valid) / max(1, len(valid))
            for key in ("input_tokens", "output_tokens", "reasoning_tokens", "total_tokens")
        },
    }


def write_outputs(path: Path, records: list[dict]) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "records.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in records), encoding="utf-8"
    )
    (path / "summary.json").write_text(json.dumps(summarize(records), indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-records", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--repository-cache", type=Path, required=True)
    parser.add_argument("--graph-cache", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--api-base-url")
    parser.add_argument("--sample-size", type=int)
    parser.add_argument("--random-seed", type=int, default=20260813)
    parser.add_argument("--instance-list", type=Path)
    parser.add_argument("--exclude-instance-list", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--function-consensus-evidence",
        action="store_true",
        help="Add one static behavior summary for functions supported by multiple issue-related channels.",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Build prompts and metadata without calling the model.",
    )
    parser.add_argument(
        "--function-summary-limit",
        type=int,
        default=MAX_FUNCTION_SUMMARIES,
        help="Maximum candidate files receiving a function behavior summary.",
    )
    parser.add_argument(
        "--functions-per-file",
        type=int,
        default=2,
        help="Complementary representative functions shown for each selected file.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.function_summary_limit < 1:
        raise ValueError("--function-summary-limit must be at least 1")
    if args.functions_per_file < 1:
        raise ValueError("--functions-per-file must be at least 1")
    client: OpenAI | None = None
    if not args.prepare_only:
        api_key = os.getenv("OPENAI_API_KEY")
        api_base = args.api_base_url or os.getenv("OPENAI_API_BASE") or os.getenv("OPENAI_BASE_URL")
        if not api_key or not api_base:
            raise RuntimeError("OPENAI_API_KEY and API base URL are required")
        client = OpenAI(
            api_key=api_key,
            base_url=api_base,
            timeout=240.0,
            max_retries=0,
            http_client=httpx.Client(timeout=240.0, trust_env=False),
        )
    dataset = load_dataset(args.dataset)
    candidates = load_candidates(args.candidate_records)
    selected = sorted(candidates)
    if args.instance_list is not None:
        requested = [
            line.strip()
            for line in args.instance_list.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        missing = [instance_id for instance_id in requested if instance_id not in candidates]
        if missing:
            raise ValueError(f"instance list contains unknown candidate IDs: {missing[:3]}")
        selected = requested
    else:
        if args.exclude_instance_list is not None:
            excluded = {
                line.strip()
                for line in args.exclude_instance_list.read_text(encoding="utf-8").splitlines()
                if line.strip()
            }
            unknown = excluded - set(candidates)
            if unknown:
                raise ValueError(f"exclude list contains unknown candidate IDs: {sorted(unknown)[:3]}")
            selected = [instance_id for instance_id in selected if instance_id not in excluded]
        if args.sample_size is not None:
            selected = random.Random(args.random_seed).sample(selected, args.sample_size)
    if args.limit is not None:
        selected = selected[:args.limit]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "sampled_instances.txt").write_text("\n".join(selected) + "\n", encoding="utf-8")

    records_path = args.output_dir / "records.jsonl"
    completed: dict[str, dict] = {}
    if args.resume and records_path.exists():
        completed = {
            row["instance_id"]: row
            for row in (
                json.loads(line)
                for line in records_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
        }

    for position, instance_id in enumerate(selected, 1):
        if instance_id in completed and not completed[instance_id].get("model_error"):
            continue
        candidate = candidates[instance_id]
        top50 = candidate["candidate_topk"]
        row = dataset[instance_id]
        problem = str(row["problem_statement"])
        repository = args.repository_cache / str(row["repo"]).replace("/", "__")
        sources = source_at_revision(repository, str(row["base_commit"]), top50)

        symbols = ownership_symbols(problem)
        ownership = {
            name: ownership_facts(name, sources.get(name, ""), symbols)
            for name in top50
        }
        raw_targets = explicit_issue_targets(problem)
        targets = discriminative_targets(raw_targets, sources)
        all_facts = {
            name: fact
            for name in top50
            if (fact := precise_source_fact(sources.get(name, ""), targets)) is not None
        }
        selected_facts = choose_facts(all_facts)

        file_ids = opaque_file_ids(instance_id, top50)
        reverse_ids = {name: identifier for identifier, name in file_ids.items()}
        bundle = load_bundle(args.graph_cache / f"{instance_id}.pkl.gz")
        relations = specific_directed_relations(
            bundle, set(top50), selected_facts, reverse_ids, targets
        )
        function_summaries: dict[str, str] = {}
        function_summary_audit: dict[str, dict] = {}
        if args.function_consensus_evidence:
            function_summaries, function_summary_audit = consensus_function_summaries(
                bundle,
                set(top50),
                targets,
                args.function_summary_limit,
                args.functions_per_file,
            )
        relation_by_id: dict[str, list[str]] = {}
        for relation in relations:
            for identifier in file_ids:
                if relation.startswith(identifier + " "):
                    relation_by_id.setdefault(identifier, []).append(relation)

        cards: list[str] = []
        for identifier, name in file_ids.items():
            rendered = v1_card(identifier, name, candidate["evidence"])
            if ownership.get(name):
                rendered += "\n  module ownership facts: " + "; ".join(ownership[name])
            if name in selected_facts:
                rendered += "\n  target-specific code fact: " + selected_facts[name].text
            if relation_by_id.get(identifier):
                rendered += "\n  target-specific relation: " + "; ".join(relation_by_id[identifier])
            if name in function_summaries:
                rendered += "\n  issue-linked function behavior: " + function_summaries[name]
            cards.append(rendered)

        issue, issue_mode = structure_compress_issue(problem)
        # Reuse the V4 prompt verbatim.  When no precise facts exist, V2 is
        # therefore behaviorally identical to V4 instead of perturbing the
        # model with an empty profile or new decision rules.
        prompt = v4_build_prompt(issue, cards, list(file_ids))
        destination = args.output_dir / instance_id
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "file_ranking_prompt.txt").write_text(prompt, encoding="utf-8")

        prepared = {
            "version": VERSION_FUNCTION_DUAL if args.function_consensus_evidence and args.functions_per_file > 1 else (VERSION_FUNCTION_CONSENSUS if args.function_consensus_evidence else VERSION),
            "instance_id": instance_id,
            "gold_files": sorted(set(candidate["gold_files"])),
            "top50": top50,
            "file_ids": file_ids,
            "issue_mode": issue_mode,
            "raw_explicit_targets": sorted(raw_targets),
            "explicit_targets": sorted(targets),
            "enhanced_files": sorted(selected_facts),
            "directed_relations": relations,
            "function_summaries": function_summary_audit,
            "function_summary_file_count": len(function_summaries),
            "function_summary_count": sum(
                len(item.get("functions", ())) if "functions" in item else 1
                for item in function_summary_audit.values()
            ),
        }
        (destination / "prepared.json").write_text(json.dumps(prepared, indent=2), encoding="utf-8")
        if args.prepare_only:
            print(
                f"[{position}/{len(selected)}] prepared {instance_id} facts={len(selected_facts)} "
                f"relations={len(relations)} functions={len(function_summaries)}",
                flush=True,
            )
            del bundle, sources, ownership, all_facts, selected_facts
            gc.collect()
            continue

        usage: dict = {}
        raw = ""
        error: str | None = None
        try:
            assert client is not None
            ranked_ids, usage, raw = call_model(client, args.model, prompt, set(file_ids))
        except Exception as exc:
            ranked_ids = []
            error = f"{type(exc).__name__}: {exc}"
        (destination / "file_ranking_response.txt").write_text(raw, encoding="utf-8")
        model_order = [file_ids[identifier] for identifier in ranked_ids]
        final_order = model_order + [name for name in top50 if name not in model_order]
        gold = set(candidate["gold_files"])
        result = {
            "version": VERSION_FUNCTION_DUAL if args.function_consensus_evidence and args.functions_per_file > 1 else (VERSION_FUNCTION_CONSENSUS if args.function_consensus_evidence else VERSION),
            "instance_id": instance_id,
            "gold_files": sorted(gold),
            "pool_hit": int(bool(gold & set(top50))),
            "file_order": final_order,
            "model_error": error,
            "issue_mode": issue_mode,
            "raw_explicit_targets": sorted(raw_targets),
            "explicit_targets": sorted(targets),
            "enhanced_files": sorted(selected_facts),
            "enhanced_file_count": len(selected_facts),
            "directed_relations": relations,
            "directed_relation_count": len(relations),
            "function_summaries": function_summary_audit,
            "function_summary_file_count": len(function_summaries),
            "function_summary_count": sum(
                len(item.get("functions", ())) if "functions" in item else 1
                for item in function_summary_audit.values()
            ),
            "prompt_chars": len(prompt),
            "input_tokens": int(usage.get("prompt_tokens", 0)),
            "output_tokens": int(usage.get("completion_tokens", 0)),
            "reasoning_tokens": int(usage.get("reasoning_tokens", 0)),
            "total_tokens": int(usage.get("total_tokens", 0)),
            "metrics": {f"top{k}": hit(final_order, gold, k) for k in (1, 3, 5, 10, 20)},
        }
        (destination / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        completed[instance_id] = result
        ordered = [completed[key] for key in selected if key in completed]
        write_outputs(args.output_dir, ordered)
        print(
            f"[{position}/{len(selected)}] {instance_id} T1={result['metrics']['top1']} "
            f"T5={result['metrics']['top5']} targets={len(targets)} "
            f"facts={len(selected_facts)} relations={len(relations)} functions={len(function_summaries)} "
            f"tokens={result['total_tokens']} error={bool(error)}",
            flush=True,
        )
        del bundle, sources, ownership, all_facts, selected_facts
        gc.collect()

    ordered = [completed[key] for key in selected if key in completed]
    write_outputs(args.output_dir, ordered)
    print(json.dumps(summarize(ordered), indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
