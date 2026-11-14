#!/usr/bin/env python3
"""Static repository graph and intraprocedural program-dependence graphs."""

from __future__ import annotations

import ast
import gzip
import math
import pickle
import warnings
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from swebench_stage1_static_graph_v10 import (
    build_rich_relations,
    extract_line_anchors,
    method_class_qualname,
    module_name,
    parse_file_structure,
    source_path_matches,
)
from swebench_static_stage1 import (
    Method,
    build_typed_namespace_graph,
    extract_issue_signals,
    query_tokens,
    split_identifier,
)


GRAPH_VERSION = "swebench-static-program-graph-v11"


@dataclass(frozen=True)
class MethodRecord:
    label: str
    file: str
    qualname: str
    signature: str
    start: int
    end: int
    lines: int


@dataclass
class TypedGraph:
    node_types: list[str] = field(default_factory=list)
    node_labels: list[str] = field(default_factory=list)
    edges: dict[str, list[tuple[int, int]]] = field(default_factory=lambda: defaultdict(list))

    def add_node(self, node_type: str, label: str) -> int:
        node_id = len(self.node_types)
        self.node_types.append(node_type)
        self.node_labels.append(label)
        return node_id

    def add_edge(self, relation: str, source: int, target: int) -> None:
        if source != target:
            self.edges[relation].append((source, target))

    def deduplicate_edges(self) -> None:
        self.edges = {
            relation: sorted(set(values))
            for relation, values in self.edges.items()
            if values
        }


@dataclass
class LocalProgramGraph:
    method_index: int
    nodes: list[tuple[str, int, int, int]]
    ast_edges: list[tuple[int, int]]
    cfg_edges: list[tuple[int, int]]
    cdg_edges: list[tuple[int, int]]
    ddg_edges: list[tuple[int, int]]
    statement_text: dict[int, str]
    definitions: dict[int, tuple[str, ...]]
    uses: dict[int, tuple[str, ...]]
    score: float
    direct_score: float


@dataclass
class GraphBundle:
    version: str
    instance_id: str
    methods: list[MethodRecord]
    channels: dict[str, list[float]]
    repository_graph: TypedGraph
    local_graphs: list[LocalProgramGraph]
    statistics: dict[str, int | float]


class FunctionCollector(ast.NodeVisitor):
    def __init__(self) -> None:
        self.class_stack: list[str] = []
        self.functions: list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.class_stack.append(node.name)
        self.generic_visit(node)
        self.class_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.functions.append((".".join([*self.class_stack, node.name]), node))
        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.functions.append((".".join([*self.class_stack, node.name]), node))
        self.generic_visit(node)


def parse_method_nodes(repo: Path, methods: list[Method]) -> dict[int, tuple[ast.AST, str]]:
    by_file: dict[str, list[int]] = defaultdict(list)
    for idx, method in enumerate(methods):
        by_file[method.file].append(idx)
    result: dict[int, tuple[ast.AST, str]] = {}
    for file_name, indices in by_file.items():
        path = repo / file_name
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(text, filename=str(path))
        except (OSError, SyntaxError, ValueError):
            continue
        collector = FunctionCollector()
        collector.visit(tree)
        candidates: dict[str, list[ast.AST]] = defaultdict(list)
        for qualname, node in collector.functions:
            candidates[qualname].append(node)
        for idx in indices:
            method = methods[idx]
            choices = candidates.get(method.qualname, [])
            if not choices:
                continue
            choices = sorted(
                choices,
                key=lambda node: (
                    abs(getattr(node, "end_lineno", node.lineno) - method.end),
                    abs(node.lineno - method.start),
                ),
            )
            result[idx] = (choices[0], text)
    return result


def iter_ast_children(node: ast.AST, root: ast.AST) -> Iterable[ast.AST]:
    for child in ast.iter_child_nodes(node):
        yield child
        if child is not root and isinstance(
            child,
            (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda),
        ):
            continue
        yield from iter_ast_children(child, root)


def attribute_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = attribute_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    if isinstance(node, ast.Subscript):
        return attribute_name(node.value)
    return ""


class DirectUseDefVisitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.definitions: set[str] = set()
        self.uses: set[str] = set()

    def generic_visit(self, node: ast.AST) -> None:
        for _, value in ast.iter_fields(node):
            values = value if isinstance(value, list) else [value]
            for child in values:
                if not isinstance(child, ast.AST):
                    continue
                if isinstance(child, ast.stmt):
                    continue
                self.visit(child)

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self.definitions.add(node.id)
        else:
            self.uses.add(node.id)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        name = attribute_name(node)
        if name:
            if isinstance(node.ctx, (ast.Store, ast.Del)):
                self.definitions.add(name)
            else:
                self.uses.add(name)
        self.visit(node.value)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.definitions.add(node.name)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.definitions.add(node.name)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.definitions.add(node.name)


def direct_use_defs(statement: ast.stmt) -> tuple[set[str], set[str]]:
    visitor = DirectUseDefVisitor()
    visitor.visit(statement)
    if isinstance(statement, ast.AugAssign):
        target = attribute_name(statement.target)
        if target:
            visitor.uses.add(target)
    return visitor.definitions, visitor.uses


class LocalGraphBuilder:
    def __init__(
        self,
        method_index: int,
        function: ast.FunctionDef | ast.AsyncFunctionDef,
        source: str,
        issue_tokens: set[str],
        line_anchors: list[tuple[str, int, float, str]],
        method_file: str,
    ) -> None:
        self.method_index = method_index
        self.function = function
        self.source = source
        self.source_lines = source.splitlines()
        self.issue_tokens = issue_tokens
        self.line_anchors = line_anchors
        self.method_file = method_file
        self.nodes: list[tuple[str, int, int, int]] = []
        self.node_by_ast: dict[int, int] = {}
        self.ast_edges: list[tuple[int, int]] = []
        self.cfg_edges: set[tuple[int, int]] = set()
        self.cdg_edges: set[tuple[int, int]] = set()
        self.statement_text: dict[int, str] = {}
        self.definitions: dict[int, tuple[str, ...]] = {}
        self.uses: dict[int, tuple[str, ...]] = {}
        self.statement_ids: set[int] = set()
        self.entry = self._synthetic("ENTRY")
        self.exit = self._synthetic("EXIT")

    def _synthetic(self, kind: str) -> int:
        node_id = len(self.nodes)
        self.nodes.append((kind, 0, 0, 0))
        return node_id

    def _add_ast(self, node: ast.AST) -> int:
        key = id(node)
        if key in self.node_by_ast:
            return self.node_by_ast[key]
        node_id = len(self.nodes)
        self.node_by_ast[key] = node_id
        self.nodes.append((
            type(node).__name__,
            int(getattr(node, "lineno", 0)),
            int(getattr(node, "end_lineno", getattr(node, "lineno", 0))),
            int(getattr(node, "col_offset", 0)),
        ))
        if isinstance(node, ast.stmt):
            self.statement_ids.add(node_id)
            segment = ast.get_source_segment(self.source, node) or ""
            if not segment and getattr(node, "lineno", 0):
                segment = self.source_lines[node.lineno - 1]
            self.statement_text[node_id] = segment
            definitions, uses = direct_use_defs(node)
            self.definitions[node_id] = tuple(sorted(definitions))
            self.uses[node_id] = tuple(sorted(uses))
        return node_id

    def _build_ast_layer(self) -> None:
        root_id = self._add_ast(self.function)
        self.statement_ids.discard(root_id)
        self.statement_text.pop(root_id, None)
        self.definitions.pop(root_id, None)
        self.uses.pop(root_id, None)

        def visit(parent: ast.AST) -> None:
            parent_id = self._add_ast(parent)
            for child in ast.iter_child_nodes(parent):
                child_id = self._add_ast(child)
                self.ast_edges.append((parent_id, child_id))
                if child is not self.function and isinstance(
                    child,
                    (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda),
                ):
                    continue
                visit(child)

        visit(self.function)
        self.ast_edges.append((self.entry, root_id))
        args = {
            arg.arg
            for arg in (
                self.function.args.posonlyargs
                + self.function.args.args
                + self.function.args.kwonlyargs
            )
        }
        if self.function.args.vararg:
            args.add(self.function.args.vararg.arg)
        if self.function.args.kwarg:
            args.add(self.function.args.kwarg.arg)
        self.definitions[self.entry] = tuple(sorted(args))
        self.uses[self.entry] = ()

    def _controlled(self, statements: list[ast.stmt]) -> set[int]:
        controlled: set[int] = set()
        stack = list(statements)
        while stack:
            statement = stack.pop()
            controlled.add(self._add_ast(statement))
            if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            for _, value in ast.iter_fields(statement):
                if isinstance(value, list):
                    stack.extend(child for child in value if isinstance(child, ast.stmt))
                elif isinstance(value, ast.stmt):
                    stack.append(value)
        return controlled

    def _edge_to_all(self, source: int, targets: Iterable[int]) -> None:
        for target in targets:
            self.cfg_edges.add((source, target))

    def _block(
        self,
        statements: list[ast.stmt],
        follow: set[int],
        break_target: set[int] | None = None,
        continue_target: set[int] | None = None,
    ) -> set[int]:
        entries = set(follow)
        for statement in reversed(statements):
            entries = self._statement(statement, entries, break_target, continue_target)
        return entries

    def _statement(
        self,
        statement: ast.stmt,
        follow: set[int],
        break_target: set[int] | None,
        continue_target: set[int] | None,
    ) -> set[int]:
        node_id = self._add_ast(statement)
        if isinstance(statement, (ast.Return, ast.Raise)):
            self.cfg_edges.add((node_id, self.exit))
            return {node_id}
        if isinstance(statement, ast.Break):
            self._edge_to_all(node_id, break_target or follow)
            return {node_id}
        if isinstance(statement, ast.Continue):
            self._edge_to_all(node_id, continue_target or follow)
            return {node_id}
        if isinstance(statement, ast.If):
            body = self._block(statement.body, follow, break_target, continue_target)
            other = self._block(statement.orelse, follow, break_target, continue_target) if statement.orelse else follow
            self._edge_to_all(node_id, body | other)
            for target in self._controlled([*statement.body, *statement.orelse]):
                self.cdg_edges.add((node_id, target))
            return {node_id}
        if isinstance(statement, (ast.For, ast.AsyncFor, ast.While)):
            body = self._block(statement.body, {node_id}, follow, {node_id})
            other = self._block(statement.orelse, follow, follow, {node_id}) if statement.orelse else follow
            self._edge_to_all(node_id, body | other)
            for target in self._controlled([*statement.body, *statement.orelse]):
                self.cdg_edges.add((node_id, target))
            return {node_id}
        if isinstance(statement, (ast.With, ast.AsyncWith)):
            body = self._block(statement.body, follow, break_target, continue_target)
            self._edge_to_all(node_id, body or follow)
            for target in self._controlled(statement.body):
                self.cdg_edges.add((node_id, target))
            return {node_id}
        if isinstance(statement, ast.Try):
            final_follow = follow
            if statement.finalbody:
                final_follow = self._block(statement.finalbody, follow, break_target, continue_target)
            body = self._block(statement.body, final_follow, break_target, continue_target)
            handlers: set[int] = set()
            for handler in statement.handlers:
                handlers |= self._block(handler.body, final_follow, break_target, continue_target)
            other = self._block(statement.orelse, final_follow, break_target, continue_target) if statement.orelse else set()
            self._edge_to_all(node_id, body | handlers | other | final_follow)
            controlled = [*statement.body, *statement.orelse, *statement.finalbody]
            controlled.extend(child for handler in statement.handlers for child in handler.body)
            for target in self._controlled(controlled):
                self.cdg_edges.add((node_id, target))
            return {node_id}
        if isinstance(statement, ast.Match):
            entries: set[int] = set()
            controlled: list[ast.stmt] = []
            for case in statement.cases:
                entries |= self._block(case.body, follow, break_target, continue_target)
                controlled.extend(case.body)
            self._edge_to_all(node_id, entries or follow)
            for target in self._controlled(controlled):
                self.cdg_edges.add((node_id, target))
            return {node_id}
        self._edge_to_all(node_id, follow)
        return {node_id}

    def _build_cfg_cdg(self) -> None:
        entries = self._block(self.function.body, {self.exit})
        self._edge_to_all(self.entry, entries or {self.exit})

    def _build_ddg(self) -> list[tuple[int, int]]:
        flow_nodes = sorted(self.statement_ids | {self.entry, self.exit})
        predecessors: dict[int, set[int]] = defaultdict(set)
        for source, target in self.cfg_edges:
            predecessors[target].add(source)
        incoming: dict[int, dict[str, frozenset[int]]] = {node: {} for node in flow_nodes}
        outgoing: dict[int, dict[str, frozenset[int]]] = {node: {} for node in flow_nodes}
        for _ in range(max(8, min(100, len(flow_nodes) * 2))):
            changed = False
            for node in flow_nodes:
                merged: dict[str, set[int]] = defaultdict(set)
                for predecessor in predecessors.get(node, ()):
                    for name, definitions in outgoing.get(predecessor, {}).items():
                        merged[name].update(definitions)
                new_in = {name: frozenset(values) for name, values in merged.items()}
                new_out = dict(new_in)
                for name in self.definitions.get(node, ()):
                    new_out[name] = frozenset({node})
                if new_in != incoming[node] or new_out != outgoing[node]:
                    incoming[node] = new_in
                    outgoing[node] = new_out
                    changed = True
            if not changed:
                break
        ddg: set[tuple[int, int]] = set()
        for node in flow_nodes:
            for name in self.uses.get(node, ()):
                for definition in incoming[node].get(name, ()):
                    if definition != node:
                        ddg.add((definition, node))
        return sorted(ddg)

    def _score(self, ddg_edges: list[tuple[int, int]]) -> tuple[float, float]:
        direct: dict[int, float] = {}
        line_values = [
            (line, weight)
            for path, line, weight, _ in self.line_anchors
            if source_path_matches(self.method_file, path)
        ]
        for node in self.statement_ids:
            text_tokens = set(split_identifier(self.statement_text.get(node, "")))
            overlap = len(text_tokens & self.issue_tokens)
            score = overlap / math.sqrt(max(1, len(text_tokens)))
            _, start, end, _ = self.nodes[node]
            for line, weight in line_values:
                if start <= line <= end:
                    score = max(score, weight)
            direct[node] = score
        propagated = dict(direct)
        dependency_targets: list[tuple[dict[int, set[int]], float]] = []
        dependency_sources: list[tuple[dict[int, set[int]], float]] = []
        for edges, weight in (
            (ddg_edges, 0.90),
            (sorted(self.cdg_edges), 0.78),
            (sorted(self.cfg_edges), 0.35),
        ):
            targets_by_source: dict[int, set[int]] = defaultdict(set)
            sources_by_target: dict[int, set[int]] = defaultdict(set)
            for source, target in edges:
                targets_by_source[source].add(target)
                sources_by_target[target].add(source)
            dependency_targets.append((targets_by_source, weight))
            dependency_sources.append((sources_by_target, 0.28 * weight))
        for decay in (1.0, 0.62, 0.38):
            previous = dict(propagated)
            for node in self.statement_ids:
                value = previous.get(node, 0.0)
                # A relevant use promotes the definition/controller that can
                # create it. Forward propagation is retained at lower weight.
                for targets, weight in dependency_targets:
                    value = max(
                        value,
                        max((previous.get(target, 0.0) * weight * decay for target in targets.get(node, ())), default=0.0),
                    )
                for sources, weight in dependency_sources:
                    value = max(
                        value,
                        max((previous.get(source, 0.0) * weight * decay for source in sources.get(node, ())), default=0.0),
                    )
                propagated[node] = value
        values = sorted(propagated.values(), reverse=True)
        direct_max = max(direct.values(), default=0.0)
        if not values:
            return 0.0, direct_max
        top = values[:3]
        return values[0] + 0.35 * sum(top) / len(top), direct_max

    def build(self) -> LocalProgramGraph:
        self._build_ast_layer()
        self._build_cfg_cdg()
        ddg_edges = self._build_ddg()
        score, direct_score = self._score(ddg_edges)
        return LocalProgramGraph(
            method_index=self.method_index,
            nodes=self.nodes,
            ast_edges=sorted(set(self.ast_edges)),
            cfg_edges=sorted(self.cfg_edges),
            cdg_edges=sorted(self.cdg_edges),
            ddg_edges=ddg_edges,
            statement_text=self.statement_text,
            definitions=self.definitions,
            uses=self.uses,
            score=score,
            direct_score=direct_score,
        )


def _resolve_import_file(import_name: str, module_files: dict[str, set[str]]) -> set[str]:
    parts = import_name.split(".")
    for end in range(len(parts), 0, -1):
        module = ".".join(parts[:end])
        if module in module_files:
            return module_files[module]
    return set()


def build_repository_graph(
    repo: Path,
    methods: list[Method],
) -> tuple[TypedGraph, list[int]]:
    graph = TypedGraph()
    method_nodes = [graph.add_node("method", method.label) for method in methods]
    files = sorted({method.file for method in methods})
    file_nodes = {name: graph.add_node("file", name) for name in files}
    class_names = sorted({
        (method.file, method_class_qualname(method))
        for method in methods
        if method_class_qualname(method)
    })
    class_nodes = {
        key: graph.add_node("class", f"{key[0]}::{key[1]}")
        for key in class_names
    }
    field_keys = sorted({
        (method.file, method_class_qualname(method), field_name)
        for method in methods
        if method_class_qualname(method)
        for field_name in (*method.field_reads, *method.field_writes)
    })
    field_nodes = {
        key: graph.add_node("field", f"{key[0]}::{key[1]}.{key[2]}")
        for key in field_keys
    }
    for idx, method in enumerate(methods):
        graph.add_edge("file_contains_method", file_nodes[method.file], method_nodes[idx])
        class_name = method_class_qualname(method)
        if class_name:
            graph.add_edge("class_contains_method", class_nodes[(method.file, class_name)], method_nodes[idx])
            graph.add_edge("file_contains_class", file_nodes[method.file], class_nodes[(method.file, class_name)])
            for field_name in method.field_reads:
                graph.add_edge("reads_field", method_nodes[idx], field_nodes[(method.file, class_name, field_name)])
            for field_name in method.field_writes:
                graph.add_edge("writes_field", method_nodes[idx], field_nodes[(method.file, class_name, field_name)])

    imports, class_bases = parse_file_structure(repo, methods)
    module_files: dict[str, set[str]] = defaultdict(set)
    for file_name in files:
        module_files[module_name(file_name)].add(file_name)
    for source_file, aliases in imports.items():
        for imported in aliases.values():
            for target_file in _resolve_import_file(imported, module_files):
                graph.add_edge("imports", file_nodes[source_file], file_nodes[target_file])

    classes_by_short: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for key in class_nodes:
        classes_by_short[key[1].rsplit(".", 1)[-1]].append(key)
    for child, bases in class_bases.items():
        if child not in class_nodes:
            continue
        for base in bases:
            matches = classes_by_short.get(base.rsplit(".", 1)[-1], ())
            if len(matches) <= 8:
                for parent in matches:
                    graph.add_edge("inherits", class_nodes[child], class_nodes[parent])

    typed = build_typed_namespace_graph(methods)
    rich = build_rich_relations(repo, methods)
    for source in range(len(methods)):
        callees = typed.callees[source] | rich.import_callees[source]
        for target in callees:
            graph.add_edge("calls", method_nodes[source], method_nodes[target])
        for target in rich.overrides[source]:
            graph.add_edge("overrides", method_nodes[source], method_nodes[target])
    graph.deduplicate_edges()
    return graph, method_nodes


RELATION_WEIGHTS = {
    "file_contains_method": (0.70, 0.18),
    "file_contains_class": (0.50, 0.18),
    "class_contains_method": (0.65, 0.22),
    "imports": (0.75, 0.28),
    "inherits": (0.72, 0.30),
    "calls": (1.00, 0.38),
    "overrides": (0.82, 0.42),
    "reads_field": (0.58, 0.42),
    "writes_field": (0.72, 0.48),
}


def minmax(values: list[float]) -> list[float]:
    if not values:
        return []
    low = min(values)
    high = max(values)
    if high <= low:
        return [0.0 for _ in values]
    return [(value - low) / (high - low) for value in values]


def propagate_repository_evidence(
    graph: TypedGraph,
    method_nodes: list[int],
    methods: list[Method],
    problem: str,
) -> list[float]:
    node_count = len(graph.node_types)
    seed = [0.0] * node_count
    lexical = minmax([
        method.lexical_score + method.behavior_score + 0.75 * method.entity_score
        for method in methods
    ])
    files: dict[str, list[int]] = defaultdict(list)
    for idx, method in enumerate(methods):
        files[method.file].append(idx)
        seed[method_nodes[idx]] = 0.55 * lexical[idx]
    file_nodes = {
        label: idx
        for idx, (kind, label) in enumerate(zip(graph.node_types, graph.node_labels))
        if kind == "file"
    }
    file_values = {
        file_name: max(methods[idx].file_score for idx in indices)
        for file_name, indices in files.items()
    }
    normalized_files = dict(zip(file_values, minmax(list(file_values.values()))))
    for file_name, value in normalized_files.items():
        seed[file_nodes[file_name]] = max(seed[file_nodes[file_name]], value)
    for path, line, weight, _ in extract_line_anchors(problem):
        for idx, method in enumerate(methods):
            if source_path_matches(method.file, path) and method.start <= line <= method.end:
                seed[method_nodes[idx]] = max(seed[method_nodes[idx]], min(1.0, weight / 3.5))
    total = sum(seed)
    if not total:
        return [0.0 for _ in methods]
    seed = [value / total for value in seed]

    transitions: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for relation, edges in graph.edges.items():
        forward_weight, reverse_weight = RELATION_WEIGHTS.get(relation, (0.4, 0.15))
        by_source: dict[int, list[int]] = defaultdict(list)
        by_target: dict[int, list[int]] = defaultdict(list)
        for source, target in edges:
            by_source[source].append(target)
            by_target[target].append(source)
        for source, targets in by_source.items():
            if len(targets) <= 80:
                weight = forward_weight / len(targets)
                transitions[source].extend((target, weight) for target in targets)
        for target, sources in by_target.items():
            if len(sources) <= 80:
                weight = reverse_weight / len(sources)
                transitions[target].extend((source, weight) for source in sources)
    for source, targets in transitions.items():
        total_weight = sum(weight for _, weight in targets)
        if total_weight > 1.0:
            transitions[source] = [(target, weight / total_weight) for target, weight in targets]

    alpha = 0.30
    scores = list(seed)
    for _ in range(30):
        updated = [alpha * value for value in seed]
        dangling = 0.0
        for source, value in enumerate(scores):
            targets = transitions.get(source)
            if not targets:
                dangling += value
                continue
            transferred = 0.0
            for target, weight in targets:
                contribution = (1.0 - alpha) * value * weight
                updated[target] += contribution
                transferred += contribution
            dangling += max(0.0, (1.0 - alpha) * value - transferred)
        if dangling:
            for idx, value in enumerate(seed):
                updated[idx] += dangling * value
        delta = sum(abs(a - b) for a, b in zip(updated, scores))
        scores = updated
        if delta < 1e-10:
            break
    return [scores[node] for node in method_nodes]


def build_local_graphs(
    repo: Path,
    methods: list[Method],
    problem: str,
) -> tuple[list[LocalProgramGraph], list[float]]:
    method_nodes = parse_method_nodes(repo, methods)
    issue_tokens = set(query_tokens(problem))
    line_anchors = extract_line_anchors(problem)
    graphs: list[LocalProgramGraph] = []
    scores = [0.0 for _ in methods]
    for idx, (node, source) in method_nodes.items():
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        graph = LocalGraphBuilder(
            idx,
            node,
            source,
            issue_tokens,
            line_anchors,
            methods[idx].file,
        ).build()
        graphs.append(graph)
        scores[idx] = graph.score
    return graphs, scores


def save_bundle(bundle: GraphBundle, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(temporary, "wb", compresslevel=1) as handle:
        pickle.dump(bundle, handle, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(path)


def load_bundle(path: Path) -> GraphBundle:
    with gzip.open(path, "rb") as handle:
        bundle = pickle.load(handle)
    if not isinstance(bundle, GraphBundle) or bundle.version != GRAPH_VERSION:
        raise ValueError(f"Incompatible graph cache: {path}")
    return bundle


def graph_statistics(repository_graph: TypedGraph, local_graphs: list[LocalProgramGraph]) -> dict[str, int]:
    statistics: dict[str, int] = {
        "repository_nodes": len(repository_graph.node_types),
        "repository_edges": sum(len(edges) for edges in repository_graph.edges.values()),
        "local_method_graphs": len(local_graphs),
        "ast_nodes": sum(len(graph.nodes) for graph in local_graphs),
        "ast_edges": sum(len(graph.ast_edges) for graph in local_graphs),
        "cfg_edges": sum(len(graph.cfg_edges) for graph in local_graphs),
        "cdg_edges": sum(len(graph.cdg_edges) for graph in local_graphs),
        "ddg_edges": sum(len(graph.ddg_edges) for graph in local_graphs),
    }
    for relation, edges in repository_graph.edges.items():
        statistics[f"repo_{relation}_edges"] = len(edges)
    return statistics
