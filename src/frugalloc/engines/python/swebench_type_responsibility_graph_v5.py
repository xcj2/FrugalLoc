"""High-confidence receiver-type call augmentation for function discovery.

The base repository graph resolves direct name calls.  This module adds only
calls whose receiver type can be derived locally from a constructor, a
``self`` field, ``self.__class__``, or a previously inferred function return.
It deliberately avoids speculative whole-program points-to analysis.
"""

from __future__ import annotations

import ast
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from swebench_stage1_function_responsibility_v4 import (
    _file_top_indices,
    build_function_responsibility_v4,
)
from swebench_multilevel_retrieval_v25 import MethodEvidence
from swebench_static_stage1 import extract_issue_signals, split_identifier


QUALIFIED_CALL_RE = re.compile(
    r"\b(?P<class>[A-Za-z_][A-Za-z0-9_]*)\.(?P<method>[A-Za-z_][A-Za-z0-9_]*)\s*\("
)


@dataclass
class ParsedMethod:
    index: int
    node: ast.FunctionDef | ast.AsyncFunctionDef
    class_key: str | None
    field_types: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    local_types: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    return_types: set[str] = field(default_factory=set)


def _class_leaf(key: str | None) -> str:
    return key.rsplit(".", 1)[-1] if key else ""


def _dotted_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _dotted_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    return None


def _iter_assignments(node: ast.AST):
    for child in ast.walk(node):
        if isinstance(child, (ast.Assign, ast.AnnAssign)):
            value = child.value
            targets = child.targets if isinstance(child, ast.Assign) else [child.target]
            if value is not None:
                yield targets, value


def _method_nodes(bundle, repository: Path, allowed: set[int]) -> tuple[dict[int, ParsedMethod], dict[str, set[str]]]:
    """Parse only the candidate files and match AST definitions to cache IDs."""
    by_file_start = {
        (bundle.methods[index].file, bundle.methods[index].start): index
        for index in allowed
    }
    parsed: dict[int, ParsedMethod] = {}
    bases: dict[str, set[str]] = defaultdict(set)
    files = sorted({bundle.methods[index].file for index in allowed})

    def resolve_base(base: ast.AST) -> str | None:
        name = _dotted_name(base)
        return name.rsplit(".", 1)[-1] if name else None

    for file_name in files:
        try:
            tree = ast.parse((repository / file_name).read_text(encoding="utf-8", errors="replace"), filename=file_name)
        except (OSError, SyntaxError, ValueError):
            continue

        class Visitor(ast.NodeVisitor):
            def __init__(self) -> None:
                self.stack: list[str] = []

            def visit_ClassDef(self, node: ast.ClassDef) -> None:
                class_key = ".".join(self.stack + [node.name])
                bases[class_key].update(base for item in node.bases if (base := resolve_base(item)))
                self.stack.append(node.name)
                self.generic_visit(node)
                self.stack.pop()

            def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
                # The repository extractor records a decorated function at
                # its first decorator, while ``ast.FunctionDef.lineno`` is
                # the ``def`` line.  Accept both source positions.
                starts = [node.lineno, *(item.lineno for item in node.decorator_list)]
                index = next(
                    (by_file_start.get((file_name, start)) for start in starts if (file_name, start) in by_file_start),
                    None,
                )
                if index is not None:
                    parsed[index] = ParsedMethod(index, node, ".".join(self.stack) or None)
                self.generic_visit(node)

            def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
                self.visit_FunctionDef(node)

        Visitor().visit(tree)
    return parsed, bases


def _class_method_index(bundle, allowed: set[int]) -> tuple[dict[str, set[int]], dict[tuple[str, str], set[int]]]:
    classes: dict[str, set[int]] = defaultdict(set)
    methods: dict[tuple[str, str], set[int]] = defaultdict(set)
    for index in allowed:
        parts = bundle.methods[index].qualname.split(".")
        if len(parts) < 2:
            continue
        class_key = ".".join(parts[:-1])
        leaf = parts[-1]
        classes[_class_leaf(class_key)].add(index)
        methods[(_class_leaf(class_key), leaf)].add(index)
    return classes, methods


def _constructor_types(node: ast.AST, class_methods: dict[str, set[int]]) -> set[str]:
    """Conservatively recognize constructor-style expressions by class leaf."""
    if isinstance(node, ast.Call):
        name = _dotted_name(node.func)
        if name:
            leaf = name.rsplit(".", 1)[-1]
            if leaf in class_methods:
                return {leaf}
    if isinstance(node, ast.BoolOp):
        return set().union(*(_constructor_types(value, class_methods) for value in node.values))
    if isinstance(node, ast.IfExp):
        return _constructor_types(node.body, class_methods) | _constructor_types(node.orelse, class_methods)
    return set()


def _base_types(
    class_name: str,
    bases: dict[str, set[str]],
    class_methods: dict[str, set[int]],
) -> set[str]:
    result: set[str] = set()
    queue = list(bases.get(class_name, ()))
    while queue:
        current = queue.pop()
        if current in result:
            continue
        result.add(current)
        queue.extend(bases.get(current, ()))
    return {value for value in result if value in class_methods}


def build_type_aware_callees(bundle, repository: Path, allowed: set[int]) -> tuple[dict[int, set[int]], dict[str, int]]:
    """Infer additional ``receiver.method()`` edges inside selected files."""
    parsed, bases = _method_nodes(bundle, repository, allowed)
    class_methods, methods_by_class = _class_method_index(bundle, allowed)
    parsed_by_index = parsed
    return_types: dict[int, set[str]] = defaultdict(set)
    fields: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    properties: dict[str, dict[str, int]] = defaultdict(dict)
    for item in parsed.values():
        if not item.class_key:
            continue
        if any(_dotted_name(decorator) == "property" for decorator in item.node.decorator_list):
            properties[_class_leaf(item.class_key)][item.node.name] = item.index

    def resolve_method_targets(class_names: set[str], name: str) -> set[int]:
        targets: set[int] = set()
        for class_name in class_names:
            targets.update(methods_by_class.get((class_name, name), ()))
            for base in _base_types(class_name, bases, class_methods):
                targets.update(methods_by_class.get((base, name), ()))
        return targets

    def infer_expr(node: ast.AST, current_class: str | None, env: dict[str, set[str]]) -> set[str]:
        if isinstance(node, ast.Name):
            if node.id == "self" and current_class:
                return {_class_leaf(current_class)}
            return set(env.get(node.id, ())) | ({node.id} if node.id in class_methods else set())
        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and node.value.id == "self" and node.attr == "__class__" and current_class:
                return {_class_leaf(current_class)}
            receiver = infer_expr(node.value, current_class, env)
            result: set[str] = set()
            for class_name in receiver:
                result.update(fields[class_name].get(node.attr, ()))
                # ``@property`` is a type-preserving object boundary, not a
                # generic call.  Its inferred return types let
                # ``clone.query.set_empty()`` resolve through QuerySet.query.
                getter = properties.get(class_name, {}).get(node.attr)
                if getter is not None:
                    result.update(return_types.get(getter, ()))
            return result
        if isinstance(node, ast.Call):
            constructor = _constructor_types(node, class_methods)
            if constructor:
                return constructor
            if isinstance(node.func, ast.Attribute) and node.func.attr == "__class__":
                return infer_expr(node.func, current_class, env)
            targets = resolve_call(node, current_class, env)
            return set().union(*(return_types.get(target, set()) for target in targets))
        if isinstance(node, ast.BoolOp):
            return set().union(*(infer_expr(value, current_class, env) for value in node.values))
        if isinstance(node, ast.IfExp):
            return infer_expr(node.body, current_class, env) | infer_expr(node.orelse, current_class, env)
        return set()

    def resolve_call(node: ast.Call, current_class: str | None, env: dict[str, set[str]]) -> set[int]:
        func = node.func
        if isinstance(func, ast.Name):
            # Module-level functions are only unambiguous within the selected
            # files.  Class constructors are handled separately above.
            return {
                index for index in allowed
                if bundle.methods[index].qualname == func.id
            }
        if not isinstance(func, ast.Attribute):
            return set()
        if isinstance(func.value, ast.Call) and isinstance(func.value.func, ast.Name) and func.value.func.id == "super":
            if current_class:
                return resolve_method_targets(_base_types(_class_leaf(current_class), bases, class_methods), func.attr)
            return set()
        receiver = infer_expr(func.value, current_class, env)
        return resolve_method_targets(receiver, func.attr)

    # A small fixed point captures constructor/field/return facts such as
    # ``self.query = Query(...)`` and ``return self._clone()``.
    for _ in range(5):
        changed = False
        for item in parsed.values():
            current = _class_leaf(item.class_key)
            env: dict[str, set[str]] = defaultdict(set)
            for arg in (*item.node.args.posonlyargs, *item.node.args.args, *item.node.args.kwonlyargs):
                if arg.annotation:
                    env[arg.arg].update(_constructor_types(arg.annotation, class_methods))
                    name = _dotted_name(arg.annotation)
                    if name and name.rsplit(".", 1)[-1] in class_methods:
                        env[arg.arg].add(name.rsplit(".", 1)[-1])
            for targets, value in _iter_assignments(item.node):
                types = infer_expr(value, current, env)
                for target in targets:
                    if isinstance(target, ast.Name):
                        before = len(env[target.id])
                        env[target.id].update(types)
                        changed |= len(env[target.id]) != before
                    elif isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) and target.value.id == "self" and current:
                        before = len(fields[current][target.attr])
                        fields[current][target.attr].update(types)
                        changed |= len(fields[current][target.attr]) != before
            for child in ast.walk(item.node):
                if isinstance(child, ast.Return) and child.value is not None:
                    types = infer_expr(child.value, current, env)
                    if isinstance(child.value, ast.Name) and child.value.id == "self" and current:
                        types.add(current)
                    before = len(return_types[item.index])
                    return_types[item.index].update(types)
                    changed |= len(return_types[item.index]) != before
        if not changed:
            break

    extra: dict[int, set[int]] = defaultdict(set)
    for item in parsed.values():
        current = _class_leaf(item.class_key)
        env: dict[str, set[str]] = defaultdict(set)
        for arg in (*item.node.args.posonlyargs, *item.node.args.args, *item.node.args.kwonlyargs):
            if arg.annotation:
                name = _dotted_name(arg.annotation)
                if name and name.rsplit(".", 1)[-1] in class_methods:
                    env[arg.arg].add(name.rsplit(".", 1)[-1])
        for targets, value in _iter_assignments(item.node):
            types = infer_expr(value, current, env)
            for target in targets:
                if isinstance(target, ast.Name):
                    env[target.id].update(types)
        for call in (node for node in ast.walk(item.node) if isinstance(node, ast.Call)):
            targets = resolve_call(call, current, env)
            # Keep only new targets.  Existing name-resolved edges stay in V11.
            extra[item.index].update(target for target in targets if target != item.index)

    stats = {
        "parsed_methods": len(parsed),
        "typed_callers": sum(bool(targets) for targets in extra.values()),
        "typed_edges": sum(len(targets) for targets in extra.values()),
        "typed_fields": sum(len(values) for values in fields.values()),
    }
    return dict(extra), stats


def interface_call_anchors(
    bundle,
    problem: str,
    allowed: set[int],
    include_module_implementations: bool = False,
) -> dict[int, set[str]]:
    """Anchor an explicit ``Class.method()`` Issue call to its declaration."""
    direct: dict[int, set[str]] = defaultdict(set)
    calls = {(match.group("class"), match.group("method")) for match in QUALIFIED_CALL_RE.finditer(problem)}
    signals = extract_issue_signals(problem)
    # Reproduction snippets often call a module-level façade such as
    # ``pyplot.clf()`` while the state-changing implementation is a class
    # method such as ``FigureBase.clf()``. Resolve that façade to a small,
    # unambiguous set of same-leaf implementations. High-frequency names
    # (``get``, ``filter``, ``draw``) are intentionally excluded so this does
    # not turn ordinary prose into a repository-wide direct anchor.
    bare_calls = {
        value.lower()
        for value in signals.method_symbols
        if value.lower() not in {"get", "set", "call", "filter", "query", "values"}
    }
    leaf_frequency = Counter(
        bundle.methods[index].qualname.rsplit(".", 1)[-1].lower()
        for index in allowed
    )
    for index in allowed:
        parts = bundle.methods[index].qualname.split(".")
        if len(parts) < 2:
            continue
        class_name, method = parts[-2], parts[-1]
        if any(class_name == owner and method == name for owner, name in calls):
            direct[index].add("named interface call")
        elif (
            include_module_implementations
            and method.lower() in bare_calls
            and leaf_frequency[method.lower()] <= 5
        ):
            direct[index].add("named interface call")
    return direct


def _call_leaf(node: ast.Call) -> str | None:
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    if isinstance(node.func, ast.Name):
        return node.func.id
    return None


def _parameters(node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    values = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
    return [argument.arg for argument in values if argument.arg not in {"self", "cls"}]


def missing_argument_anchors(bundle, problem: str, repository: Path, allowed: set[int]) -> dict[int, set[str]]:
    """Find a caller that omits an Issue-related parameter of a named API.

    This is intentionally narrow: the Issue must name an API-like symbol and a
    second identifier must overlap with one of that API's formal parameters.
    It captures missing forwarding/mapping logic without treating every call
    as suspicious.
    """
    signals = extract_issue_signals(problem)
    api_names = {name.lower() for name in signals.method_symbols if name.lower() not in {"get", "set", "call"}}
    issue_terms = set(signals.query_tokens)
    if not api_names or not issue_terms:
        return {}
    parsed, _ = _method_nodes(bundle, repository, allowed)
    targets: dict[str, list[ParsedMethod]] = defaultdict(list)
    for method in parsed.values():
        targets[method.node.name.lower()].append(method)
    anchors: dict[int, set[str]] = defaultdict(set)
    for api_name in api_names:
        formal_sets = []
        for target in targets.get(api_name, []):
            for position, parameter in enumerate(_parameters(target.node)):
                if issue_terms & set(split_identifier(parameter)):
                    formal_sets.append((position, parameter))
        if not formal_sets:
            continue
        for caller in parsed.values():
            for call in ast.walk(caller.node):
                if not isinstance(call, ast.Call) or (_call_leaf(call) or "").lower() != api_name:
                    continue
                named = {keyword.arg for keyword in call.keywords if keyword.arg}
                for position, parameter in formal_sets:
                    # Positional arguments may satisfy the parameter; for a
                    # method call, ``self`` has already been excluded above.
                    if parameter not in named and len(call.args) <= position:
                        anchors[caller.index].add(f"omits issue-related parameter:{parameter} for {api_name}")
    return anchors


def _interface_paths(bundle, seeds: set[int], extra_callees: dict[int, set[int]], allowed: set[int]):
    """Traverse only receiver-type edges from explicitly named interfaces."""
    distance = {index: 0 for index in seeds}
    paths: dict[int, list[str]] = defaultdict(list)
    frontier = list(sorted(seeds))
    while frontier:
        source = frontier.pop(0)
        if distance[source] >= 2:
            continue
        for target in sorted(extra_callees.get(source, ())):
            if target not in allowed:
                continue
            next_distance = distance[source] + 1
            if next_distance < distance.get(target, 99):
                distance[target] = next_distance
                frontier.append(target)
            if next_distance == distance.get(target) and len(paths[target]) < 2:
                paths[target].append(
                    f"{bundle.methods[source].label} -> receiver-type call -> {bundle.methods[target].label}"
                )
    return distance, paths


def build_function_typegraph_v5(
    bundle,
    problem: str,
    statement,
    file_probabilities: dict[str, float],
    repository: Path,
    pool_size: int = 80,
    file_topk: int = 10,
    semantic_seeds=None,
    candidate_rank_mode: str = "sampling-order",
    candidate_pool_mode: str = "round-robin",
    include_signature_backfill: bool = True,
    include_missing_argument_anchors: bool = False,
    behavior_direct=None,
    include_module_implementations: bool = False,
    include_interprocedural_v1: bool = False,
):
    allowed = _file_top_indices(bundle, file_probabilities, file_topk)
    extra_callees, stats = build_type_aware_callees(bundle, repository, allowed)
    if include_interprocedural_v1:
        from swebench_interprocedural_graph_v1 import build_interprocedural_graph

        interprocedural = build_interprocedural_graph(bundle, repository, allowed)
        for edge in interprocedural.edges:
            # Each edge is already directional: caller->callee,
            # actual->formal, callee-return->consumer, child->base override,
            # base->implementation, or writer->reader.
            extra_callees.setdefault(edge.source, set()).add(edge.target)
        for key, value in interprocedural.statistics.items():
            stats[f"interprocedural_{key}"] = value
    direct = interface_call_anchors(
        bundle,
        problem,
        allowed,
        include_module_implementations=include_module_implementations,
    )
    # Issue-conditioned AST evidence is kept as a separate, auditable direct
    # lane.  The caller supplies only high-confidence roots or dispatch
    # interfaces; generic lexical matches remain in the signature lane.
    for index, reasons in (behavior_direct or {}).items():
        if index in allowed:
            direct[index].update(reasons)
    if include_missing_argument_anchors:
        for index, reasons in missing_argument_anchors(bundle, problem, repository, allowed).items():
            direct[index].update(reasons)
    result = build_function_responsibility_v4(
        bundle, problem, statement, file_probabilities,
        pool_size=pool_size, file_topk=file_topk,
        extra_callees=extra_callees, extra_direct=direct,
        semantic_seeds=semantic_seeds,
        include_signature_backfill=include_signature_backfill,
    )
    # Keep an explicit interface path as a separate candidate lane.  This is
    # intentionally not merged with generic keyword/exception expansion: a
    # concrete ``QuerySet.none()`` call and a generic ``filter`` token have
    # very different precision.
    distances, paths = _interface_paths(bundle, set(direct), extra_callees, allowed)
    file_rank = {
        name: rank for rank, (name, _) in enumerate(
            sorted(file_probabilities.items(), key=lambda item: (-item[1], item[0]))
        )
    }
    interface_order = sorted(
        distances,
        key=lambda index: (distances[index], file_rank.get(bundle.methods[index].file, 10_000), bundle.methods[index].file, bundle.methods[index].start),
    )
    if candidate_pool_mode == "round-robin":
        # The interface lane may consume at most half of the function budget;
        # within that budget, no reachable implementation is displaced by an
        # unrelated lexical candidate.
        interface_pool = interface_order[: max(1, pool_size // 2)]
        pool = list(interface_pool)
        seen = set(pool)
        for index in result.pool:
            if index not in seen:
                pool.append(index)
                seen.add(index)
            if len(pool) >= pool_size:
                break
    elif candidate_pool_mode == "causal-first":
        # Candidate inclusion must not discard a function already reached by
        # an explicit, call/data, or source-validated semantic path merely to
        # make room for lexical backfill.  This is an evidence-priority rule,
        # not a learned score or a per-project quota.
        interface_rank = {index: rank for rank, index in enumerate(interface_order, start=1)}
        responsibility_rank = result.channels["responsibility_rank"]
        signature_rank = result.channels["signature_rank"]
        direct = result.channels["direct_responsibility"]
        graph = result.channels["directed_graph"]
        semantic_anchor = result.channels["semantic_anchor"]
        semantic_graph = result.channels["semantic_graph"]

        def causal_key(index: int):
            if direct[index]:
                tier = 0
            elif index in interface_rank:
                tier = 1
            elif graph[index]:
                tier = 2
            elif semantic_anchor[index]:
                tier = 3
            else:
                tier = 4
            return (
                tier,
                responsibility_rank[index] or 999_999,
                interface_rank.get(index, 999_999),
                bundle.methods[index].file,
                bundle.methods[index].start,
            )

        causal = sorted(
            (
                index for index in allowed
                if direct[index] or graph[index] or semantic_anchor[index]
                or semantic_graph[index] or index in interface_rank
            ),
            key=causal_key,
        )
        pool = causal[:pool_size]
        seen = set(pool)
        # Lexical signature candidates are a recall fallback only after every
        # causally connected candidate that fits the budget has been retained.
        for index in sorted(allowed, key=lambda value: (signature_rank[value] or 999_999, bundle.methods[value].file, bundle.methods[value].start)):
            if index not in seen:
                pool.append(index)
                seen.add(index)
            if len(pool) >= pool_size:
                break
        interface_pool = [index for index in interface_order if index in seen]
    else:
        raise ValueError(f"Unknown candidate_pool_mode: {candidate_pool_mode}")
    if candidate_rank_mode == "responsibility-first":
        interface_rank = {index: rank for rank, index in enumerate(interface_pool, start=1)}
        responsibility_rank = result.channels["responsibility_rank"]
        signature_rank = result.channels["signature_rank"]

        def evidence_key(index: int):
            if index in interface_rank:
                return (0, interface_rank[index], 0, bundle.methods[index].file, bundle.methods[index].start)
            structural = responsibility_rank[index]
            if structural:
                return (1, structural, 0, bundle.methods[index].file, bundle.methods[index].start)
            return (2, signature_rank[index] or 999_999, 0, bundle.methods[index].file, bundle.methods[index].start)

        # Do not confuse the round-robin recall construction with the static
        # evidence order that later fusion consumes.
        pool.sort(key=evidence_key)
    elif candidate_rank_mode != "sampling-order":
        raise ValueError(f"Unknown candidate_rank_mode: {candidate_rank_mode}")
    result.pool = pool
    order = pool + [
        index for index, score in sorted(
            enumerate(result.static_scores), key=lambda item: -item[1]
        ) if score > 0 and index not in seen
    ]
    result.static_scores = [0.0] * len(bundle.methods)
    for rank, index in enumerate(order):
        result.static_scores[index] = (len(order) - rank) / max(1, len(order))
    for index in interface_pool:
        existing = result.evidence.get(index)
        origins = ["explicit interface path"]
        graph_paths = paths.get(index, [])
        if existing:
            existing.origins = list(dict.fromkeys([*origins, *existing.origins]))
            existing.graph_paths = list(dict.fromkeys([*graph_paths, *existing.graph_paths]))[:3]
        else:
            result.evidence[index] = MethodEvidence(
                origins=origins,
                graph_paths=graph_paths,
                file_probability=file_probabilities.get(bundle.methods[index].file, 0.0),
            )
    result.type_graph_stats = stats
    result.type_graph_stats["interface_path_candidates"] = len(interface_order)
    return result
