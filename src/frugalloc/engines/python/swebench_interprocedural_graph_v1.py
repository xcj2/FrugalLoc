#!/usr/bin/env python3
"""High-confidence typed interprocedural facts for Python candidates.

This module complements the V11 repository graph.  It deliberately avoids a
global name-only call fallback.  Every added edge records a concrete static
reason: a resolved receiver type, an inheritance override, an actual/formal
argument binding, a consumed return value, or an inherited field flow.
"""

from __future__ import annotations

import ast
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Iterable


@dataclass(frozen=True)
class InterproceduralEdge:
    source: int
    target: int
    kind: str
    confidence: float
    evidence: str


@dataclass
class ParsedFunction:
    index: int
    file: str
    node: ast.FunctionDef | ast.AsyncFunctionDef
    class_key: str | None
    module: str
    imports: dict[str, str]
    parents: dict[ast.AST, ast.AST] = field(default_factory=dict)


@dataclass
class InterproceduralGraph:
    edges: list[InterproceduralEdge]
    outgoing: dict[int, list[InterproceduralEdge]]
    incoming: dict[int, list[InterproceduralEdge]]
    statistics: dict[str, int]


def _module(file_name: str) -> str:
    parts = list(PurePosixPath(file_name).with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _dotted(node: ast.AST | None) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _dotted(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    if isinstance(node, ast.Subscript):
        return _dotted(node.value)
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return ""


def _arity(node: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[int, int | None]:
    positional = [*node.args.posonlyargs, *node.args.args]
    if positional and positional[0].arg in {"self", "cls"}:
        positional = positional[1:]
    required = len(positional) - len(node.args.defaults)
    maximum = None if node.args.vararg else len(positional)
    return required, maximum


def _compatible_override(
    child: ast.FunctionDef | ast.AsyncFunctionDef,
    parent: ast.FunctionDef | ast.AsyncFunctionDef,
) -> bool:
    child_min, child_max = _arity(child)
    parent_min, parent_max = _arity(parent)
    if child_max is not None and parent_min > child_max:
        return False
    if parent_max is not None and child_min > parent_max:
        return False
    return True


def _resolve_relative(file_name: str, level: int, imported: str | None) -> str:
    if level == 0:
        return imported or ""
    current = _module(file_name).split(".") if _module(file_name) else []
    if PurePosixPath(file_name).name != "__init__.py" and current:
        current.pop()
    current = current[: max(0, len(current) - max(0, level - 1))]
    if imported:
        current.extend(imported.split("."))
    return ".".join(current)


def _parse_files(bundle, repository: Path, allowed: set[int]):
    by_file_start: dict[tuple[str, int], int] = {}
    for index in allowed:
        method = bundle.methods[index]
        by_file_start[(method.file, int(method.start))] = index
    parsed: dict[int, ParsedFunction] = {}
    bases: dict[str, tuple[str, ...]] = {}
    class_imports: dict[str, dict[str, str]] = {}
    property_accessors: dict[tuple[str, str], tuple[str | None, str | None]] = {}

    for file_name in sorted({bundle.methods[index].file for index in allowed}):
        path = repository / file_name
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"), filename=file_name)
        except (OSError, SyntaxError, ValueError):
            continue
        imports: dict[str, str] = {}
        for top in tree.body:
            if isinstance(top, ast.Import):
                for alias in top.names:
                    imports[alias.asname or alias.name.split(".", 1)[0]] = alias.name
            elif isinstance(top, ast.ImportFrom):
                source = _resolve_relative(file_name, top.level, top.module)
                for alias in top.names:
                    if alias.name != "*":
                        imports[alias.asname or alias.name] = ".".join(
                            part for part in (source, alias.name) if part
                        )

        class Visitor(ast.NodeVisitor):
            def __init__(self) -> None:
                self.classes: list[str] = []

            def visit_ClassDef(self, node: ast.ClassDef) -> None:
                local = ".".join([*self.classes, node.name])
                key = f"{_module(file_name)}.{local}".strip(".")
                resolved: list[str] = []
                for item in node.bases:
                    raw = _dotted(item)
                    if not raw:
                        continue
                    head, *tail = raw.split(".")
                    if head in imports:
                        raw = ".".join([imports[head], *tail])
                    elif "." not in raw:
                        raw = f"{_module(file_name)}.{raw}".strip(".")
                    resolved.append(raw)
                bases[key] = tuple(resolved)
                class_imports[key] = imports
                # Support the classic ``name = property(getter, setter)``
                # spelling in addition to decorated properties.  These are
                # implicit Python calls and are absent from an ordinary call
                # graph even though their dispatch target is statically known.
                for statement in node.body:
                    if not isinstance(statement, (ast.Assign, ast.AnnAssign)):
                        continue
                    targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
                    value = statement.value
                    if (
                        len(targets) != 1
                        or not isinstance(targets[0], ast.Name)
                        or not isinstance(value, ast.Call)
                        or _dotted(value.func).rsplit(".", 1)[-1] not in {"property", "cached_property"}
                    ):
                        continue
                    getter = _dotted(value.args[0]).rsplit(".", 1)[-1] if value.args else None
                    setter = _dotted(value.args[1]).rsplit(".", 1)[-1] if len(value.args) > 1 else None
                    property_accessors[(key, targets[0].id)] = (getter or None, setter or None)
                self.classes.append(node.name)
                self.generic_visit(node)
                self.classes.pop()

            def _function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
                starts = [node.lineno, *(item.lineno for item in node.decorator_list)]
                index = next(
                    (by_file_start[(file_name, start)] for start in starts if (file_name, start) in by_file_start),
                    None,
                )
                if index is not None:
                    local_class = ".".join(self.classes)
                    class_key = f"{_module(file_name)}.{local_class}".strip(".") if local_class else None
                    parents = {child: parent for parent in ast.walk(node) for child in ast.iter_child_nodes(parent)}
                    parsed[index] = ParsedFunction(
                        index=index,
                        file=file_name,
                        node=node,
                        class_key=class_key,
                        module=_module(file_name),
                        imports=imports,
                        parents=parents,
                    )
                # Nested functions are separate candidates when available.
                self.generic_visit(node)

            visit_FunctionDef = _function
            visit_AsyncFunctionDef = _function

        Visitor().visit(tree)
    return parsed, bases, property_accessors


def _annotation_types(node: ast.AST | None, aliases: dict[str, str], known: set[str]) -> set[str]:
    if node is None:
        return set()
    result: set[str] = set()
    for item in ast.walk(node):
        if not isinstance(item, (ast.Name, ast.Attribute)):
            continue
        raw = _dotted(item)
        if not raw:
            continue
        head, *tail = raw.split(".")
        resolved = ".".join([aliases.get(head, head), *tail])
        matches = {key for key in known if key == resolved or key.endswith("." + resolved) or key.endswith("." + raw)}
        if len(matches) == 1:
            result.update(matches)
    return result


def build_interprocedural_graph(bundle, repository: Path, allowed: Iterable[int]) -> InterproceduralGraph:
    """Build conservative dynamic-dispatch, override, and method-flow edges."""
    allowed = set(allowed)
    parsed, bases, property_accessors = _parse_files(bundle, repository, allowed)
    # Keep intermediate mixins even when they define no candidate method.
    # Dropping an empty class such as MatrixCommon breaks the otherwise valid
    # MutableSparseMatrix -> MatrixBase -> MatrixCommon -> MatrixShaping chain.
    known_classes = set(bases) | {item.class_key for item in parsed.values() if item.class_key}
    methods_by_class_name: dict[tuple[str, str], set[int]] = defaultdict(set)
    module_functions: dict[tuple[str, str], set[int]] = defaultdict(set)
    class_nodes: dict[str, set[int]] = defaultdict(set)
    for index, item in parsed.items():
        if item.class_key:
            methods_by_class_name[(item.class_key, item.node.name)].add(index)
            class_nodes[item.class_key].add(index)
        else:
            module_functions[(item.module, item.node.name)].add(index)

    def ancestors(class_key: str) -> set[str]:
        result: set[str] = set()
        queue = deque(bases.get(class_key, ()))
        while queue:
            value = queue.popleft()
            matches = {key for key in known_classes if key == value or key.endswith("." + value)}
            if len(matches) != 1:
                continue
            resolved = next(iter(matches))
            if resolved in result:
                continue
            result.add(resolved)
            queue.extend(bases.get(resolved, ()))
        return result

    descendants: dict[str, set[str]] = defaultdict(set)
    for class_key in known_classes:
        for parent in ancestors(class_key):
            descendants[parent].add(class_key)

    edges: dict[tuple[int, int, str, str], InterproceduralEdge] = {}

    def add(source: int, target: int, kind: str, confidence: float, evidence: str) -> None:
        if source == target or source not in allowed or target not in allowed:
            return
        key = (source, target, kind, evidence)
        current = edges.get(key)
        if current is None or confidence > current.confidence:
            edges[key] = InterproceduralEdge(source, target, kind, confidence, evidence)

    # Module-qualified inheritance plus arity compatibility replaces the old
    # short-class-name-only approximation for these candidates.
    for child_class in known_classes:
        for parent_class in ancestors(child_class):
            parent_names = {
                name for (owner, name) in methods_by_class_name if owner == parent_class
            }
            for name in parent_names:
                for child in methods_by_class_name.get((child_class, name), ()):
                    for parent in methods_by_class_name.get((parent_class, name), ()):
                        if _compatible_override(parsed[child].node, parsed[parent].node):
                            add(child, parent, "overrides", 0.98, f"{child_class} overrides {parent_class}.{name}")
                            add(parent, child, "overridden_by", 0.92, f"{parent_class}.{name} implemented by {child_class}")

    parameter_types: dict[tuple[int, str], set[str]] = defaultdict(set)
    return_types: dict[int, set[str]] = defaultdict(set)
    field_types: dict[tuple[str, str], set[str]] = defaultdict(set)
    for index, item in parsed.items():
        arguments = [*item.node.args.posonlyargs, *item.node.args.args, *item.node.args.kwonlyargs]
        for argument in arguments:
            parameter_types[(index, argument.arg)].update(
                _annotation_types(argument.annotation, item.imports, known_classes)
            )
        return_types[index].update(_annotation_types(item.node.returns, item.imports, known_classes))

    resolved_calls: dict[tuple[int, ast.Call], set[int]] = defaultdict(set)

    def class_from_name(name: str, item: ParsedFunction) -> set[str]:
        if not name:
            return set()
        head, *tail = name.split(".")
        resolved = ".".join([item.imports.get(head, head), *tail])
        matches = {
            key for key in known_classes
            if key == resolved or key.endswith("." + resolved) or key.endswith("." + name)
        }
        # Python packages commonly re-export a class from a submodule, e.g.
        # ``from django.db.models import sql`` followed by ``sql.Query(...)``
        # while the definition lives in ``django.db.models.sql.query.Query``.
        # Resolve that form only when the package prefix and class leaf select
        # one unique class; ambiguity still produces no edge.
        if not matches and "." in resolved:
            package, leaf = resolved.rsplit(".", 1)
            matches = {
                key
                for key in known_classes
                if key.rsplit(".", 1)[-1] == leaf
                and key.rsplit(".", 1)[0].startswith(package + ".")
            }
        return matches if len(matches) == 1 else set()

    def target_methods(classes: set[str], name: str) -> set[int]:
        targets: set[int] = set()
        for class_key in classes:
            owners = [class_key, *ancestors(class_key)]
            for owner in owners:
                found = methods_by_class_name.get((owner, name), set())
                if found:
                    targets.update(found)
                    break
        return targets

    def infer_expr(node: ast.AST, item: ParsedFunction, env: dict[str, set[str]]) -> set[str]:
        if isinstance(node, ast.Name):
            if node.id in {"self", "cls"} and item.class_key:
                return {item.class_key}
            return set(env.get(node.id, ())) | class_from_name(node.id, item)
        if isinstance(node, ast.Attribute):
            receiver = infer_expr(node.value, item, env)
            result: set[str] = set()
            for owner in receiver:
                result.update(field_types.get((owner, node.attr), ()))
                for getter in target_methods({owner}, node.attr):
                    if any(_dotted(dec).endswith("property") for dec in parsed[getter].node.decorator_list):
                        result.update(return_types.get(getter, ()))
            return result
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "type" and node.args:
                inferred = infer_expr(node.args[0], item, env)
                if inferred:
                    return inferred
                # In a base-class classmethod such as Matrix.hstack,
                # ``type(args[0])`` is a runtime subclass of the owner.
                if item.class_key:
                    return {item.class_key, *descendants.get(item.class_key, set())}
            # ``self.__class__(...)`` and ``cls(...)`` are common clone/factory
            # idioms.  Treat the constructed value as the receiver's current
            # class so that the type can continue through helper returns and
            # later attribute calls (for example
            # ``clone = self._chain(); clone.query.set_empty()``).  This is a
            # concrete Python language fact, not a short-name fallback.
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "__class__"
            ):
                receiver = infer_expr(node.func.value, item, env)
                if receiver:
                    return receiver
            if isinstance(node.func, ast.Name) and node.func.id == "cls":
                receiver = infer_expr(node.func, item, env)
                if receiver:
                    return receiver
            constructor = class_from_name(_dotted(node.func), item)
            if constructor:
                return constructor
            return set().union(*(return_types.get(target, set()) for target in resolved_calls.get((item.index, node), ())))
        if isinstance(node, (ast.BoolOp, ast.Tuple, ast.List, ast.Set)):
            values = node.values if hasattr(node, "values") else node.elts
            return set().union(*(infer_expr(value, item, env) for value in values))
        if isinstance(node, ast.IfExp):
            return infer_expr(node.body, item, env) | infer_expr(node.orelse, item, env)
        return set()

    def resolve_call(call: ast.Call, item: ParsedFunction, env: dict[str, set[str]]) -> set[int]:
        func = call.func
        constructor_classes = class_from_name(_dotted(func), item)
        if isinstance(func, ast.Name) and func.id == "cls":
            constructor_classes.update(infer_expr(func, item, env))
        elif isinstance(func, ast.Attribute) and func.attr == "__class__":
            constructor_classes.update(infer_expr(func.value, item, env))
        if constructor_classes:
            constructors = target_methods(constructor_classes, "__init__")
            constructors.update(target_methods(constructor_classes, "__new__"))
            if constructors:
                return constructors
        if isinstance(func, ast.Name):
            imported = item.imports.get(func.id)
            if imported:
                module, _, name = imported.rpartition(".")
                targets = module_functions.get((module, name), set())
                return set(targets) if len(targets) == 1 else set()
            targets = module_functions.get((item.module, func.id), set())
            return set(targets) if len(targets) == 1 else set()
        if not isinstance(func, ast.Attribute):
            return set()
        # Constant getattr(obj, "method")() is dynamic syntax but statically resolvable.
        if isinstance(func.value, ast.Call) and isinstance(func.value.func, ast.Name) and func.value.func.id == "getattr":
            args = func.value.args
            if len(args) >= 2 and isinstance(args[1], ast.Constant) and isinstance(args[1].value, str):
                return target_methods(infer_expr(args[0], item, env), args[1].value)
        if isinstance(func.value, ast.Call) and isinstance(func.value.func, ast.Name) and func.value.func.id == "super":
            return target_methods(ancestors(item.class_key), func.attr) if item.class_key else set()
        return target_methods(infer_expr(func.value, item, env), func.attr)

    # Receiver and return types are propagated through actual/formal bindings.
    # Five rounds are enough for the short API->helper chains in the Top10 files.
    for _ in range(5):
        changed = False
        for index, item in parsed.items():
            env: dict[str, set[str]] = defaultdict(set)
            for argument in [*item.node.args.posonlyargs, *item.node.args.args, *item.node.args.kwonlyargs]:
                env[argument.arg].update(parameter_types[(index, argument.arg)])
            if item.class_key:
                env["self"].add(item.class_key)
                env["cls"].add(item.class_key)
            for node in ast.walk(item.node):
                if isinstance(node, (ast.Assign, ast.AnnAssign)):
                    value = node.value
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    if value is None:
                        continue
                    types = infer_expr(value, item, env)
                    for target in targets:
                        if isinstance(target, ast.Name):
                            before = len(env[target.id]); env[target.id].update(types)
                            changed |= len(env[target.id]) != before
                        elif isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) and target.value.id == "self" and item.class_key:
                            key = (item.class_key, target.attr)
                            before = len(field_types[key]); field_types[key].update(types)
                            changed |= len(field_types[key]) != before
                elif isinstance(node, ast.Call):
                    targets = resolve_call(node, item, env)
                    before = len(resolved_calls[(index, node)])
                    resolved_calls[(index, node)].update(targets)
                    changed |= len(resolved_calls[(index, node)]) != before
                    for target in targets:
                        target_node = parsed[target].node
                        formals = [*target_node.args.posonlyargs, *target_node.args.args]
                        if formals and formals[0].arg in {"self", "cls"}:
                            formals = formals[1:]
                        for position, actual in enumerate(node.args[: len(formals)]):
                            types = infer_expr(actual, item, env)
                            key = (target, formals[position].arg)
                            old = len(parameter_types[key]); parameter_types[key].update(types)
                            changed |= len(parameter_types[key]) != old
                        by_keyword = {arg.arg: arg for arg in [*target_node.args.args, *target_node.args.kwonlyargs]}
                        for keyword in node.keywords:
                            if keyword.arg in by_keyword:
                                key = (target, keyword.arg)
                                old = len(parameter_types[key]); parameter_types[key].update(infer_expr(keyword.value, item, env))
                                changed |= len(parameter_types[key]) != old
                elif isinstance(node, ast.Return) and node.value is not None:
                    types = infer_expr(node.value, item, env)
                    old = len(return_types[index]); return_types[index].update(types)
                    changed |= len(return_types[index]) != old
        if not changed:
            break

    for (caller, call), targets in resolved_calls.items():
        item = parsed[caller]
        parent = item.parents.get(call)
        consumed = isinstance(parent, (ast.Assign, ast.AnnAssign, ast.Return, ast.If, ast.While, ast.Call, ast.Compare, ast.BinOp, ast.BoolOp))
        for target in targets:
            call_text = f"{item.node.name} -> {parsed[target].node.name}"
            add(caller, target, "typed_call", 0.94, call_text)
            if call.args or call.keywords:
                target_node = parsed[target].node
                formals = [*target_node.args.posonlyargs, *target_node.args.args]
                if formals and formals[0].arg in {"self", "cls"}:
                    formals = formals[1:]
                bindings: list[str] = []
                for position, actual in enumerate(call.args[: len(formals)]):
                    actual_name = _dotted(actual)
                    if actual_name:
                        bindings.append(f"{actual_name} -> {formals[position].arg}")
                for keyword in call.keywords:
                    if keyword.arg:
                        actual_name = _dotted(keyword.value)
                        bindings.append(f"{actual_name or keyword.arg} -> {keyword.arg}")
                detail = "; ".join(bindings) if bindings else "unnamed actuals"
                add(
                    caller,
                    target,
                    "argument_flow",
                    0.88,
                    f"actual/formal {detail}: {call_text}",
                )
            if consumed:
                destinations: list[str] = []
                if isinstance(parent, ast.Assign):
                    destinations.extend(filter(None, (_dotted(value) for value in parent.targets)))
                elif isinstance(parent, ast.AnnAssign):
                    destination = _dotted(parent.target)
                    if destination:
                        destinations.append(destination)
                elif isinstance(parent, ast.Return):
                    destinations.append("caller return")
                elif isinstance(parent, (ast.If, ast.While, ast.Compare, ast.BoolOp)):
                    destinations.append("caller condition")
                detail = ", ".join(destinations) if destinations else "caller expression"
                add(
                    target,
                    caller,
                    "return_flow",
                    0.82,
                    f"return -> {detail}: {call_text}",
                )

    # Attribute syntax can invoke a property getter or setter without an
    # explicit Call node. Resolve only statically typed receivers and declared
    # property accessors; ordinary attribute reads/writes do not become edges.
    for index, item in parsed.items():
        env: dict[str, set[str]] = defaultdict(set)
        for argument in [*item.node.args.posonlyargs, *item.node.args.args, *item.node.args.kwonlyargs]:
            env[argument.arg].update(parameter_types[(index, argument.arg)])
        if item.class_key:
            env["self"].add(item.class_key)
            env["cls"].add(item.class_key)
        for node in ast.walk(item.node):
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                types = infer_expr(node.value, item, env)
                for target in targets:
                    if isinstance(target, ast.Name):
                        env[target.id].update(types)
            if not isinstance(node, ast.Attribute):
                continue
            parent = item.parents.get(node)
            is_write = isinstance(parent, (ast.Assign, ast.AnnAssign, ast.AugAssign)) and (
                getattr(parent, "target", None) is node or node in getattr(parent, "targets", ())
            )
            receiver_classes = infer_expr(node.value, item, env)
            for owner in receiver_classes:
                owners = [owner, *ancestors(owner)]
                targets: set[int] = set()
                for candidate_owner in owners:
                    getter, setter = property_accessors.get((candidate_owner, node.attr), (None, None))
                    accessor = setter if is_write else getter
                    if accessor:
                        targets.update(methods_by_class_name.get((candidate_owner, accessor), ()))
                    for candidate in methods_by_class_name.get((candidate_owner, node.attr), ()):
                        decorators = {_dotted(value) for value in parsed[candidate].node.decorator_list}
                        if is_write and any(value.endswith(".setter") for value in decorators):
                            targets.add(candidate)
                        elif not is_write and any(value.rsplit(".", 1)[-1] in {"property", "cached_property"} for value in decorators):
                            targets.add(candidate)
                for target in targets:
                    kind = "property_set" if is_write else "property_get"
                    add(index, target, kind, 0.98, f"{kind} {node.attr}: {item.node.name} -> {parsed[target].node.name}")

    # Higher-order calls such as ``reduce(kls.row_join, args)`` pass a bound
    # method as data rather than invoking it syntactically.  Resolve the
    # callable reference with the same receiver-type facts.
    for index, item in parsed.items():
        env: dict[str, set[str]] = defaultdict(set)
        for argument in [*item.node.args.posonlyargs, *item.node.args.args, *item.node.args.kwonlyargs]:
            env[argument.arg].update(parameter_types[(index, argument.arg)])
        if item.class_key:
            env["self"].add(item.class_key); env["cls"].add(item.class_key)
        for node in ast.walk(item.node):
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                types = infer_expr(node.value, item, env)
                for target in targets:
                    if isinstance(target, ast.Name):
                        env[target.id].update(types)
            if not isinstance(node, ast.Attribute):
                continue
            parent = item.parents.get(node)
            if isinstance(parent, ast.Call) and parent.func is node:
                continue
            if not isinstance(parent, (ast.Call, ast.Return, ast.Assign, ast.AnnAssign, ast.List, ast.Tuple, ast.Dict)):
                continue
            targets = target_methods(infer_expr(node.value, item, env), node.attr)
            for target in targets:
                add(index, target, "callable_flow", 0.90, f"passes callable {node.attr}")

    # A returned nested function is also a concrete cross-function flow.  The
    # repository extractor represents both definitions as method candidates.
    by_file_name: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index, item in parsed.items():
        by_file_name[(item.file, item.node.name)].append(index)
    for outer_index, outer in parsed.items():
        outer_start = int(bundle.methods[outer_index].start)
        outer_end = int(bundle.methods[outer_index].end)
        returned = {
            node.value.id for node in ast.walk(outer.node)
            if isinstance(node, ast.Return) and isinstance(node.value, ast.Name)
        }
        for name in returned:
            nested = [
                index for index in by_file_name.get((outer.file, name), ())
                if outer_start < int(bundle.methods[index].start) <= int(bundle.methods[index].end) <= outer_end
            ]
            if len(nested) == 1:
                add(outer_index, nested[0], "callable_flow", 0.98, f"returns nested callable {name}")

    # Field flow includes inherited access: an override may write a base field
    # that a base or sibling method reads.  Direction remains writer -> reader.
    reads: dict[tuple[str, str], set[int]] = defaultdict(set)
    writes: dict[tuple[str, str], set[int]] = defaultdict(set)
    for index, item in parsed.items():
        if not item.class_key:
            continue
        owners = {item.class_key, *ancestors(item.class_key)}
        for node in ast.walk(item.node):
            if not isinstance(node, ast.Attribute) or not isinstance(node.value, ast.Name) or node.value.id not in {"self", "cls"}:
                continue
            parent = item.parents.get(node)
            is_write = isinstance(parent, (ast.Assign, ast.AnnAssign, ast.AugAssign)) and (
                getattr(parent, "target", None) is node or node in getattr(parent, "targets", ())
            )
            for owner in owners:
                (writes if is_write else reads)[(owner, node.attr)].add(index)
    for key, writers in writes.items():
        readers = reads.get(key, set())
        if len(writers) + len(readers) > 40:
            continue
        for writer in writers:
            for reader in readers:
                add(writer, reader, "field_flow", 0.86, f"writes {key[1]} -> reads {key[1]}")

    values = sorted(edges.values(), key=lambda edge: (edge.source, edge.target, edge.kind, edge.evidence))
    outgoing: dict[int, list[InterproceduralEdge]] = defaultdict(list)
    incoming: dict[int, list[InterproceduralEdge]] = defaultdict(list)
    counts: dict[str, int] = defaultdict(int)
    for edge in values:
        outgoing[edge.source].append(edge)
        incoming[edge.target].append(edge)
        counts[edge.kind] += 1
    counts["parsed_methods"] = len(parsed)
    counts["total_edges"] = len(values)
    return InterproceduralGraph(values, dict(outgoing), dict(incoming), dict(counts))


EDGE_DECAY = {
    "typed_call": (0.90, 0.32),
    "argument_flow": (0.82, 0.24),
    "return_flow": (0.76, 0.30),
    "overrides": (0.78, 0.62),
    "overridden_by": (0.72, 0.62),
    "field_flow": (0.72, 0.26),
    "callable_flow": (0.86, 0.28),
    "property_get": (0.90, 0.30),
    "property_set": (0.94, 0.24),
}


def propagate_anchor_scores(
    graph: InterproceduralGraph,
    seeds: dict[int, float],
    max_hops: int = 2,
) -> tuple[dict[int, float], dict[int, list[str]]]:
    """Propagate explicit/semantic anchors with edge direction preserved."""
    scores = dict(seeds)
    paths: dict[int, list[str]] = {index: ["issue anchor"] for index in seeds}
    frontier = [(index, value, 0) for index, value in seeds.items()]
    while frontier:
        source, source_score, hops = frontier.pop(0)
        if hops >= max_hops:
            continue
        neighbors: list[tuple[InterproceduralEdge, bool]] = [
            (edge, True) for edge in graph.outgoing.get(source, ())
        ] + [(edge, False) for edge in graph.incoming.get(source, ())]
        for edge, forward in neighbors:
            target = edge.target if forward else edge.source
            forward_decay, reverse_decay = EDGE_DECAY.get(edge.kind, (0.5, 0.2))
            value = source_score * edge.confidence * (forward_decay if forward else reverse_decay)
            value *= 0.72 ** hops
            if value <= scores.get(target, 0.0) + 1e-12:
                continue
            scores[target] = value
            direction = "->" if forward else "<-"
            paths[target] = [*(paths.get(source, [])[-1:]), f"{edge.kind} {direction} {edge.evidence}"]
            frontier.append((target, value, hops + 1))
    return scores, paths


def semantic_neighbor_support(
    graph: InterproceduralGraph,
    semantic_scores: dict[int, float],
    max_hops: int = 2,
) -> tuple[dict[int, float], dict[int, list[str]]]:
    """Diffuse Issue relevance through typed edges without self-reinforcement.

    The returned value is evidence received from another function.  A
    function's own lexical/semantic score is deliberately excluded because it
    already participates in the base rank.
    """
    messages = {index: max(0.0, float(value)) for index, value in semantic_scores.items()}
    support: dict[int, float] = defaultdict(float)
    paths: dict[int, list[str]] = {}
    for hop in range(max_hops):
        next_messages: dict[int, float] = defaultdict(float)
        for source, source_score in messages.items():
            if source_score <= 0.0:
                continue
            neighbors: list[tuple[InterproceduralEdge, bool]] = [
                (edge, True) for edge in graph.outgoing.get(source, ())
            ] + [(edge, False) for edge in graph.incoming.get(source, ())]
            for edge, forward in neighbors:
                target = edge.target if forward else edge.source
                forward_decay, reverse_decay = EDGE_DECAY.get(edge.kind, (0.5, 0.2))
                value = source_score * edge.confidence * (forward_decay if forward else reverse_decay)
                if hop:
                    value *= 0.72
                if value <= next_messages.get(target, 0.0):
                    continue
                next_messages[target] = value
                direction = "->" if forward else "<-"
                paths[target] = [f"semantic neighbor {source}", f"{edge.kind} {direction} {edge.evidence}"]
        for target, value in next_messages.items():
            support[target] = max(support[target], value)
        messages = dict(next_messages)
    return dict(support), paths
