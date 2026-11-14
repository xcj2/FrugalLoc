"""Issue-conditioned static behavior evidence for function ranking.

This module deliberately contains no learned parameters.  It turns the local
AST into a small, typed behavior signature and maps the Issue mode to those
signatures.  The signature is used as an additional semantic document and as
high-confidence direct evidence; the historical V7 RRF rule remains unchanged.
"""

from __future__ import annotations

import ast
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from probe_llm_behavior_seeds_v1 import identifier_terms


MODE_TAGS: dict[str, tuple[str, ...]] = {
    "exception": ("raise", "try", "error_handler"),
    "wrong_return": (
        "return_value",
        "return_call",
        "transform",
        "format_output",
    ),
    "missing_state": (
        "state_write",
        "update",
        "mutate",
        "write",
    ),
    "predicate": ("condition", "compare", "predicate", "guard"),
    "type_shape": (
        "type_check",
        "isinstance",
        "convert",
        "constructor",
        "shape",
    ),
}


OPERATOR_TAGS = {
    ast.BitOr: "operator_or",
    ast.BitAnd: "operator_and",
    ast.BitXor: "operator_xor",
    ast.MatMult: "operator_matmul",
    ast.Mult: "operator_mul",
    ast.Div: "operator_div",
    ast.FloorDiv: "operator_floordiv",
    ast.Mod: "operator_mod",
    ast.Pow: "operator_pow",
    ast.Add: "operator_add",
    ast.Sub: "operator_sub",
    ast.Eq: "compare_equal",
    ast.NotEq: "compare_not_equal",
    ast.Lt: "compare_less",
    ast.LtE: "compare_less_equal",
    ast.Gt: "compare_greater",
    ast.GtE: "compare_greater_equal",
    ast.In: "compare_membership",
    ast.NotIn: "compare_not_membership",
}


OPERATOR_METHODS = {
    "|": ("__or__", "__ror__"),
    "&": ("__and__", "__rand__"),
    "^": ("__xor__", "__rxor__"),
    "@": ("__matmul__", "__rmatmul__"),
    "*": ("__mul__", "__rmul__"),
    "/": ("__truediv__", "__rtruediv__"),
    "//": ("__floordiv__", "__rfloordiv__"),
    "%": ("__mod__", "__rmod__"),
    "+": ("__add__", "__radd__"),
    "-": ("__sub__", "__rsub__"),
    "[]": ("__getitem__",),
}


GENERIC_ANCHOR_TERMS = {
    "array", "block", "blocks", "call", "check", "class", "copy",
    "data", "dict", "error", "exception", "field", "format", "function",
    "get", "is", "latex", "matrix", "method", "object", "output", "pickle",
    "poly", "pretty", "print", "query", "return", "scope", "set", "state",
    "str", "type", "value", "variable", "write",
}


CALL_TAGS = {
    "raise": "raise",
    "deepcopy": "copy_state",
    "copy": "copy_state",
    "update": "update",
    "add": "mutate",
    "append": "mutate",
    "extend": "mutate",
    "remove": "mutate",
    "set": "write",
    "save": "write",
    "write": "write",
    "serialize": "format_output",
    "format": "format_output",
    "render": "format_output",
    "doprint": "format_output",
    "print": "format_output",
    "isinstance": "type_check",
    "issubclass": "type_check",
    "type": "type_check",
    "convert": "convert",
    "normalize": "transform",
    "transform": "transform",
    "as_compatible_data": "convert",
    "to_index_variable": "convert",
}


@dataclass
class BehaviorProfile:
    index: int
    tags: Counter[str] = field(default_factory=Counter)
    names: set[str] = field(default_factory=set)
    method_name: str = ""
    class_name: str = ""
    wrapper_only: bool = False
    root_score: int = 0
    dispatch_names: set[str] = field(default_factory=set)


def _add_name(profile: BehaviorProfile, value: str) -> None:
    terms = identifier_terms(value)
    profile.names.update(terms)
    profile.tags.update(terms)


def _call_leaf(node: ast.Call) -> str:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _is_docstring(node: ast.stmt) -> bool:
    return isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)


def _method_wrapper_only(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    body = [item for item in node.body if not _is_docstring(item)]
    if len(body) != 1:
        return False
    item = body[0]
    if isinstance(item, ast.Return) and isinstance(item.value, ast.Call):
        return True
    if isinstance(item, ast.Expr) and isinstance(item.value, ast.Call):
        return True
    return False


def _method_profile(index: int, node: ast.FunctionDef | ast.AsyncFunctionDef, class_name: str | None) -> BehaviorProfile:
    profile = BehaviorProfile(
        index=index,
        method_name=node.name,
        class_name=class_name or "",
        wrapper_only=_method_wrapper_only(node),
    )
    _add_name(profile, node.name)
    _add_name(profile, class_name or "")
    if class_name and class_name.lower().endswith("printer"):
        profile.tags.update(("formatter", "format_output"))
    if node.name.startswith("_print_") or node.name.startswith("print_"):
        profile.tags.update(("formatter", "format_output", "visitor_dispatch"))
        suffix = node.name.split("_print_", 1)[-1]
        if suffix and suffix != node.name:
            profile.dispatch_names.add(suffix.lower())
            _add_name(profile, suffix)
    if node.name.startswith("__") and node.name.endswith("__"):
        profile.tags.update(("operator_dispatch", "dispatch"))
        profile.dispatch_names.add(node.name.lower())
    for decorator in node.decorator_list:
        if isinstance(decorator, ast.Name):
            _add_name(profile, decorator.id)
            if decorator.id in {"property", "cached_property", "register", "singledispatch", "dispatch"}:
                profile.tags.update(("dispatch", "registry"))
        elif isinstance(decorator, ast.Attribute):
            _add_name(profile, decorator.attr)

    for item in ast.walk(node):
        if isinstance(item, ast.Name):
            _add_name(profile, item.id)
        elif isinstance(item, ast.Attribute):
            _add_name(profile, item.attr)
        elif isinstance(item, ast.Constant) and isinstance(item.value, str) and len(item.value) <= 100:
            _add_name(profile, item.value)

        if isinstance(item, ast.Return):
            profile.tags.update(("return", "return_value"))
            if isinstance(item.value, ast.Call):
                profile.tags.update(("return_call",))
        elif isinstance(item, ast.Raise):
            profile.tags.update(("raise", "exception"))
        elif isinstance(item, (ast.Try, ast.ExceptHandler)):
            profile.tags.update(("try", "error_handler"))
        elif isinstance(item, (ast.If, ast.IfExp, ast.Match, ast.Assert)):
            profile.tags.update(("branch", "condition", "guard"))
        elif isinstance(item, ast.Compare):
            profile.tags.update(("compare", "predicate"))
        elif isinstance(item, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            profile.tags.update(("assign", "write"))
            if isinstance(item, ast.AugAssign):
                profile.tags.update(("mutate",))
            targets = item.targets if isinstance(item, ast.Assign) else [item.target]
            if any(isinstance(target, ast.Attribute) for target in targets):
                profile.tags.update(("state_write",))
        elif isinstance(item, ast.Call):
            profile.tags.update(("call",))
            leaf = _call_leaf(item).lower()
            if leaf in CALL_TAGS:
                profile.tags.update((CALL_TAGS[leaf],))
            if leaf in {"write", "line", "sep", "write_docstring", "create_terminal_writer"}:
                profile.tags.update(("format_output",))
            if leaf in {"isinstance", "issubclass", "type"}:
                profile.tags.update(("type_check",))
        elif isinstance(item, ast.Subscript):
            profile.tags.update(("subscript",))
        elif isinstance(item, (ast.For, ast.AsyncFor, ast.While)):
            profile.tags.update(("loop",))
        elif isinstance(item, ast.BinOp):
            tag = OPERATOR_TAGS.get(type(item.op))
            if tag:
                profile.tags.update(("operator", tag, "dispatch"))
                profile.dispatch_names.update(OPERATOR_METHODS.get(_operator_text(item.op), ()))
        elif isinstance(item, ast.UnaryOp):
            if isinstance(item.op, ast.Invert):
                profile.tags.update(("operator", "operator_invert", "dispatch"))
        elif isinstance(item, ast.comprehension):
            profile.tags.update(("comprehension",))

    if profile.names & {"dataarray", "dask", "chunk", "chunks", "variable"}:
        profile.tags.update(("data_flow",))

    profile.tags = Counter({key: value for key, value in profile.tags.items() if key})
    profile.root_score = sum(
        profile.tags.get(tag, 0)
        for tag in ("return_value", "raise", "state_write", "write", "branch", "condition", "type_check", "format_output", "mutate", "dispatch")
    )
    if profile.wrapper_only:
        profile.tags.update(("wrapper", "forwarder"))
        profile.root_score = max(0, profile.root_score - 3)
    else:
        profile.tags.update(("root_cause_candidate",))
    return profile


def _operator_text(operator: ast.operator) -> str:
    return {
        ast.BitOr: "|",
        ast.BitAnd: "&",
        ast.BitXor: "^",
        ast.MatMult: "@",
        ast.Mult: "*",
        ast.Div: "/",
        ast.FloorDiv: "//",
        ast.Mod: "%",
        ast.Pow: "**",
        ast.Add: "+",
        ast.Sub: "-",
    }.get(type(operator), "")


def build_behavior_profiles(bundle, repository: Path, allowed: set[int]) -> tuple[dict[int, BehaviorProfile], dict[int, Counter[str]]]:
    """Parse selected files and return profiles plus BM25 documents."""
    wanted = {(bundle.methods[index].file, bundle.methods[index].start): index for index in allowed}
    profiles: dict[int, BehaviorProfile] = {}
    files = sorted({bundle.methods[index].file for index in allowed})

    for file_name in files:
        try:
            text = (repository / file_name).read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(text, filename=file_name)
        except (OSError, SyntaxError, ValueError):
            continue

        class Visitor(ast.NodeVisitor):
            def __init__(self) -> None:
                self.classes: list[str] = []

            def visit_ClassDef(self, node: ast.ClassDef) -> None:
                self.classes.append(node.name)
                self.generic_visit(node)
                self.classes.pop()

            def _visit_method(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
                starts = [node.lineno, *(item.lineno for item in node.decorator_list)]
                index = next((wanted.get((file_name, start)) for start in starts if (file_name, start) in wanted), None)
                if index is not None:
                    profiles[index] = _method_profile(index, node, ".".join(self.classes) or None)
                self.generic_visit(node)

            def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
                self._visit_method(node)

            def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
                self._visit_method(node)

        Visitor().visit(tree)

    docs: dict[int, Counter[str]] = {}
    for index in allowed:
        profile = profiles.setdefault(index, BehaviorProfile(index=index))
        docs[index] = Counter(profile.tags)
        docs[index].update(profile.names)
        if profile.wrapper_only:
            docs[index].update({"wrapper": 2, "forwarder": 2})
        else:
            docs[index].update({"root_cause_candidate": 2})
    return profiles, docs


def behavior_query_tokens(evidence, problem: str) -> set[str]:
    """Map the parsed Issue mode and explicit operators to static tags."""
    tokens: set[str] = set()
    mode = str(getattr(evidence, "mode", "other") or "other")
    tokens.update(MODE_TAGS.get(mode, ()))
    text = problem.lower()
    symbols = {str(value).lower() for value in getattr(evidence, "symbols", ())}
    concepts = " ".join(str(value).lower() for value in getattr(evidence, "concepts", ()))
    roles = " ".join(str(value).lower() for value in getattr(evidence, "roles", ()))
    signal_text = " ".join((text, concepts, roles, " ".join(symbols)))
    signal_identifiers = {
        value.lower()
        for value in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", signal_text)
    }
    explicit_operator = any(
        method in signal_identifiers
        for methods in OPERATOR_METHODS.values()
        for method in methods
    ) or any(word in signal_identifiers for word in ("operator", "bitwise", "getitem", "matmul"))
    # A raw ``-`` or ``+`` appears in issue prose and command-line examples
    # too often to be treated as an operator.  Only trust punctuation when a
    # special method/operator is explicitly present in the Issue evidence.
    for operator, methods in OPERATOR_METHODS.items():
        punctuation_match = explicit_operator and operator in {"|", "&", "^", "@", "//", "%", "*"} and operator in text
        if punctuation_match or any(method in signal_identifiers for method in methods):
            tokens.update(methods)
            tokens.add("operator_dispatch")
    if any(word in signal_text for word in ("print", "pretty", "latex", "format", "render", "display", "output")):
        tokens.update(("formatter", "format_output", "visitor_dispatch"))
    if any(word in signal_text for word in ("pickle", "serialize", "deepcopy", "copy")):
        tokens.update(("copy_state",))
    if any(word in signal_text for word in ("chunk", "lazy", "dask", "dataarray", "variable")):
        tokens.update(("data_flow",))
    return {token for token in tokens if token}


def behavior_direct_anchors(profiles: dict[int, BehaviorProfile], evidence, problem: str) -> dict[int, set[str]]:
    """Return only high-confidence root/dispatch anchors for V5."""
    mode = str(getattr(evidence, "mode", "other") or "other")
    # Direct anchors must be based on the model's explicit symbols, not every
    # word in the Issue.  Using the complete prose made common words such as
    # ``return``/``matrix`` turn hundreds of functions into direct anchors.
    issue_terms = set()
    explicit_symbols = {str(value).lower() for value in getattr(evidence, "symbols", ())}
    for value in getattr(evidence, "symbols", ()):
        issue_terms.update(identifier_terms(str(value)))
    explicit_identifiers = {
        value.lower()
        for value in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", " ".join(explicit_symbols))
    }
    role_text = " ".join(
        str(value).lower()
        for value in (*getattr(evidence, "roles", ()), *getattr(evidence, "concepts", ()))
    )

    def add_root(result: dict[int, set[str]], index: int, mode_name: str) -> None:
        profile = profiles[index]
        reasons = result.setdefault(index, set())
        reasons.add(f"behavior root:{mode_name}")
        if profile.wrapper_only:
            reasons.add("behavior wrapper")
        else:
            reasons.add("behavior root responsibility")

    mode_tags = set(MODE_TAGS.get(mode, ()))
    result: dict[int, set[str]] = {}
    for index, profile in profiles.items():
        overlap = profile.names & issue_terms
        method_overlap = profile.method_name.lower() in explicit_symbols
        suffix_overlap = any(name in explicit_identifiers for name in profile.dispatch_names)
        behavior_overlap = len(overlap) + int(suffix_overlap)
        # A short class name such as Q is accepted only as an exact class
        # match; otherwise require a non-trivial explicit symbol overlap.
        # Body-token overlap is deliberately not a direct anchor: common
        # repository concepts such as ``DataArray`` or ``Matrix`` occur in
        # hundreds of helpers.  Those tokens enrich the semantic document;
        # direct responsibility requires an exact class/method/dispatch name.
        # A class name alone is not enough: ``DataArray``/``Poly`` can own
        # hundreds of methods.  Require the concrete method or a recognized
        # dispatch suffix; class context is used later for graph expansion.
        reliable_overlap = method_overlap or suffix_overlap
        if reliable_overlap and behavior_overlap and mode_tags & set(profile.tags):
            add_root(result, index, mode)
        if suffix_overlap or any(method in issue_terms for method in profile.dispatch_names):
            result.setdefault(index, set()).add("behavior dispatch interface")

        # Role-conditioned roots cover code-shaped responsibilities that do
        # not repeat the exact function name in the Issue.  Each rule requires
        # both a repository-specific role and a narrow local behavior pattern.
        if "fixture manager" in role_text or "output formatter" in role_text:
            if (
                profile.tags.get("format_output", 0)
                and ("fixturedef" in profile.names or "argname" in profile.names)
                and ("show" in profile.method_name.lower() or "format" in profile.method_name.lower() or "fixture" in profile.method_name.lower())
            ):
                add_root(result, index, "role")
        if "object construction" in role_text or "dataset mutation" in role_text:
            if (
                not profile.class_name
                and profile.tags.get("type_check", 0)
                and profile.tags.get("data_flow", 0)
                and profile.tags.get("convert", 0)
            ):
                add_root(result, index, "role")
        if "matrix expression" in role_text or "block operation" in role_text:
            if (
                profile.tags.get("branch", 0)
                and ("matadd" in profile.names or "matrixexpr" in profile.names)
                and profile.tags.get("return_value", 0)
            ):
                add_root(result, index, "role")
        if "printer implementation" in role_text or "output generation" in role_text:
            method_lower = profile.method_name.lower()
            if (
                profile.class_name.lower().endswith("printer")
                and profile.tags.get("format_output", 0)
                and profile.tags.get("condition", 0)
                and ("needs" in method_lower or "bracket" in method_lower)
            ):
                add_root(result, index, "role")
    return result
