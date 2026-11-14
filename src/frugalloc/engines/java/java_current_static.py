#!/usr/bin/env python3
"""Static Java adapter for the current hierarchical localization pipeline.

The output follows the current five-channel file contract and contains the
function fields consumed by Compact-v2.  It performs no model calls and does
not import the historical Java prototype.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from PIL import Image, ImageDraw, ImageFont
from tree_sitter import Language, Node, Parser
import tree_sitter_java


VERSION = "java-current-static-v1"
CHANNELS = (
    "path_module_anchor",
    "complete_file_lexical",
    "implementation",
    "masked_behavior",
    "typed_relation",
)
DIRECT_CHANNELS = CHANNELS[:3]
FILE_RRF_OFFSET = 30
FUNCTION_RRF_OFFSET = 10
COMPACT_WEIGHTS = {"exact_symbol": 0.014, "behavior": 0.024, "file_prior": 0.044}

JAVA_LANGUAGE = Language(tree_sitter_java.language())
JAVA_PARSER = Parser(JAVA_LANGUAGE)

TYPE_NODES = {
    "class_declaration", "interface_declaration", "enum_declaration",
    "record_declaration", "annotation_type_declaration",
}
CALLABLE_NODES = {
    "method_declaration", "constructor_declaration",
    "compact_constructor_declaration", "annotation_type_element_declaration",
}
CONTROL_NODES = {
    "if_statement", "for_statement", "enhanced_for_statement", "while_statement",
    "do_statement", "switch_expression", "switch_statement", "try_statement",
    "catch_clause", "synchronized_statement", "ternary_expression",
}
STATEMENT_EXTRA = {
    "local_variable_declaration", "catch_clause", "switch_label",
    "explicit_constructor_invocation", "resource",
}
ROLE_BY_NODE = {
    "return_statement": "RETURN", "throw_statement": "THROW",
    "if_statement": "CONDITION", "switch_statement": "CONDITION",
    "switch_expression": "CONDITION", "ternary_expression": "CONDITION",
    "try_statement": "TRY", "catch_clause": "CATCH",
    "assignment_expression": "ASSIGN", "update_expression": "ASSIGN",
    "synchronized_statement": "SYNCHRONIZED", "for_statement": "LOOP",
    "enhanced_for_statement": "LOOP", "while_statement": "LOOP",
    "do_statement": "LOOP",
}
EXCLUDED_PARTS = {
    ".git", ".gradle", ".idea", ".mvn", "target", "build", "out", "node_modules",
    "generated", "generated-sources", "test", "tests", "testdata", "fixtures",
}
TOKEN_RE = re.compile(r"[A-Za-z_$][A-Za-z0-9_$]*|\d+")
CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
HUNK_RE = re.compile(r"^@@\s+-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,(\d+))?\s+@@")
BACKTICK_RE = re.compile(r"`([^`\n]+)`")
STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "when", "then", "into",
    "should", "would", "could", "does", "not", "are", "was", "were", "has", "have",
    "had", "but", "can", "using", "use", "used", "issue", "bug", "expected", "actual",
    "instead", "java", "class", "public", "private", "protected", "static", "final", "void",
    "new", "null", "true", "false", "return", "method", "file", "code", "value", "values",
}


@dataclass
class JavaStatement:
    node_id: int
    kind: str
    start: int
    end: int
    text: str
    definitions: tuple[str, ...] = ()
    uses: tuple[str, ...] = ()
    control_parent: int = -1


@dataclass
class JavaCallable:
    method_index: int
    label: str
    file: str
    package: str
    class_name: str
    qualname: str
    name: str
    signature: str
    parameter_types: tuple[str, ...]
    return_type: str
    start: int
    end: int
    source: str
    documentation: str
    modifiers: tuple[str, ...]
    annotations: tuple[str, ...]
    identifiers: tuple[str, ...]
    calls: tuple[str, ...]
    field_reads: tuple[str, ...]
    field_writes: tuple[str, ...]
    throws: tuple[str, ...]
    roles: tuple[str, ...]
    statements: list[JavaStatement] = field(default_factory=list)

    @property
    def arity(self) -> int:
        return len(self.parameter_types)


@dataclass
class JavaType:
    file: str
    package: str
    name: str
    qualified_name: str
    extends_types: tuple[str, ...]
    implements_types: tuple[str, ...]
    fields: tuple[str, ...]
    methods: list[int] = field(default_factory=list)


@dataclass
class JavaFile:
    path: str
    package: str
    imports: tuple[str, ...]
    types: tuple[str, ...]
    source: str
    parse_error: bool


def node_text(node: Node | None, source: bytes) -> str:
    if node is None:
        return ""
    return source[node.start_byte:node.end_byte].decode("utf-8", errors="replace")


def walk(node: Node) -> Iterable[Node]:
    stack = [node]
    while stack:
        current = stack.pop()
        yield current
        stack.extend(reversed(current.named_children))


def split_identifier(value: str) -> list[str]:
    pieces: list[str] = []
    for raw in TOKEN_RE.findall(value):
        for part in raw.replace("$", "_").split("_"):
            pieces.extend(CAMEL_RE.sub(" ", part).lower().split())
    return [piece for piece in pieces if len(piece) > 1 and piece not in STOPWORDS]


def explicit_symbols(issue: str) -> set[str]:
    values: set[str] = set()
    for fragment in BACKTICK_RE.findall(issue):
        values.update(TOKEN_RE.findall(fragment))
    for token in TOKEN_RE.findall(issue):
        if "." in token or any(char.isupper() for char in token[1:]) or token[:1].isupper():
            values.add(token)
    return {value for value in values if len(value) > 2}


def issue_text(row: dict) -> str:
    """Use resolved Issue text; PR prose, patches and hints are intentionally excluded."""
    parts: list[str] = []
    for issue in row.get("resolved_issues") or []:
        if isinstance(issue, dict):
            title = str(issue.get("title", "")).strip()
            body = str(issue.get("body", "")).strip()
            parts.extend(value for value in (title, body) if value)
        elif str(issue).strip():
            parts.append(str(issue).strip())
    if not parts:
        raise ValueError(f"{row.get('instance_id')}: no resolved Issue text")
    return "\n\n".join(parts)


def normalize_row(row: dict) -> dict:
    base = row.get("base") or {}
    if not base.get("sha"):
        raise ValueError(f"{row.get('instance_id')}: base.sha is missing")
    return {
        "instance_id": str(row["instance_id"]),
        "repo": f"{row['org']}/{row['repo']}",
        "base_commit": str(base["sha"]),
        "problem_statement": issue_text(row),
        "patch": str(row.get("fix_patch") or ""),
    }


def production_java_files(repository: Path) -> list[Path]:
    result: list[Path] = []
    for path in repository.rglob("*.java"):
        relative = path.relative_to(repository)
        lowered = {part.lower() for part in relative.parts[:-1]}
        name = path.name.lower()
        if lowered & EXCLUDED_PARTS:
            continue
        if name.endswith("test.java") or name.startswith("test"):
            continue
        result.append(path)
    return sorted(result, key=lambda value: value.relative_to(repository).as_posix())


def _declaration_doc(node: Node, source_text: str) -> str:
    lines = source_text.splitlines()
    index = node.start_point[0] - 1
    while index >= 0 and not lines[index].strip():
        index -= 1
    if index < 0 or not lines[index].strip().endswith("*/"):
        return ""
    end = index
    while index >= 0 and "/**" not in lines[index]:
        index -= 1
    return "\n".join(lines[index:end + 1]) if index >= 0 else ""


def _parameter_types(node: Node, source: bytes) -> tuple[str, ...]:
    params = node.child_by_field_name("parameters")
    if params is None:
        return ()
    result: list[str] = []
    for child in params.named_children:
        if child.type not in {"formal_parameter", "spread_parameter", "receiver_parameter"}:
            continue
        type_node = child.child_by_field_name("type")
        text = node_text(type_node, source).replace(" ", "")
        if child.type == "spread_parameter":
            text += "..."
        result.append(text or "?")
    return tuple(result)


def _statement_nodes(callable_node: Node) -> list[Node]:
    return [
        node for node in walk(callable_node)
        if node.type.endswith("_statement") or node.type in STATEMENT_EXTRA
    ]


def _definitions_uses(statement: Node, source: bytes) -> tuple[tuple[str, ...], tuple[str, ...]]:
    definitions: set[str] = set()
    identifiers = [node for node in walk(statement) if node.type == "identifier"]
    for node in walk(statement):
        if node.type == "variable_declarator":
            name = node.child_by_field_name("name")
            if name is not None:
                definitions.add(node_text(name, source))
        elif node.type == "assignment_expression":
            left = node.child_by_field_name("left")
            if left is not None:
                definitions.update(node_text(item, source) for item in walk(left) if item.type == "identifier")
        elif node.type == "update_expression":
            definitions.update(node_text(item, source) for item in walk(node) if item.type == "identifier")
    all_names = {node_text(node, source) for node in identifiers}
    return tuple(sorted(definitions)), tuple(sorted(all_names - definitions))


def _calls(callable_node: Node, source: bytes) -> tuple[str, ...]:
    result: set[str] = set()
    for node in walk(callable_node):
        if node.type == "method_invocation":
            name = node_text(node.child_by_field_name("name"), source)
            obj = node_text(node.child_by_field_name("object"), source)
            args = node.child_by_field_name("arguments")
            arity = len(args.named_children) if args is not None else 0
            result.add(f"{obj + '.' if obj else ''}{name}#{arity}")
        elif node.type == "object_creation_expression":
            name = node_text(node.child_by_field_name("type"), source)
            args = node.child_by_field_name("arguments")
            arity = len(args.named_children) if args is not None else 0
            result.add(f"new {name}#{arity}")
    return tuple(sorted(result))


def _field_accesses(callable_node: Node, source: bytes, fields: set[str]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    reads: set[str] = set()
    writes: set[str] = set()
    for node in walk(callable_node):
        if node.type not in {"identifier", "field_access"}:
            continue
        name = node_text(node.child_by_field_name("field"), source) if node.type == "field_access" else node_text(node, source)
        if name not in fields:
            continue
        parent = node.parent
        if parent is not None and parent.type in {"assignment_expression", "update_expression"}:
            left = parent.child_by_field_name("left")
            if parent.type == "update_expression" or (left is not None and left.start_byte <= node.start_byte < left.end_byte):
                writes.add(name)
                continue
        reads.add(name)
    return tuple(sorted(reads)), tuple(sorted(writes))


def _member_fields(body: Node | None, source: bytes) -> set[str]:
    if body is None:
        return set()
    result: set[str] = set()
    stack = list(reversed(body.named_children))
    while stack:
        node = stack.pop()
        if node.type in TYPE_NODES or node.type in CALLABLE_NODES:
            continue
        if node.type == "field_declaration":
            for child in walk(node):
                if child.type == "variable_declarator":
                    name = child.child_by_field_name("name")
                    if name is not None:
                        result.add(node_text(name, source))
            continue
        stack.extend(reversed(node.named_children))
    return result


def _type_relations(node: Node, source: bytes) -> tuple[tuple[str, ...], tuple[str, ...]]:
    extends_values: list[str] = []
    implements_values: list[str] = []
    for child in node.named_children:
        text = node_text(child, source)
        if child.type in {"superclass", "extends_interfaces"}:
            extends_values.extend(TOKEN_RE.findall(text.replace("extends", "")))
        elif child.type in {"super_interfaces", "interfaces"}:
            implements_values.extend(TOKEN_RE.findall(text.replace("implements", "")))
    return tuple(extends_values), tuple(implements_values)


def _make_callable(
    node: Node,
    source: bytes,
    source_text: str,
    file_name: str,
    package: str,
    class_stack: Sequence[str],
    fields: set[str],
    method_index: int,
    forced_name: str | None = None,
) -> JavaCallable:
    name_node = node.child_by_field_name("name")
    name = forced_name or node_text(name_node, source) or f"<initializer@{node.start_point[0] + 1}>"
    parameter_types = _parameter_types(node, source)
    class_name = ".".join(class_stack) or "<top-level>"
    qualname = f"{class_name}.{name}"
    signature = f"{qualname}({','.join(parameter_types)})"
    label = f"{file_name}::{signature}"
    type_node = node.child_by_field_name("type")
    return_type = node_text(type_node, source) or ("<constructor>" if "constructor" in node.type else "")
    modifiers_node = next((child for child in node.named_children if child.type == "modifiers"), None)
    modifiers_text = node_text(modifiers_node, source)
    modifiers = tuple(sorted(set(re.findall(
        r"\b(?:public|protected|private|abstract|static|final|synchronized|native|strictfp|default|sealed)\b",
        modifiers_text,
    ))))
    annotations = tuple(sorted(set(re.findall(r"@([A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*)", modifiers_text))))
    throws_match = re.search(r"\bthrows\s+([^\{;]+)", node_text(node, source).splitlines()[0] if node_text(node, source) else "")
    throws = tuple(value.strip() for value in throws_match.group(1).split(",")) if throws_match else ()
    identifiers = tuple(sorted({node_text(item, source) for item in walk(node) if item.type in {"identifier", "type_identifier"}}))
    roles = {ROLE_BY_NODE[item.type] for item in walk(node) if item.type in ROLE_BY_NODE}
    if "constructor" in node.type:
        roles.add("CONSTRUCTOR")
    if any(value.endswith("Override") for value in annotations):
        roles.add("OVERRIDE")
    reads, writes = _field_accesses(node, source, fields)

    raw_statements = sorted(_statement_nodes(node), key=lambda item: (item.start_byte, item.end_byte))
    statement_ids = {
        (item.start_byte, item.end_byte, item.type): index
        for index, item in enumerate(raw_statements)
    }
    statements: list[JavaStatement] = []
    for index, statement in enumerate(raw_statements):
        parent_id = -1
        parent = statement.parent
        while parent is not None and parent != node:
            parent_key = (parent.start_byte, parent.end_byte, parent.type)
            if parent.type in CONTROL_NODES and parent_key in statement_ids:
                parent_id = statement_ids[parent_key]
                break
            parent = parent.parent
        definitions, uses = _definitions_uses(statement, source)
        statements.append(JavaStatement(
            node_id=index,
            kind=statement.type,
            start=statement.start_point[0] + 1,
            end=statement.end_point[0] + 1,
            text=node_text(statement, source),
            definitions=definitions,
            uses=uses,
            control_parent=parent_id,
        ))
    return JavaCallable(
        method_index=method_index, label=label, file=file_name, package=package,
        class_name=class_name, qualname=qualname, name=name, signature=signature,
        parameter_types=parameter_types, return_type=return_type,
        start=node.start_point[0] + 1, end=node.end_point[0] + 1,
        source=node_text(node, source), documentation=_declaration_doc(node, source_text),
        modifiers=modifiers, annotations=annotations, identifiers=identifiers,
        calls=_calls(node, source), field_reads=reads, field_writes=writes,
        throws=throws, roles=tuple(sorted(roles)), statements=statements,
    )


def parse_java_file(path: Path, repository: Path, start_index: int) -> tuple[JavaFile, list[JavaType], list[JavaCallable]]:
    source_text = path.read_text(encoding="utf-8", errors="replace")
    source = source_text.encode("utf-8")
    tree = JAVA_PARSER.parse(source)
    root = tree.root_node
    file_name = path.relative_to(repository).as_posix()
    package = ""
    imports: list[str] = []
    for child in root.named_children:
        text = node_text(child, source).strip().rstrip(";")
        if child.type == "package_declaration":
            package = re.sub(r"^package\s+", "", text).strip()
        elif child.type == "import_declaration":
            imports.append(re.sub(r"^import\s+", "", text).strip())

    types: list[JavaType] = []
    callables: list[JavaCallable] = []

    def scan(node: Node, class_stack: list[str], field_stack: list[set[str]]) -> None:
        if node.type in TYPE_NODES:
            name = node_text(node.child_by_field_name("name"), source)
            if not name:
                name = f"<anonymous@{node.start_point[0] + 1}>"
            new_stack = [*class_stack, name]
            body = node.child_by_field_name("body")
            fields = _member_fields(body, source)
            extends_types, implements_types = _type_relations(node, source)
            type_record = JavaType(
                file=file_name, package=package, name=".".join(new_stack),
                qualified_name=".".join(value for value in (package, *new_stack) if value),
                extends_types=extends_types, implements_types=implements_types,
                fields=tuple(sorted(fields)),
            )
            types.append(type_record)
            before = len(callables)
            if body is not None:
                for child in body.named_children:
                    if child.type == "static_initializer":
                        callables.append(_make_callable(
                            child, source, source_text, file_name, package, new_stack, fields,
                            start_index + len(callables), forced_name=f"<clinit@{child.start_point[0] + 1}>",
                        ))
                    elif child.type == "block":
                        callables.append(_make_callable(
                            child, source, source_text, file_name, package, new_stack, fields,
                            start_index + len(callables), forced_name=f"<init_block@{child.start_point[0] + 1}>",
                        ))
                    else:
                        scan(child, new_stack, [*field_stack, fields])
            type_record.methods.extend(range(start_index + before, start_index + len(callables)))
            return
        if node.type in CALLABLE_NODES and class_stack:
            fields = field_stack[-1] if field_stack else set()
            callables.append(_make_callable(
                node, source, source_text, file_name, package, class_stack, fields,
                start_index + len(callables),
            ))
            # Local and anonymous class declarations remain discoverable.
            def scan_nested(current: Node) -> None:
                if current.type in TYPE_NODES:
                    scan(current, class_stack, field_stack)
                    return
                for nested_child in current.named_children:
                    scan_nested(nested_child)

            for child in node.named_children:
                scan_nested(child)
            return
        for child in node.named_children:
            scan(child, class_stack, field_stack)

    scan(root, [], [])
    file_record = JavaFile(
        path=file_name, package=package, imports=tuple(imports),
        types=tuple(value.qualified_name for value in types),
        source=source_text, parse_error=root.has_error,
    )
    return file_record, types, callables


def extract_repository(repository: Path) -> tuple[list[JavaFile], list[JavaType], list[JavaCallable]]:
    files: list[JavaFile] = []
    types: list[JavaType] = []
    callables: list[JavaCallable] = []
    for path in production_java_files(repository):
        file_record, file_types, file_callables = parse_java_file(path, repository, len(callables))
        files.append(file_record)
        types.extend(file_types)
        callables.extend(file_callables)
    # Reindex after nested-class discovery so indices are always dense and stable.
    for index, method in enumerate(callables):
        method.method_index = index
    for value in types:
        value.methods = [
            method.method_index for method in callables
            if method.file == value.file and method.class_name == value.name
        ]
    return files, types, callables


def minmax(values: Sequence[float]) -> list[float]:
    if not values:
        return []
    low, high = min(values), max(values)
    if high <= low:
        return [0.0 for _ in values]
    return [(value - low) / (high - low) for value in values]


def bm25_scores(query: Sequence[str], documents: Sequence[Sequence[str]]) -> list[float]:
    if not documents:
        return []
    qcounts = Counter(query)
    counts = [Counter(document) for document in documents]
    df: Counter[str] = Counter()
    for value in counts:
        df.update(set(value).intersection(qcounts))
    average = sum(sum(value.values()) for value in counts) / max(1, len(counts))
    scores: list[float] = []
    for value in counts:
        length = sum(value.values())
        score = 0.0
        for token, qtf in qcounts.items():
            tf = value[token]
            if not tf:
                continue
            idf = math.log(1.0 + (len(counts) - df[token] + 0.5) / (df[token] + 0.5))
            denom = tf + 1.5 * (1.0 - 0.75 + 0.75 * length / max(1.0, average))
            score += idf * (tf * 2.5 / denom) * min(3, qtf)
        scores.append(score)
    return scores


def stable_ranks(values: Sequence[float], keys: Sequence[str]) -> list[int]:
    order = sorted(range(len(values)), key=lambda index: (-values[index], keys[index]))
    result = [0] * len(values)
    for rank, index in enumerate(order, 1):
        result[index] = rank
    return result


def issue_modes(issue: str) -> set[str]:
    lower = issue.lower()
    modes: set[str] = set()
    patterns = {
        "exception": r"\b(exception|throw|throws|error|npe|nullpointer|invalid|crash|fail(?:s|ed|ure)?)\b",
        "return": r"\b(return|result|output|wrong|incorrect|transform|mapping|serialize|deserialize)\b",
        "state": r"\b(state|update|write|cache|stale|reset|mutat|persist|save|field)\w*\b",
        "predicate": r"\b(condition|predicate|guard|validate|validation|assert|check|reject|allow)\w*\b",
        "type": r"\b(type|cast|convert|conversion|generic|enum|class|interface|instanceof)\w*\b",
        "concurrency": r"\b(lock|race|thread|concurr|synchron|atomic|deadlock)\w*\b",
    }
    for name, pattern in patterns.items():
        if re.search(pattern, lower):
            modes.add(name)
    return modes or {"general"}


def behavior_score(method: JavaCallable, modes: set[str], issue_tokens: set[str]) -> float:
    roles = set(method.roles)
    score = 0.0
    if "exception" in modes:
        score += 2.4 * ("THROW" in roles) + 1.2 * ("TRY" in roles) + 0.5 * bool(method.throws)
    if "return" in modes:
        score += 2.0 * ("RETURN" in roles) + 0.6 * bool(method.calls)
    if "state" in modes:
        score += 2.5 * bool(method.field_writes) + 0.8 * ("ASSIGN" in roles)
    if "predicate" in modes:
        score += 2.2 * ("CONDITION" in roles)
    if "type" in modes:
        score += 1.0 * any(token in method.source for token in ("instanceof", "Class<", "cast", "convert"))
    if "concurrency" in modes:
        score += 2.2 * ("SYNCHRONIZED" in roles)
        score += 0.8 * any(token in method.source for token in ("Lock", "Atomic", "volatile", "synchronized"))
    symbol_tokens = set(split_identifier(" ".join((method.signature, *method.calls, *method.identifiers))))
    return max(0.0, score + 0.45 * len(issue_tokens & symbol_tokens))


def build_relations(
    files: list[JavaFile], types: list[JavaType], methods: list[JavaCallable]
) -> tuple[dict[str, list[set[int]]], list[tuple[str, str, str]], dict[str, int]]:
    by_name_arity: dict[tuple[str, int], list[int]] = defaultdict(list)
    by_class_name: dict[tuple[str, str, int], list[int]] = defaultdict(list)
    type_by_simple: dict[str, list[JavaType]] = defaultdict(list)
    type_by_qualified = {value.qualified_name: value for value in types}
    for value in types:
        type_by_simple[value.name.rsplit(".", 1)[-1]].append(value)
    for method in methods:
        by_name_arity[(method.name, method.arity)].append(method.method_index)
        by_class_name[(method.class_name, method.name, method.arity)].append(method.method_index)
    calls = [set() for _ in methods]
    callers = [set() for _ in methods]
    overrides = [set() for _ in methods]
    field_producers = [set() for _ in methods]
    field_consumers = [set() for _ in methods]
    ambiguous_calls = 0

    for method in methods:
        for raw in method.calls:
            match = re.match(r"(?:new\s+)?(?:(.+)\.)?([A-Za-z_$][\w$]*)#(\d+)$", raw)
            if not match:
                continue
            qualifier, name, arity_text = match.groups()
            arity = int(arity_text)
            candidates: set[int] = set()
            if raw.startswith("new "):
                simple = name
                for value in type_by_simple.get(simple, []):
                    candidates.update(by_class_name.get((value.name, simple, arity), []))
            elif not qualifier or qualifier in {"this", "super"}:
                candidates.update(by_class_name.get((method.class_name, name, arity), []))
            elif qualifier[:1].isupper():
                for value in type_by_simple.get(qualifier.rsplit(".", 1)[-1], []):
                    candidates.update(by_class_name.get((value.name, name, arity), []))
            if not candidates:
                broad = by_name_arity.get((name, arity), [])
                if len(broad) <= 4:
                    candidates.update(broad)
            candidates.discard(method.method_index)
            if len(candidates) > 1:
                ambiguous_calls += 1
            for target in candidates:
                calls[method.method_index].add(target)
                callers[target].add(method.method_index)

    methods_by_class: dict[str, list[int]] = defaultdict(list)
    for method in methods:
        methods_by_class[method.class_name].append(method.method_index)
    for value in types:
        bases = [*value.extends_types, *value.implements_types]
        for base in bases:
            for parent_type in type_by_simple.get(base.rsplit(".", 1)[-1], []):
                for child_index in methods_by_class.get(value.name, []):
                    child = methods[child_index]
                    for parent_index in methods_by_class.get(parent_type.name, []):
                        parent = methods[parent_index]
                        if child.name == parent.name and child.arity == parent.arity:
                            overrides[child_index].add(parent_index)

    for class_name, indices in methods_by_class.items():
        writers: dict[str, set[int]] = defaultdict(set)
        readers: dict[str, set[int]] = defaultdict(set)
        for index in indices:
            for name in methods[index].field_writes:
                writers[name].add(index)
            for name in methods[index].field_reads:
                readers[name].add(index)
        for name in set(writers) | set(readers):
            for reader in readers[name]:
                field_producers[reader].update(writers[name] - {reader})
            for writer in writers[name]:
                field_consumers[writer].update(readers[name] - {writer})

    file_edges: set[tuple[str, str, str]] = set()
    type_file = {value.qualified_name: value.file for value in types}
    simple_file: dict[str, set[str]] = defaultdict(set)
    for value in types:
        simple_file[value.name.rsplit(".", 1)[-1]].add(value.file)
    for file in files:
        for imported in file.imports:
            cleaned = imported.replace("static ", "").rstrip(".*")
            target = type_file.get(cleaned)
            if target and target != file.path:
                file_edges.add(("imports", file.path, target))
    for value in types:
        for base in (*value.extends_types, *value.implements_types):
            for target in simple_file.get(base.rsplit(".", 1)[-1], set()):
                if target != value.file:
                    file_edges.add(("inherits", value.file, target))
    for relation_name, rows in (("calls", calls), ("overrides", overrides), ("field_flow", field_producers)):
        for source, targets in enumerate(rows):
            for target in targets:
                if methods[source].file != methods[target].file:
                    file_edges.add((relation_name, methods[source].file, methods[target].file))
    relations = {
        "calls": calls, "callers": callers, "overrides": overrides,
        "field_producers": field_producers, "field_consumers": field_consumers,
    }
    stats = {"ambiguous_call_sites": ambiguous_calls, "resolved_call_edges": sum(map(len, calls))}
    return relations, sorted(file_edges), stats


def _complete(values: dict[str, float], files: Sequence[str]) -> dict[str, float]:
    return {name: float(values.get(name, 0.0)) for name in files}


def _positive_order(values: dict[str, float]) -> list[str]:
    return sorted(
        (name for name, value in values.items() if value > 0.0),
        key=lambda name: (-values[name], name),
    )


def rank_files(
    files: list[JavaFile],
    types: list[JavaType],
    methods: list[JavaCallable],
    issue: str,
    file_edges: list[tuple[str, str, str]],
) -> dict:
    names = [file.path for file in files]
    query = split_identifier(issue)
    symbols = explicit_symbols(issue)
    symbol_tokens = {token.lower() for value in symbols for token in TOKEN_RE.findall(value)}
    type_by_file: dict[str, list[JavaType]] = defaultdict(list)
    method_by_file: dict[str, list[JavaCallable]] = defaultdict(list)
    for value in types:
        type_by_file[value.file].append(value)
    for method in methods:
        method_by_file[method.file].append(method)

    path_docs = [
        split_identifier(" ".join((file.path, file.package, *file.types)))
        for file in files
    ]
    path_values = bm25_scores(query, path_docs)
    file_hints = set(re.findall(r"(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+\.java", issue))
    for index, file in enumerate(files):
        for hint in file_hints:
            normalized = hint.replace("\\", "/").lower()
            if file.path.lower() == normalized or file.path.lower().endswith("/" + normalized):
                path_values[index] += 30.0
            elif Path(file.path).name.lower() == Path(normalized).name.lower():
                path_values[index] += 15.0
    lexical_values = bm25_scores(query, [split_identifier(file.source) for file in files])

    implementation_values: list[float] = []
    behavior_documents: list[list[str]] = []
    modes = issue_modes(issue)
    mode_terms = {
        "exception": ["throw", "try", "catch", "exception"],
        "return": ["return", "call", "serialize", "deserialize"],
        "state": ["assign", "write", "field", "update"],
        "predicate": ["condition", "guard", "if", "switch"],
        "type": ["type", "cast", "instanceof", "generic"],
        "concurrency": ["synchronized", "lock", "atomic"],
        "general": [],
    }
    behavior_query = [token for token in query if token not in symbol_tokens]
    for mode in modes:
        behavior_query.extend(mode_terms[mode])
    for file in files:
        declared: set[str] = set()
        for value in type_by_file[file.path]:
            declared.add(value.name.rsplit(".", 1)[-1])
            declared.update(value.fields)
        for method in method_by_file[file.path]:
            declared.add(method.name)
        exact = sum(1 for symbol in symbols if symbol.rsplit(".", 1)[-1] in declared)
        partial = len(symbol_tokens & {token.lower() for value in declared for token in split_identifier(value)})
        implementation_values.append(4.0 * exact + 0.5 * partial)
        behavior_documents.append(split_identifier(" ".join(
            value for method in method_by_file[file.path]
            for value in (*method.roles, *method.calls, *method.field_reads, *method.field_writes)
        )))
    behavior_values = bm25_scores(behavior_query, behavior_documents)

    seed = minmax([
        0.50 * path + 0.35 * implementation + 0.15 * lexical
        for path, implementation, lexical in zip(path_values, implementation_values, lexical_values)
    ])
    index_by_file = {name: index for index, name in enumerate(names)}
    relation_values = list(seed)
    relation_weights = {
        "imports": (0.75, 0.28), "inherits": (0.72, 0.30),
        "calls": (1.00, 0.38), "overrides": (0.82, 0.42),
        "field_flow": (0.72, 0.48),
    }
    for _ in range(3):
        updated = list(relation_values)
        for relation, source, target in file_edges:
            if source not in index_by_file or target not in index_by_file:
                continue
            forward, reverse = relation_weights.get(relation, (0.4, 0.15))
            source_index, target_index = index_by_file[source], index_by_file[target]
            updated[target_index] = max(updated[target_index], forward * relation_values[source_index])
            updated[source_index] = max(updated[source_index], reverse * relation_values[target_index])
        relation_values = updated

    channels = {
        "path_module_anchor": _complete(dict(zip(names, path_values)), names),
        "complete_file_lexical": _complete(dict(zip(names, lexical_values)), names),
        "implementation": _complete(dict(zip(names, implementation_values)), names),
        "masked_behavior": _complete(dict(zip(names, behavior_values)), names),
        "typed_relation": _complete(dict(zip(names, relation_values)), names),
    }
    rankings = {name: _positive_order(channels[name]) for name in CHANNELS}
    scores: dict[str, float] = defaultdict(float)
    best_rank: dict[str, int] = {}
    for channel in CHANNELS:
        for rank, file_name in enumerate(rankings[channel], 1):
            scores[file_name] += 1.0 / (FILE_RRF_OFFSET + rank)
            best_rank[file_name] = min(best_rank.get(file_name, rank), rank)
    fused = sorted(scores, key=lambda name: (-scores[name], best_rank[name], name))
    protected: list[str] = []
    for channel in DIRECT_CHANNELS:
        if rankings[channel] and rankings[channel][0] not in protected:
            protected.append(rankings[channel][0])
    seen = set(protected)
    order = protected + [name for name in fused if name not in seen]
    seen.update(order)
    order.extend(name for name in names if name not in seen)
    return {
        "candidate_order": order,
        "candidate_topk": order[:50],
        "channels": channels,
        "channel_names": list(CHANNELS),
        "rrf_scores": dict(scores),
        "masked_behavior_query": behavior_query,
        "protected_direct_candidates": protected,
        "fusion_policy": {
            "rrf_channels": list(CHANNELS),
            "rrf_offset": FILE_RRF_OFFSET,
            "direct_safeguards": list(DIRECT_CHANNELS),
            "quota_per_direct_channel": 1,
        },
    }


def rank_functions(
    methods: list[JavaCallable],
    issue: str,
    file_order: Sequence[str],
    relations: dict[str, list[set[int]]],
) -> list[dict]:
    selected_files = set(file_order[:10])
    selected = [method for method in methods if method.file in selected_files]
    if not selected:
        return []
    query = split_identifier(issue)
    query_set = set(query)
    symbols = {value.rsplit(".", 1)[-1] for value in explicit_symbols(issue)}
    documents = [
        split_identifier(" ".join((
            method.file, method.qualname, method.signature, method.documentation,
            method.source, " ".join(method.calls), " ".join(method.identifiers),
        )))
        for method in selected
    ]
    semantic_scores = bm25_scores(query, documents)
    modes = issue_modes(issue)
    behavior_values = [behavior_score(method, modes, query_set) for method in selected]
    exact_values = [
        sum(1 for symbol in symbols if symbol in {method.name, *method.identifiers})
        for method in selected
    ]
    relation_values = []
    for method in selected:
        index = method.method_index
        degree = sum(
            len(relations[name][index])
            for name in ("calls", "callers", "overrides", "field_producers", "field_consumers")
        )
        relation_values.append(math.log1p(degree))
    structural_scores = [
        exact * 2.0 + behavior + 0.35 * relation
        for exact, behavior, relation in zip(exact_values, behavior_values, relation_values)
    ]
    keys = [method.label for method in selected]
    v5_ranks = stable_ranks(structural_scores, keys)
    semantic_ranks = stable_ranks(semantic_scores, keys)
    hierarchical = [
        1.0 / (FUNCTION_RRF_OFFSET + v5_rank)
        + 1.0 / (FUNCTION_RRF_OFFSET + semantic_rank)
        for v5_rank, semantic_rank in zip(v5_ranks, semantic_ranks)
    ]
    behavior_norm = minmax(behavior_values)
    file_rank = {name: rank for rank, name in enumerate(file_order, 1)}
    file_raw = [1.0 / file_rank[method.file] for method in selected]
    file_prior_norm = minmax(file_raw)
    records: list[dict] = []
    for position, method in enumerate(selected):
        fusion_score = (
            hierarchical[position]
            + COMPACT_WEIGHTS["exact_symbol"] * min(3, exact_values[position])
            + COMPACT_WEIGHTS["behavior"] * behavior_norm[position]
            + COMPACT_WEIGHTS["file_prior"] * file_prior_norm[position]
        )
        records.append({
            "method_index": method.method_index,
            "label": method.label,
            "file": method.file,
            "qualname": method.qualname,
            "signature": method.signature,
            "start": method.start,
            "end": method.end,
            "v5_rank": v5_ranks[position],
            "semantic_rank": semantic_ranks[position],
            "semantic_score": semantic_scores[position],
            "exact_symbol_matches": exact_values[position],
            "identity_symbol_matches": exact_values[position],
            "rrf_score": hierarchical[position],
            "hierarchical_rrf_score": hierarchical[position],
            "behavior_score_norm": behavior_norm[position],
            "file_prior_norm": file_prior_norm[position],
            "relation_score_norm": minmax(relation_values)[position],
            "fusion_score": fusion_score,
            "fusion_mode": "score-anchor-behavior",
        })

    global_order = sorted(
        records,
        key=lambda item: (
            -float(item["fusion_score"]), int(item["v5_rank"]),
            int(item["semantic_rank"]), str(item["file"]), int(item["start"]), str(item["label"]),
        ),
    )
    global_rank = {int(item["method_index"]): rank for rank, item in enumerate(global_order, 1)}
    by_file: dict[str, list[dict]] = defaultdict(list)
    for item in records:
        by_file[str(item["file"])].append(item)
    ranked_files = sorted(
        by_file,
        key=lambda name: (-max(float(item["file_prior_norm"]) for item in by_file[name]), name),
    )
    hierarchy_file_rank = {name: rank for rank, name in enumerate(ranked_files, 1)}
    local_rank: dict[int, int] = {}
    for items in by_file.values():
        ordered = sorted(
            items,
            key=lambda item: (
                -float(item["fusion_score"]), global_rank[int(item["method_index"])], str(item["label"]),
            ),
        )
        local_rank.update({int(item["method_index"]): rank for rank, item in enumerate(ordered, 1)})
    ordered = sorted(
        records,
        key=lambda item: (
            global_rank[int(item["method_index"])] ** 2
            * hierarchy_file_rank[str(item["file"])]
            * local_rank[int(item["method_index"])],
            global_rank[int(item["method_index"])], str(item["label"]),
        ),
    )
    for rank, item in enumerate(ordered, 1):
        item["coarse_rank"] = rank
        item["hierarchical_file_rank"] = hierarchy_file_rank[str(item["file"])]
        item["hierarchical_local_rank"] = local_rank[int(item["method_index"])]
    return ordered


def patch_events(patch: str) -> tuple[dict[str, list[tuple[int, str]]], set[str], set[str]]:
    changed: dict[str, list[tuple[int, str]]] = defaultdict(list)
    gold_files: set[str] = set()
    new_files: set[str] = set()
    old_path: str | None = None
    current_file: str | None = None
    old_line = 0
    in_hunk = False
    for line in patch.splitlines():
        if line.startswith("--- "):
            value = line[4:].split("\t", 1)[0].strip()
            old_path = None if value == "/dev/null" else value.removeprefix("a/")
            in_hunk = False
            continue
        if line.startswith("+++ "):
            value = line[4:].split("\t", 1)[0].strip()
            new_path = None if value == "/dev/null" else value.removeprefix("b/")
            current_file = old_path or new_path
            if current_file and current_file.endswith(".java"):
                gold_files.add(current_file)
                if old_path is None:
                    new_files.add(current_file)
            in_hunk = False
            continue
        match = HUNK_RE.match(line)
        if match:
            old_line = int(match.group(1))
            in_hunk = True
            continue
        if not in_hunk or not current_file or not current_file.endswith(".java"):
            continue
        if line.startswith("-") and not line.startswith("---"):
            changed[current_file].append((old_line, "remove"))
            old_line += 1
        elif line.startswith("+") and not line.startswith("+++"):
            changed[current_file].append((max(1, old_line), "add"))
        elif not line.startswith("\\ No newline"):
            old_line += 1
    return changed, gold_files, new_files


def map_gold(methods: list[JavaCallable], patch: str) -> dict:
    changed, gold_files, new_files = patch_events(patch)
    by_file: dict[str, list[JavaCallable]] = defaultdict(list)
    for method in methods:
        by_file[method.file].append(method)
    gold_methods: set[str] = set()
    ambiguous: list[dict] = []
    unmapped_events: list[dict] = []
    mapped_files: set[str] = set()
    for file_name, events in changed.items():
        for line, kind in events:
            candidates = [
                method for method in by_file.get(file_name, [])
                if (kind == "remove" and method.start <= line <= method.end)
                or (kind == "add" and method.start < line <= method.end)
            ]
            if candidates:
                shortest = min(method.end - method.start for method in candidates)
                narrow = [method for method in candidates if method.end - method.start == shortest]
                if len(narrow) == 1:
                    gold_methods.add(narrow[0].label)
                    mapped_files.add(file_name)
                else:
                    ambiguous.append({
                        "file": file_name, "line": line, "kind": kind,
                        "candidates": [method.label for method in narrow],
                    })
            else:
                unmapped_events.append({"file": file_name, "line": line, "kind": kind})
    missing_base_files = sorted(file_name for file_name in gold_files if file_name not in by_file)
    return {
        "gold_files": sorted(gold_files - new_files),
        "new_files_unlocalizable": sorted(new_files),
        "gold_methods": sorted(gold_methods),
        "mapped_files": sorted(mapped_files),
        "ambiguous_events": ambiguous,
        "unmapped_events": unmapped_events,
        "missing_base_files": missing_base_files,
    }


def first_rank(ranked: Sequence[str], gold: set[str]) -> int | None:
    return next((rank for rank, value in enumerate(ranked, 1) if value in gold), None)


def average_precision(ranked: Sequence[str], gold: set[str]) -> float:
    if not gold:
        return 0.0
    hits = 0
    total = 0.0
    for rank, value in enumerate(ranked, 1):
        if value in gold:
            hits += 1
            total += hits / rank
    return total / len(gold)


def metrics(ranked: Sequence[str], gold: Sequence[str]) -> dict:
    gold_set = set(gold)
    rank = first_rank(ranked, gold_set)
    return {
        "evaluable": bool(gold_set),
        "top1": int(rank is not None and rank <= 1),
        "top3": int(rank is not None and rank <= 3),
        "top5": int(rank is not None and rank <= 5),
        "top10": int(rank is not None and rank <= 10),
        "top20": int(rank is not None and rank <= 20),
        "top30": int(rank is not None and rank <= 30),
        "map": average_precision(ranked, gold_set),
        "mrr": 1.0 / rank if rank else 0.0,
        "first_gold_rank": rank,
    }


def local_graph(method: JavaCallable) -> dict:
    statements = method.statements
    ast_edges: set[tuple[int, int]] = set()
    cfg_edges: set[tuple[int, int]] = set()
    cdg_edges: set[tuple[int, int]] = set()
    ddg_edges: set[tuple[int, int]] = set()
    for child in statements:
        containers = [
            parent for parent in statements
            if parent.node_id != child.node_id
            and parent.start <= child.start <= child.end <= parent.end
        ]
        if containers:
            parent = min(containers, key=lambda item: (item.end - item.start, item.node_id))
            ast_edges.add((parent.node_id, child.node_id))
        if child.control_parent >= 0:
            cdg_edges.add((child.control_parent, child.node_id))
    ordered = sorted(statements, key=lambda item: (item.start, item.end, item.node_id))
    for left, right in zip(ordered, ordered[1:]):
        cfg_edges.add((left.node_id, right.node_id))
    last_definition: dict[str, int] = {}
    for statement in ordered:
        for name in statement.uses:
            if name in last_definition:
                ddg_edges.add((last_definition[name], statement.node_id))
        for name in statement.definitions:
            last_definition[name] = statement.node_id
    return {
        "method_index": method.method_index,
        "nodes": [
            [statement.kind, statement.start, statement.end, statement.control_parent]
            for statement in statements
        ],
        "ast_edges": sorted(ast_edges),
        "cfg_edges": sorted(cfg_edges),
        "cdg_edges": sorted(cdg_edges),
        "ddg_edges": sorted(ddg_edges),
        "statement_text": {str(statement.node_id): statement.text for statement in statements},
        "definitions": {str(statement.node_id): list(statement.definitions) for statement in statements},
        "uses": {str(statement.node_id): list(statement.uses) for statement in statements},
        "score": 0.0,
        "direct_score": 0.0,
    }


def load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    from _release_paths import configured_fonts, fallback_fonts
    candidates = configured_fonts(bold) + [
        Path("C:/Windows/Fonts/consolab.ttf" if bold else "C:/Windows/Fonts/consola.ttf"),
        Path("C:/Windows/Fonts/courbd.ttf" if bold else "C:/Windows/Fonts/cour.ttf"),
    ]
    candidates += fallback_fonts(bold)
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def _source_window(method: JavaCallable, max_lines: int = 18) -> list[tuple[int, str]]:
    lines = method.source.splitlines()
    if len(lines) <= max_lines:
        return [(method.start + index, value) for index, value in enumerate(lines)]
    anchors = sorted(
        statement.start for statement in method.statements
        if statement.kind in {"throw_statement", "return_statement", "assignment_expression", "if_statement"}
    )
    center = anchors[0] if anchors else method.start + max_lines // 2
    first = max(method.start, min(center - max_lines // 2, method.end - max_lines + 1))
    offset = first - method.start
    return [(first + index, value) for index, value in enumerate(lines[offset:offset + max_lines])]


def render_code_images(
    methods: list[JavaCallable], ranked: Sequence[dict], destination: Path
) -> list[str]:
    destination.mkdir(parents=True, exist_ok=True)
    by_index = {method.method_index: method for method in methods}
    regular = load_font(17)
    bold = load_font(18, bold=True)
    paths: list[str] = []
    candidates = list(ranked[:10])
    for page, start in enumerate(range(0, len(candidates), 5), 1):
        chunk = candidates[start:start + 5]
        rows: list[tuple[str, list[tuple[int, str]]]] = []
        total_lines = 0
        for position, item in enumerate(chunk, start + 1):
            method = by_index[int(item["method_index"])]
            source_rows = _source_window(method)
            rows.append((f"F{position:02d}  {method.label}", source_rows))
            total_lines += 2 + len(source_rows)
        image = Image.new("RGB", (1800, max(240, 34 * total_lines + 40)), "white")
        draw = ImageDraw.Draw(image)
        y = 20
        for header, source_rows in rows:
            draw.rectangle((12, y - 5, 1788, y + 26), fill="#E8EEF6")
            draw.text((22, y), header[:180], fill="black", font=bold)
            y += 34
            for line_number, text in source_rows:
                compact = text.replace("\t", "    ")[:170]
                draw.text((28, y), f"{line_number:5d} | {compact}", fill="#18212B", font=regular)
                y += 29
            y += 12
        path = destination / f"code_candidates_{page}.png"
        image.save(path)
        paths.append(str(path.resolve()))
    return paths


def render_relation_image(
    methods: list[JavaCallable],
    ranked: Sequence[dict],
    relations: dict[str, list[set[int]]],
    destination: Path,
) -> str:
    destination.mkdir(parents=True, exist_ok=True)
    candidates = list(ranked[:10])
    method_ids = [int(item["method_index"]) for item in candidates]
    candidate_id = {method_index: f"F{rank:02d}" for rank, method_index in enumerate(method_ids, 1)}
    image = Image.new("RGB", (1800, 780), "white")
    draw = ImageDraw.Draw(image)
    regular = load_font(16)
    bold = load_font(18, bold=True)
    positions: dict[int, tuple[int, int]] = {}
    for rank, method_index in enumerate(method_ids):
        column, row = rank % 5, rank // 5
        x, y = 30 + column * 350, 100 + row * 320
        positions[method_index] = (x + 145, y + 55)
        method = methods[method_index]
        draw.rounded_rectangle((x, y, x + 290, y + 110), radius=12, fill="#EEF4FA", outline="#5D7896", width=2)
        draw.text((x + 12, y + 10), candidate_id[method_index], fill="#17324D", font=bold)
        draw.text((x + 12, y + 43), method.name[:28], fill="black", font=regular)
        draw.text((x + 12, y + 72), Path(method.file).name[:31], fill="#485563", font=regular)
    colors = {"calls": "#C0392B", "overrides": "#7D3C98", "field_producers": "#117864"}
    edge_count = 0
    for relation_name, color in colors.items():
        for source in method_ids:
            for target in relations[relation_name][source]:
                if target not in positions:
                    continue
                edge_count += 1
                start_x, start_y = positions[source]
                end_x, end_y = positions[target]
                draw.line((start_x, start_y, end_x, end_y), fill=color, width=3)
                arrow_x = start_x + 0.72 * (end_x - start_x)
                arrow_y = start_y + 0.72 * (end_y - start_y)
                angle = math.atan2(end_y - start_y, end_x - start_x)
                size = 12
                points = [
                    (arrow_x, arrow_y),
                    (arrow_x - size * math.cos(angle - 0.55), arrow_y - size * math.sin(angle - 0.55)),
                    (arrow_x - size * math.cos(angle + 0.55), arrow_y - size * math.sin(angle + 0.55)),
                ]
                draw.polygon(points, fill=color)
    draw.text((30, 28), f"Candidate relation graph — {edge_count} directed edges", fill="black", font=bold)
    draw.text((30, 720), "red=calls   purple=overrides   green=field data flow", fill="#485563", font=regular)
    path = destination / "candidate_relations.png"
    image.save(path)
    return str(path.resolve())


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def analyze_instance(row: dict, repository: Path, destination: Path) -> dict:
    destination.mkdir(parents=True, exist_ok=True)
    files, types, methods = extract_repository(repository)
    relations, file_edges, relation_stats = build_relations(files, types, methods)
    file_record = rank_files(files, types, methods, row["problem_statement"], file_edges)
    gold = map_gold(methods, row.get("patch", ""))
    file_record.update({
        "version": VERSION,
        "instance_id": row["instance_id"],
        "gold_files": gold["gold_files"],
        "file_count": len(files),
    })
    file_record["metrics"] = metrics(file_record["candidate_order"], gold["gold_files"])
    function_candidates = rank_functions(
        methods, row["problem_statement"], file_record["candidate_order"], relations,
    )
    function_labels = [str(item["label"]) for item in function_candidates]
    function_record = {
        "version": VERSION,
        "instance_id": row["instance_id"],
        "gold_methods": gold["gold_methods"],
        "file_topk": file_record["candidate_order"][:10],
        "function_space_size": len(function_candidates),
        "ranking_architecture": "hierarchical-compact-v2",
        "fusion_weights": {
            "semantic_score": 0.0,
            "exact_symbol": COMPACT_WEIGHTS["exact_symbol"],
            "identity_symbol": 0.0,
            "behavior": COMPACT_WEIGHTS["behavior"],
            "file_prior": COMPACT_WEIGHTS["file_prior"],
            "relation": 0.0,
            "issue_score": 0.0,
            "local_statement": 0.0,
            "semantic_neighbor": 0.0,
        },
        "ranked_candidates": function_candidates,
        "metrics": metrics(function_labels, gold["gold_methods"]),
    }
    image_dir = destination / "images"
    code_images = render_code_images(methods, function_candidates, image_dir)
    relation_image = render_relation_image(methods, function_candidates, relations, image_dir)
    local_graphs = [local_graph(method) for method in methods]
    repository_edges = {
        name: [[source, target] for source, targets in enumerate(rows) for target in sorted(targets)]
        for name, rows in relations.items()
        if name in {"calls", "overrides", "field_producers"}
    }
    repository_edges["file_relations"] = [list(value) for value in file_edges]
    bundle = {
        "version": "language-neutral-program-graph-v1",
        "language": "java",
        "instance_id": row["instance_id"],
        "methods": [
            {
                "label": method.label, "file": method.file, "qualname": method.qualname,
                "signature": method.signature, "start": method.start, "end": method.end,
                "lines": method.end - method.start + 1,
            }
            for method in methods
        ],
        "repository_graph": {"edges": repository_edges},
        "local_graphs": local_graphs,
        "statistics": {
            "files": len(files), "types": len(types), "methods": len(methods),
            "parse_error_files": sum(file.parse_error for file in files),
            "repository_edges": sum(len(value) for value in repository_edges.values()),
            "local_statement_nodes": sum(len(value["nodes"]) for value in local_graphs),
            "ast_edges": sum(len(value["ast_edges"]) for value in local_graphs),
            "cfg_edges": sum(len(value["cfg_edges"]) for value in local_graphs),
            "cdg_edges": sum(len(value["cdg_edges"]) for value in local_graphs),
            "ddg_edges": sum(len(value["ddg_edges"]) for value in local_graphs),
            **relation_stats,
        },
    }
    with gzip.open(destination / "graph_bundle.json.gz", "wt", encoding="utf-8", compresslevel=1) as handle:
        json.dump(bundle, handle, ensure_ascii=False, separators=(",", ":"))
    write_json(destination / "file_static_record.json", file_record)
    write_json(destination / "function_static_record.json", function_record)
    audit = {
        "instance_id": row["instance_id"],
        "repo": row["repo"],
        "base_commit": row["base_commit"],
        "summary": bundle["statistics"],
        "gold_mapping": gold,
        "file_metrics": file_record["metrics"],
        "function_metrics": function_record["metrics"],
        "file_top10": file_record["candidate_order"][:10],
        "function_top10": function_candidates[:10],
        "code_image_paths": code_images,
        "relation_image_path": relation_image,
        "api_calls": 0,
    }
    write_json(destination / "static_result.json", audit)
    return audit


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def command_normalize(args: argparse.Namespace) -> int:
    requested = set(args.instance_id or [])
    rows: list[dict] = []
    for path in args.input:
        for raw in read_jsonl(path):
            if requested and str(raw.get("instance_id")) not in requested:
                continue
            rows.append(normalize_row(raw))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    print(json.dumps({"normalized": len(rows), "output": str(args.output.resolve())}, ensure_ascii=False))
    return 0


def aggregate(records: list[dict], failures: list[dict]) -> dict:
    result = {
        "version": VERSION,
        "instances": len(records) + len(failures),
        "completed": len(records),
        "failures": failures,
        "api_calls": 0,
    }
    for level, key in (("file", "file_metrics"), ("function", "function_metrics")):
        evaluable = [record[key] for record in records if record[key]["evaluable"]]
        result[level] = {
            "evaluable": len(evaluable),
            **{
                metric: sum(float(value[metric]) for value in evaluable) / max(1, len(evaluable))
                for metric in ("top1", "top3", "top5", "top10", "top20", "top30", "map", "mrr")
            },
        }
    return result


def command_analyze(args: argparse.Namespace) -> int:
    requested = set(args.instance_id or [])
    rows = [row for row in read_jsonl(args.dataset) if not requested or row["instance_id"] in requested]
    if args.limit:
        rows = rows[:args.limit]
    records: list[dict] = []
    file_stage_records: list[dict] = []
    function_stage_records: list[dict] = []
    failures: list[dict] = []
    for position, row in enumerate(rows, 1):
        instance_dir = args.output_dir / row["instance_id"]
        result_path = instance_dir / "static_result.json"
        file_record_path = instance_dir / "file_static_record.json"
        function_record_path = instance_dir / "function_static_record.json"
        if args.resume and all(path.exists() for path in (result_path, file_record_path, function_record_path)):
            records.append(json.loads(result_path.read_text(encoding="utf-8")))
            file_stage_records.append(json.loads(file_record_path.read_text(encoding="utf-8")))
            function_stage_records.append(json.loads(function_record_path.read_text(encoding="utf-8")))
            print(f"[{position}/{len(rows)}] {row['instance_id']} resumed", flush=True)
            continue
        instance_repository = args.repo_root / row["instance_id"]
        commit_repository = (
            args.repo_root / "_c" / str(row["base_commit"])
        )
        project_repository = args.repo_root / str(row["repo"]).replace("/", "__")
        if instance_repository.exists():
            repository = instance_repository
        elif commit_repository.exists():
            repository = commit_repository
        else:
            repository = project_repository
        print(f"[{position}/{len(rows)}] {row['instance_id']} repo={repository}", flush=True)
        try:
            if not repository.exists():
                raise FileNotFoundError(f"repository snapshot is missing: {repository}")
            children = [path for path in repository.iterdir() if path.is_dir()]
            if len(children) == 1 and not any(repository.glob("*.java")) and not (repository / ".git").exists():
                repository = children[0]
            records.append(analyze_instance(row, repository, instance_dir))
            file_stage_records.append(json.loads((instance_dir / "file_static_record.json").read_text(encoding="utf-8")))
            function_stage_records.append(json.loads((instance_dir / "function_static_record.json").read_text(encoding="utf-8")))
        except Exception as error:
            failures.append({"instance_id": row["instance_id"], "error": f"{type(error).__name__}: {error}"})
            print(f"FAILED {row['instance_id']}: {error}", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "records.jsonl").write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )
    (args.output_dir / "file_records.jsonl").write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in file_stage_records),
        encoding="utf-8",
    )
    (args.output_dir / "function_records.jsonl").write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in function_stage_records),
        encoding="utf-8",
    )
    summary = aggregate(records, failures)
    write_json(args.output_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if not failures else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    normalize = subparsers.add_parser("normalize")
    normalize.add_argument("--input", type=Path, nargs="+", required=True)
    normalize.add_argument("--output", type=Path, required=True)
    normalize.add_argument("--instance-id", action="append")
    normalize.set_defaults(run=command_normalize)
    analyze = subparsers.add_parser("analyze")
    analyze.add_argument("--dataset", type=Path, required=True)
    analyze.add_argument("--repo-root", type=Path, required=True)
    analyze.add_argument("--output-dir", type=Path, required=True)
    analyze.add_argument("--instance-id", action="append")
    analyze.add_argument("--limit", type=int, default=0)
    analyze.add_argument("--resume", action="store_true")
    analyze.set_defaults(run=command_analyze)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    return int(args.run(args))


if __name__ == "__main__":
    raise SystemExit(main())
