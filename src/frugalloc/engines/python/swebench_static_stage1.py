#!/usr/bin/env python3
"""Prepare a test-free, method-level SWE-bench localization experiment.

The adapter intentionally does not read FAIL_TO_PASS, PASS_TO_PASS, or test_patch.
It ranks production functions from the issue text and static repository structure,
maps the developer patch to method-level ground truth, and renders candidate code.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import warnings
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Iterable

import pandas as pd
from PIL import Image, ImageDraw, ImageFont


HF_PARQUET_API = "https://huggingface.co/api/datasets/{dataset}/parquet"
STAGE1_VERSION = "swebench-static-multichannel-history-v7"
TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{1,}")
HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
FILE_HINT_RE = re.compile(r"(?<![A-Za-z0-9_])(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+\.py\b")
DOTTED_SYMBOL_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+\b")
EXCLUDED_PARTS = {
    ".git", ".github", ".tox", ".venv", "venv", "build", "dist", "docs",
    "doc", "examples", "example", "tests", "test", "testing", "benchmarks",
}
STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "when", "then",
    "into", "should", "would", "could", "does", "not", "are", "was", "were",
    "has", "have", "had", "but", "can", "using", "use", "used", "error",
    "issue", "bug", "expected", "actual", "instead", "return", "returns",
}


@dataclass
class Method:
    file: str
    qualname: str
    signature: str
    start: int
    end: int
    source: str
    calls: set[str] = field(default_factory=set)
    documentation: str = ""
    identifiers: tuple[str, ...] = ()
    dispatch_keys: tuple[str, ...] = ()
    attributes: tuple[str, ...] = ()
    semantic_keys: tuple[str, ...] = ()
    field_reads: tuple[str, ...] = ()
    field_writes: tuple[str, ...] = ()
    baseline_score: float = 0.0
    legacy_lexical_score: float = 0.0
    legacy_behavior_score: float = 0.0
    lexical_score: float = 0.0
    behavior_score: float = 0.0
    entity_score: float = 0.0
    file_score: float = 0.0
    graph_score: float = 0.0
    anchor_score: float = 0.0
    file_rank_score: float = 0.0
    local_score: float = 0.0
    hierarchical_score: float = 0.0
    history_score: float = 0.0
    stable_score: float = 0.0
    final_score: float = 0.0
    is_gold: bool = False

    @property
    def label(self) -> str:
        return f"{self.file}::{self.signature}"

    @property
    def lines(self) -> int:
        return self.end - self.start + 1

    @property
    def short_name(self) -> str:
        return self.qualname.rsplit(".", 1)[-1]

    @property
    def class_name(self) -> str:
        parts = self.qualname.split(".")
        return parts[-2] if len(parts) > 1 else ""


@dataclass(frozen=True)
class IssueSignals:
    title_tokens: tuple[str, ...]
    query_tokens: tuple[str, ...]
    behavior_tokens: tuple[str, ...]
    strong_symbols: frozenset[str]
    method_symbols: frozenset[str]
    qualified_symbols: frozenset[str]
    file_hints: frozenset[str]


@dataclass
class GraphRelations:
    callees: list[set[int]]
    callers: list[set[int]]
    same_class: list[set[int]]
    shared_state: list[set[int]]
    field_definers: list[set[int]]
    field_users: list[set[int]]


@dataclass
class HistoryEvidence:
    file_change_score: dict[str, float] = field(default_factory=dict)
    file_message_score: dict[str, float] = field(default_factory=dict)
    cochange: dict[str, dict[str, float]] = field(default_factory=dict)


def split_identifier(value: str) -> list[str]:
    pieces: list[str] = []
    for raw in TOKEN_RE.findall(value):
        for chunk in raw.split("_"):
            pieces.extend(CAMEL_RE.sub(" ", chunk).lower().split())
    return [p for p in pieces if len(p) > 1 and p not in STOPWORDS]


def query_tokens(problem: str) -> list[str]:
    return split_identifier(problem)


def issue_entities(problem: str) -> set[str]:
    entities = set()
    for token in TOKEN_RE.findall(problem):
        if "_" in token or any(c.isupper() for c in token[1:]):
            entities.add(token.lower())
    entities.update(match.group(1).lower() for match in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", problem))
    for token in re.findall(r"`([^`]+)`", problem):
        entities.update(x.lower() for x in TOKEN_RE.findall(token))
    return entities


def extract_behavior_text(problem: str) -> str:
    """Keep the title and behavior-bearing prose as a separate retrieval view."""
    prose = re.sub(r"```.*?```", " ", problem, flags=re.DOTALL)
    lines = [line.strip() for line in prose.splitlines() if line.strip()]
    if not lines:
        return problem
    selected = [lines[0].lstrip("# ")]
    active_section = False
    heading_terms = {
        "actual", "expected", "behavior", "behaviour", "outcome", "result",
        "problem", "symptom", "reproduction", "steps", "description",
    }
    signal_terms = {
        "fail", "fails", "failed", "failure", "incorrect", "wrong", "missing",
        "unexpected", "exception", "traceback", "raises", "raised", "returns",
        "instead", "regression", "cannot", "doesn't", "does not", "should",
    }
    for line in lines[1:]:
        normalized = line.lower().strip("# :")
        is_heading = line.startswith("#") or (len(normalized.split()) <= 5 and line.endswith(":"))
        if is_heading:
            active_section = any(term in normalized for term in heading_terms)
            continue
        lower = line.lower()
        if active_section or any(term in lower for term in signal_terms):
            selected.append(line)
    return "\n".join(selected)


def extract_issue_signals(problem: str) -> IssueSignals:
    nonempty = [line.strip() for line in problem.splitlines() if line.strip()]
    title = nonempty[0] if nonempty else problem
    # Entity extraction intentionally sees examples and tracebacks. Behavior
    # retrieval uses extract_behavior_text(), which keeps fenced code masked.
    inline_fragments = re.findall(r"(?<!`)`([^`\r\n]+)`(?!`)", problem)
    call_fragments = re.findall(
        r"\b([A-Za-z_][A-Za-z0-9_.]*)\s*\(",
        problem,
    )
    qualified = {
        match.lower() for match in DOTTED_SYMBOL_RE.findall(problem)
    }
    file_hints = {match.replace("\\", "/").lower() for match in FILE_HINT_RE.findall(problem)}

    strong: set[str] = set()
    method_symbols: set[str] = set()
    for fragment in [*inline_fragments, *call_fragments, *qualified]:
        strong.update(token.lower() for token in TOKEN_RE.findall(fragment))
    for fragment in call_fragments:
        method_symbols.add(fragment.rsplit(".", 1)[-1].lower())
    for fragment in inline_fragments:
        compact = fragment.strip().removesuffix("()")
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", compact):
            method_symbols.add(compact.lower())
    method_symbols.update(symbol.rsplit(".", 1)[-1] for symbol in qualified)
    method_symbols.difference_update({
        "all", "any", "len", "list", "dict", "set", "tuple", "str", "int",
        "float", "print", "range", "repr", "super",
    })
    strong.difference_update({"self", "cls", "args", "kwargs", "print", "len", "range", "str", "repr"})
    for token in TOKEN_RE.findall(title):
        if "_" in token or any(char.isupper() for char in token[1:]):
            strong.add(token.lower())
    for hint in file_hints:
        strong.update(token.lower() for token in TOKEN_RE.findall(hint))

    title_tokens = split_identifier(title)
    full_tokens = split_identifier(problem)
    behavior_tokens = split_identifier(extract_behavior_text(problem))
    operator_tokens: list[str] = []
    if "**" in problem:
        operator_tokens.extend(["power", "pow", "exponent"])
        if re.search(r"\*\*\s*\(?\s*1\s*/", problem):
            operator_tokens.extend(["root", "nth", "radical"])
    if "//" in problem:
        operator_tokens.extend(["floor", "divide", "division"])
    if "%" in problem:
        operator_tokens.extend(["modulo", "remainder"])
    if any(operator in problem for operator in ("==", "!=")):
        operator_tokens.extend(["equal", "equality", "compare"])
    weighted_query = full_tokens + title_tokens * 3
    weighted_query.extend(operator_tokens * 3)
    for symbol in strong:
        weighted_query.extend(split_identifier(symbol) * 2)
    return IssueSignals(
        title_tokens=tuple(title_tokens),
        query_tokens=tuple(weighted_query),
        behavior_tokens=tuple(behavior_tokens),
        strong_symbols=frozenset(strong),
        method_symbols=frozenset(method_symbols),
        qualified_symbols=frozenset(qualified),
        file_hints=frozenset(file_hints),
    )


def dotted_call_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = dotted_call_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return None


def module_dispatch_targets(tree: ast.Module) -> dict[str, set[str]]:
    """Resolve simple module-level tables that dispatch to function objects."""
    dispatch: dict[str, set[str]] = defaultdict(set)

    def function_refs(node: ast.AST) -> set[str]:
        refs: set[str] = set()
        if isinstance(node, (ast.Dict, ast.List, ast.Tuple, ast.Set)):
            values = node.values if isinstance(node, ast.Dict) else node.elts
            for value in values:
                name = dotted_call_name(value)
                if name:
                    refs.add(name)
        return refs

    for statement in tree.body:
        targets: list[ast.expr] = []
        value: ast.AST | None = None
        if isinstance(statement, ast.Assign):
            targets = statement.targets
            value = statement.value
        elif isinstance(statement, ast.AnnAssign):
            targets = [statement.target]
            value = statement.value
        if value is None:
            continue
        refs = function_refs(value)
        if not refs:
            continue
        for target in targets:
            name = dotted_call_name(target)
            if name:
                dispatch[name].update(refs)
    return dispatch


def module_dispatch_keys(tree: ast.Module) -> dict[str, set[str]]:
    """Map dispatch targets to the source-level keys that select them."""
    target_keys: dict[str, set[str]] = defaultdict(set)
    for statement in tree.body:
        value = statement.value if isinstance(statement, (ast.Assign, ast.AnnAssign)) else None
        if not isinstance(value, ast.Dict):
            continue
        for key, target in zip(value.keys, value.values):
            target_name = dotted_call_name(target)
            if not target_name or key is None:
                continue
            if isinstance(key, ast.Constant):
                key_text = str(key.value)
            else:
                key_text = ast.unparse(key)
            if key_text:
                target_keys[target_name.rsplit(".", 1)[-1]].add(key_text)
    return target_keys


def assignment_semantic_keys(statements: list[ast.stmt]) -> set[str]:
    """Collect class-level aliases and registry-like literal values."""
    keys: set[str] = set()

    def add_target(target: ast.expr) -> None:
        name = dotted_call_name(target)
        if name:
            keys.add(name.rsplit(".", 1)[-1])

    def add_value(value: ast.AST | None) -> None:
        if value is None:
            return
        for child in ast.walk(value):
            if isinstance(child, ast.Constant) and isinstance(child.value, (str, int)):
                text = str(child.value).strip()
                if 1 < len(text) <= 100:
                    keys.add(text)

    for statement in statements:
        if isinstance(statement, ast.Assign):
            for target in statement.targets:
                add_target(target)
            add_value(statement.value)
        elif isinstance(statement, ast.AnnAssign):
            add_target(statement.target)
            add_value(statement.value)
    return keys


class MethodVisitor(ast.NodeVisitor):
    def __init__(
        self,
        source_lines: list[str],
        rel_path: str,
        dispatch_targets: dict[str, set[str]] | None = None,
        dispatch_keys: dict[str, set[str]] | None = None,
    ) -> None:
        self.source_lines = source_lines
        self.rel_path = rel_path
        self.class_stack: list[str] = []
        self.class_semantic_stack: list[set[str]] = []
        self.function_depth = 0
        self.methods: list[Method] = []
        self.dispatch_targets = dispatch_targets or {}
        self.dispatch_keys = dispatch_keys or {}

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.class_stack.append(node.name)
        self.class_semantic_stack.append(assignment_semantic_keys(node.body))
        self.generic_visit(node)
        self.class_semantic_stack.pop()
        self.class_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node)

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        # Nested functions are included because SWE-bench patches occasionally edit them.
        names = self.class_stack + [node.name]
        qualname = ".".join(names)
        args = [a.arg for a in node.args.posonlyargs + node.args.args]
        if node.args.vararg:
            args.append("*" + node.args.vararg.arg)
        args.extend(a.arg for a in node.args.kwonlyargs)
        if node.args.kwarg:
            args.append("**" + node.args.kwarg.arg)
        signature = f"{qualname}({','.join(args)})"
        start = min([node.lineno] + [d.lineno for d in node.decorator_list])
        end = getattr(node, "end_lineno", node.lineno)
        source = "".join(self.source_lines[start - 1:end]).rstrip()
        calls = set()
        identifiers: set[str] = set()
        attributes: set[str] = set()
        field_reads: set[str] = set()
        field_writes: set[str] = set()
        semantic_keys = set().union(*self.class_semantic_stack) if self.class_semantic_stack else set()
        for child in ast.walk(node):
            if isinstance(child, ast.Name):
                identifiers.add(child.id)
            elif isinstance(child, ast.Attribute):
                identifiers.add(child.attr)
                if isinstance(child.value, ast.Name) and child.value.id in {"self", "cls"}:
                    attributes.add(child.attr)
                    if isinstance(child.ctx, ast.Store):
                        field_writes.add(child.attr)
                    else:
                        field_reads.add(child.attr)
            elif isinstance(child, ast.Constant) and isinstance(child.value, str):
                text = child.value.strip()
                if 1 < len(text) <= 100:
                    semantic_keys.add(text)
            if isinstance(child, ast.Call):
                call_name = dotted_call_name(child.func)
                if call_name:
                    calls.add(call_name)
                elif isinstance(child.func, ast.Subscript):
                    table = dotted_call_name(child.func.value)
                    if table in self.dispatch_targets:
                        calls.update(self.dispatch_targets[table])
        self.methods.append(Method(
            self.rel_path,
            qualname,
            signature,
            start,
            end,
            source,
            calls,
            ast.get_docstring(node, clean=False) or "",
            tuple(sorted(identifiers)),
            tuple(sorted(self.dispatch_keys.get(node.name, set()))),
            tuple(sorted(attributes)),
            tuple(sorted(semantic_keys)),
            tuple(sorted(field_reads)),
            tuple(sorted(field_writes)),
        ))

        self.function_depth += 1
        self.generic_visit(node)
        self.function_depth -= 1


def production_python_files(repo: Path) -> Iterable[Path]:
    for path in repo.rglob("*.py"):
        rel_parts = {p.lower() for p in path.relative_to(repo).parts}
        if rel_parts & EXCLUDED_PARTS:
            continue
        name = path.name.lower()
        if name in {"test.py", "tests.py"} or name.startswith("test_") or name.endswith("_test.py"):
            continue
        yield path


def extract_methods(repo: Path) -> list[Method]:
    methods: list[Method] = []
    for path in production_python_files(repo):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(text, filename=str(path))
        except (OSError, SyntaxError, ValueError):
            continue
        visitor = MethodVisitor(
            text.splitlines(keepends=True),
            path.relative_to(repo).as_posix(),
            module_dispatch_targets(tree),
            module_dispatch_keys(tree),
        )
        previous_limit = sys.getrecursionlimit()
        try:
            if previous_limit < 5000:
                sys.setrecursionlimit(5000)
            visitor.visit(tree)
        except RecursionError:
            continue
        finally:
            if sys.getrecursionlimit() != previous_limit:
                sys.setrecursionlimit(previous_limit)
        methods.extend(visitor.methods)
    return methods


def patch_changed_old_line_events(patch: str) -> dict[str, list[tuple[int, str]]]:
    """Return base-tree anchors while preserving whether a line was added or removed."""
    changed: dict[str, list[tuple[int, str]]] = defaultdict(list)
    current_file: str | None = None
    old_line = new_line = 0
    in_hunk = False
    for line in patch.splitlines():
        if line.startswith("+++ b/"):
            current_file = line[6:].strip()
            in_hunk = False
            continue
        match = HUNK_RE.match(line)
        if match:
            old_line = int(match.group(1))
            new_line = int(match.group(3))
            in_hunk = True
            continue
        if not in_hunk or not current_file or line.startswith("\\ No newline"):
            continue
        if line.startswith("-") and not line.startswith("---"):
            changed[current_file].append((old_line, "remove"))
            old_line += 1
        elif line.startswith("+") and not line.startswith("+++"):
            # Additions have no old line. Anchor them at the insertion point in the base tree.
            changed[current_file].append((max(1, old_line), "add"))
            new_line += 1
        else:
            old_line += 1
            new_line += 1
    return changed


def patch_added_old_line_texts(patch: str) -> dict[str, list[tuple[int, str]]]:
    """Return added source lines at their base-tree insertion positions.

    Unified diffs do not assign an old-tree line number to an addition. The
    hunk cursor therefore points to the position after the preceding base
    line. Keeping the added text lets gold mapping distinguish a body
    statement (indented inside an existing method) from a newly inserted
    sibling function at the same position.
    """
    added: dict[str, list[tuple[int, str]]] = defaultdict(list)
    current_file: str | None = None
    old_line = 0
    in_hunk = False
    for line in patch.splitlines():
        if line.startswith("+++ b/"):
            current_file = line[6:].strip()
            in_hunk = False
            continue
        match = HUNK_RE.match(line)
        if match:
            old_line = int(match.group(1))
            in_hunk = True
            continue
        if not in_hunk or not current_file or line.startswith("\\ No newline"):
            continue
        if line.startswith("+") and not line.startswith("+++"):
            added[current_file].append((max(1, old_line), line[1:]))
        elif line.startswith("-") and not line.startswith("---"):
            old_line += 1
        else:
            old_line += 1
    return added


def patch_changed_old_lines(patch: str) -> dict[str, set[int]]:
    return {
        file_name: {line for line, _ in events}
        for file_name, events in patch_changed_old_line_events(patch).items()
    }


def method_touched_by_patch(start: int, end: int, events: list[tuple[int, str]]) -> bool:
    """Map unambiguous base-tree edits without assigning new declarations to neighbors."""
    for line, kind in events:
        if kind == "remove" and start <= line <= end:
            return True
        # An insertion at the declaration line is normally a new decorator or
        # declaration before the method. Insertions inside the body anchor
        # strictly after the declaration and no later than the old method end.
        if kind == "add" and start < line <= end:
            return True
    return False


def mark_gold(methods: list[Method], patch: str) -> tuple[list[str], list[str]]:
    changed = patch_changed_old_line_events(patch)
    gold: list[str] = []
    mapped_files: set[str] = set()
    for method in methods:
        events = changed.get(method.file, [])
        if method_touched_by_patch(method.start, method.end, events):
            method.is_gold = True
            gold.append(method.label)
            mapped_files.add(method.file)
    unmapped = sorted(set(changed) - mapped_files)
    return sorted(set(gold)), unmapped


def bm25_component(
    counts: Counter[str],
    qcounts: Counter[str],
    document_frequency: Counter[str],
    document_count: int,
    average_length: float,
    qtf_cap: int = 3,
) -> float:
    doc_len = sum(counts.values())
    score = 0.0
    for token, qtf in qcounts.items():
        tf = counts[token]
        if not tf:
            continue
        df = document_frequency[token]
        idf = math.log(1.0 + (document_count - df + 0.5) / (df + 0.5))
        denom = tf + 1.5 * (1.0 - 0.75 + 0.75 * doc_len / max(1.0, average_length))
        score += idf * (tf * 2.5 / denom) * min(qtf_cap, qtf)
    return score


def collect_history_evidence(
    git_repo: Path,
    base_commit: str,
    problem: str,
    max_commits: int = 600,
) -> HistoryEvidence:
    """Mine only commits reachable from the pre-fix base commit."""
    if max_commits <= 0 or not (git_repo / ".git").exists():
        return HistoryEvidence()
    git_env = os.environ.copy()
    git_env["GIT_NO_LAZY_FETCH"] = "1"
    try:
        present = subprocess.run(
            ["git", "-C", str(git_repo), "cat-file", "-e", f"{base_commit}^{{commit}}"],
            env=git_env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return HistoryEvidence()
    if present.returncode != 0:
        return HistoryEvidence()
    command = [
        "git", "-C", str(git_repo), "log", base_commit,
        f"--max-count={max_commits}", "--date-order", "--no-renames",
        "--format=%x1e%H%x1f%ct%x1f%s", "--name-only", "--", "*.py",
    ]
    try:
        result = subprocess.run(command, env=git_env, capture_output=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return HistoryEvidence()
    if result.returncode != 0:
        return HistoryEvidence()

    output = (result.stdout or b"").decode("utf-8", errors="replace")
    commits: list[tuple[str, list[str]]] = []
    for record in output.split("\x1e"):
        lines = [line.strip() for line in record.splitlines() if line.strip()]
        if not lines:
            continue
        fields = lines[0].split("\x1f", 2)
        if len(fields) != 3:
            continue
        files = []
        for raw in lines[1:]:
            file_name = raw.replace("\\", "/")
            parts = {part.lower() for part in PurePosixPath(file_name).parts}
            if file_name.endswith(".py") and not parts.intersection(EXCLUDED_PARTS):
                files.append(file_name)
        if files:
            commits.append((fields[2], sorted(set(files))))
    if not commits:
        return HistoryEvidence()

    message_docs = [Counter(split_identifier(message)) for message, _ in commits]
    query = Counter(extract_issue_signals(problem).query_tokens)
    query_terms = set(query)
    message_df: Counter[str] = Counter()
    for doc in message_docs:
        message_df.update(set(doc).intersection(query_terms))
    avg_message = sum(sum(doc.values()) for doc in message_docs) / len(message_docs)

    change_scores: dict[str, float] = defaultdict(float)
    message_scores: dict[str, float] = defaultdict(float)
    cochange: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    bug_terms = {"fix", "fixed", "bug", "error", "failure", "regression", "incorrect", "crash"}
    for rank, ((message, files), doc) in enumerate(zip(commits, message_docs), start=1):
        decay = 1.0 / (1.0 + rank / 80.0)
        similarity = bm25_component(doc, query, message_df, len(message_docs), avg_message, qtf_cap=2)
        is_fix = bool(set(doc).intersection(bug_terms))
        for file_name in files:
            change_scores[file_name] += decay * (1.25 if is_fix else 1.0)
            message_scores[file_name] += decay * similarity
        if len(files) <= 20 and (similarity > 0 or rank <= 100):
            edge_weight = decay * (1.0 + min(3.0, similarity))
            for source in files:
                for target in files:
                    if source != target:
                        cochange[source][target] += edge_weight

    def normalize(values: dict[str, float]) -> dict[str, float]:
        maximum = max(values.values(), default=0.0)
        return {key: value / maximum for key, value in values.items()} if maximum else {}

    normalized_cochange = {
        source: normalize(dict(targets))
        for source, targets in cochange.items()
    }
    return HistoryEvidence(
        file_change_score=normalize(dict(change_scores)),
        file_message_score=normalize(dict(message_scores)),
        cochange=normalized_cochange,
    )


def entity_match_score(method: Method, signals: IssueSignals, problem_lower: str) -> float:
    score = 0.0
    short = method.short_name.lower()
    class_name = method.class_name.lower()
    qualname = method.qualname.lower()
    file_name = method.file.lower()
    basename = PurePosixPath(file_name).name
    stem = PurePosixPath(file_name).stem

    if short in signals.strong_symbols:
        score += 14.0
    if short in signals.method_symbols:
        score += 30.0
    if class_name and class_name in signals.strong_symbols:
        score += 8.0
        if short in {"eval", "__new__", "__init__", "parse", "serialize", "render"}:
            score += 8.0
    if stem in signals.strong_symbols:
        score += 5.0
    if any(symbol.endswith(qualname) or symbol.endswith(f"{class_name}.{short}") for symbol in signals.qualified_symbols):
        score += 18.0
    elif any(symbol.rsplit(".", 1)[-1] == short for symbol in signals.qualified_symbols):
        score += 7.0
    if any(file_name == hint or file_name.endswith("/" + hint) for hint in signals.file_hints):
        score += 24.0
    elif any(basename == PurePosixPath(hint).name for hint in signals.file_hints):
        score += 12.0
    if f"{short}(" in problem_lower:
        score += 5.0
    for dispatch_key in method.dispatch_keys:
        key = dispatch_key.lower()
        if len(key) == 1 and not key.isalnum():
            if key in problem_lower:
                score += 16.0
        elif re.search(rf"(?<![a-z0-9_]){re.escape(key)}(?![a-z0-9_])", problem_lower):
            score += 12.0
    return score


def build_typed_namespace_graph(methods: list[Method]) -> GraphRelations:
    callees = [set() for _ in methods]
    callers = [set() for _ in methods]
    same_class = [set() for _ in methods]
    shared_state = [set() for _ in methods]
    field_definers = [set() for _ in methods]
    field_users = [set() for _ in methods]
    by_short: dict[str, list[int]] = defaultdict(list)
    by_file_short: dict[tuple[str, str], list[int]] = defaultdict(list)
    by_class_short: dict[tuple[str, str], list[int]] = defaultdict(list)
    by_file_class: dict[tuple[str, str], list[int]] = defaultdict(list)
    by_state: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    by_field_read: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    by_field_write: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for idx, method in enumerate(methods):
        short = method.short_name
        by_short[short].append(idx)
        by_file_short[(method.file, short)].append(idx)
        if method.class_name:
            by_class_short[(method.class_name, short)].append(idx)
            by_file_class[(method.file, method.class_name)].append(idx)
            for attribute in method.attributes:
                by_state[(method.file, method.class_name, attribute)].append(idx)
            for attribute in method.field_reads:
                by_field_read[(method.file, method.class_name, attribute)].append(idx)
            for attribute in method.field_writes:
                by_field_write[(method.file, method.class_name, attribute)].append(idx)

    for indices in by_file_class.values():
        for idx in indices:
            same_class[idx].update(other for other in indices if other != idx)
    for indices in by_state.values():
        if 1 < len(indices) <= 30:
            for idx in indices:
                shared_state[idx].update(other for other in indices if other != idx)
    for key, readers in by_field_read.items():
        writers = by_field_write.get(key, [])
        if len(readers) + len(writers) > 40:
            continue
        for reader in readers:
            field_definers[reader].update(writer for writer in writers if writer != reader)
        for writer in writers:
            field_users[writer].update(reader for reader in readers if reader != writer)

    for idx, method in enumerate(methods):
        for call in method.calls:
            parts = call.split(".")
            short = parts[-1]
            targets: list[int] = []
            if len(parts) > 1 and parts[-2] in {"self", "cls"}:
                targets = by_file_short.get((method.file, short), [])
                if method.class_name:
                    matching_class = set(by_class_short.get((method.class_name, short), []))
                    targets = [target for target in targets if target in matching_class]
            elif len(parts) > 1 and parts[-2] == "super":
                # Base-class resolution needs the inheritance-aware pass.
                # Falling back to every same-file method with this name creates
                # false sibling/subclass call edges.
                targets = []
            elif len(parts) > 1:
                targets = by_class_short.get((parts[-2], short), [])
                if not targets:
                    targets = by_file_short.get((method.file, short), [])
            else:
                targets = by_file_short.get((method.file, short), [])
                if not targets and len(by_short.get(short, [])) == 1:
                    targets = by_short[short]
            for target in targets:
                if target == idx:
                    continue
                callees[idx].add(target)
                callers[target].add(idx)
    return GraphRelations(
        callees=callees,
        callers=callers,
        same_class=same_class,
        shared_state=shared_state,
        field_definers=field_definers,
        field_users=field_users,
    )


def build_namespace_graph(methods: list[Method]) -> list[set[int]]:
    """Backward-compatible undirected view used by existing callers and tests."""
    relations = build_typed_namespace_graph(methods)
    neighbors = []
    for idx in range(len(methods)):
        neighbors.append(relations.callees[idx] | relations.callers[idx])
    return neighbors


def rank_methods(
    methods: list[Method],
    problem: str,
    history: HistoryEvidence | None = None,
) -> list[Method]:
    if not methods:
        return []
    history = history or HistoryEvidence()
    signals = extract_issue_signals(problem)
    qcounts = Counter(signals.query_tokens)
    behavior_qcounts = Counter(signals.behavior_tokens)
    query_set = set(qcounts)
    problem_lower = problem.lower()

    header_docs: list[Counter[str]] = []
    body_docs: list[Counter[str]] = []
    path_docs: list[Counter[str]] = []
    name_docs: list[Counter[str]] = []
    documentation_docs: list[Counter[str]] = []
    identifier_docs: list[Counter[str]] = []
    method_df: Counter[str] = Counter()
    methods_by_file: dict[str, list[int]] = defaultdict(list)
    for idx, method in enumerate(methods):
        header = Counter(split_identifier(method.file + " " + method.qualname + " " + method.signature))
        body = Counter(split_identifier(method.source))
        path = Counter(split_identifier(method.file))
        name = Counter(split_identifier(method.qualname + " " + method.signature))
        documentation = Counter(split_identifier(method.documentation))
        identifiers = Counter(token for value in method.identifiers for token in split_identifier(value))
        header_docs.append(header)
        body_docs.append(body)
        path_docs.append(path)
        name_docs.append(name)
        documentation_docs.append(documentation)
        identifier_docs.append(identifiers)
        method_df.update((set(header) | set(body)) & query_set)
        methods_by_file[method.file].append(idx)

    method_count = len(methods)
    avg_header = sum(map(lambda doc: sum(doc.values()), header_docs)) / method_count
    avg_body = sum(map(lambda doc: sum(doc.values()), body_docs)) / method_count
    structured_docs = (path_docs, name_docs, documentation_docs, identifier_docs)
    structured_dfs = []
    structured_avgs = []
    for docs in structured_docs:
        doc_frequency: Counter[str] = Counter()
        for counts in docs:
            doc_frequency.update(set(counts).intersection(query_set))
        structured_dfs.append(doc_frequency)
        structured_avgs.append(sum(sum(doc.values()) for doc in docs) / method_count)
    legacy_query = query_tokens(problem)
    legacy_qcounts = Counter(legacy_query)
    legacy_query_set = set(legacy_query)
    legacy_docs = [
        Counter({token: count * 3 for token, count in header.items()}) + body
        for header, body in zip(header_docs, body_docs)
    ]
    legacy_df: Counter[str] = Counter()
    for counts in legacy_docs:
        legacy_df.update(set(counts) & legacy_query_set)
    avg_legacy = sum(sum(doc.values()) for doc in legacy_docs) / method_count
    legacy_entities = issue_entities(problem)
    title_set = set(signals.title_tokens)
    for idx, (method, header, body, legacy) in enumerate(zip(methods, header_docs, body_docs, legacy_docs)):
        legacy_bm25 = bm25_component(
            legacy, legacy_qcounts, legacy_df, method_count, avg_legacy, qtf_cap=2,
        )
        legacy_method_names = set(split_identifier(method.qualname))
        legacy_path_names = set(split_identifier(method.file))
        legacy_exact = len(legacy_entities & {token.lower() for token in TOKEN_RE.findall(method.signature)})
        method.baseline_score = (
            legacy_bm25
            + 3.0 * legacy_exact
            + 1.4 * len(legacy_query_set & legacy_method_names)
            + 0.6 * len(legacy_query_set & legacy_path_names)
            - 0.04 * math.log1p(method.lines / 80.0)
        )
        header_bm25 = bm25_component(header, qcounts, method_df, method_count, avg_header)
        body_bm25 = bm25_component(body, qcounts, method_df, method_count, avg_body)
        path_bm25, name_bm25, documentation_bm25, identifier_bm25 = [
            bm25_component(docs[idx], qcounts, doc_frequency, method_count, average)
            for docs, doc_frequency, average in zip(structured_docs, structured_dfs, structured_avgs)
        ]
        method_names = set(split_identifier(method.qualname))
        path_names = set(split_identifier(method.file))
        method.lexical_score = (
            0.8 * header_bm25
            + 1.35 * path_bm25
            + 2.8 * name_bm25
            + 0.75 * documentation_bm25
            + 0.45 * identifier_bm25
            + 0.35 * body_bm25
            + 2.0 * len(title_set & method_names)
            + 1.0 * len(title_set & path_names)
        )
        method.behavior_score = (
            0.6 * bm25_component(header, behavior_qcounts, method_df, method_count, avg_header)
            + 0.8 * bm25_component(body, behavior_qcounts, method_df, method_count, avg_body)
            + 1.0 * bm25_component(
                documentation_docs[idx], behavior_qcounts, structured_dfs[2], method_count, structured_avgs[2],
            )
        )
        method.legacy_lexical_score = (
            2.4 * header_bm25
            + 0.55 * body_bm25
            + 2.0 * len(title_set & method_names)
            + 1.0 * len(title_set & path_names)
        )
        method.legacy_behavior_score = (
            0.8 * bm25_component(header, behavior_qcounts, method_df, method_count, avg_header)
            + 1.1 * bm25_component(body, behavior_qcounts, method_df, method_count, avg_body)
        )
        method.entity_score = entity_match_score(method, signals, problem_lower)

    file_docs: dict[str, Counter[str]] = {}
    file_body_docs: dict[str, Counter[str]] = {}
    file_df: Counter[str] = Counter()
    for file_name, indices in methods_by_file.items():
        tokens = split_identifier(file_name) * 6
        body_counts: Counter[str] = Counter()
        for idx in indices:
            tokens.extend(split_identifier(methods[idx].qualname) * 2)
            body_counts.update(body_docs[idx])
        counts = Counter(tokens)
        body_counts = Counter({token: min(count, 8) for token, count in body_counts.items()})
        file_docs[file_name] = counts
        file_body_docs[file_name] = body_counts
        file_df.update((set(counts) | set(body_counts)) & query_set)
    file_count = max(1, len(file_docs))
    avg_file = sum(sum(doc.values()) for doc in file_docs.values()) / file_count
    avg_file_body = sum(sum(doc.values()) for doc in file_body_docs.values()) / file_count
    file_scores: dict[str, float] = {}
    for file_name, counts in file_docs.items():
        body_counts = file_body_docs[file_name]
        score = (
            2.0 * bm25_component(counts, qcounts, file_df, file_count, avg_file)
            + 0.65 * bm25_component(body_counts, qcounts, file_df, file_count, avg_file_body)
            + 0.45 * bm25_component(body_counts, behavior_qcounts, file_df, file_count, avg_file_body)
        )
        lower = file_name.lower()
        basename = PurePosixPath(lower).name
        for hint in signals.file_hints:
            if lower == hint or lower.endswith("/" + hint):
                score += 30.0
            elif basename == PurePosixPath(hint).name:
                score += 15.0
        file_scores[file_name] = score
        for idx in methods_by_file[file_name]:
            methods[idx].file_score = score
            methods[idx].history_score = (
                0.65 * history.file_message_score.get(file_name, 0.0)
                + 0.35 * history.file_change_score.get(file_name, 0.0)
            )

    baseline_order = sorted(
        range(method_count),
        key=lambda idx: (-methods[idx].baseline_score, methods[idx].file, methods[idx].start),
    )
    lexical_order = sorted(
        range(method_count),
        key=lambda idx: (
            -(methods[idx].lexical_score + methods[idx].behavior_score + methods[idx].entity_score),
            methods[idx].file,
            methods[idx].start,
        ),
    )
    behavior_order = sorted(
        range(method_count),
        key=lambda idx: (-methods[idx].behavior_score, methods[idx].file, methods[idx].start),
    )
    entity_order = sorted(
        (idx for idx, method in enumerate(methods) if method.entity_score > 0),
        key=lambda idx: (-methods[idx].entity_score, -methods[idx].lexical_score, methods[idx].file, methods[idx].start),
    )
    file_order = sorted(file_scores, key=lambda name: (-file_scores[name], name))
    local_orders = {
        file_name: sorted(
            indices,
            key=lambda idx: (
                -(methods[idx].lexical_score + methods[idx].behavior_score + methods[idx].entity_score),
                methods[idx].start,
            ),
        )
        for file_name, indices in methods_by_file.items()
    }
    hierarchy_order: list[int] = []
    for depth in range(5):
        for file_name in file_order[:20]:
            local = local_orders[file_name]
            if depth < len(local):
                hierarchy_order.append(local[depth])
    legacy_lexical_order = sorted(
        range(method_count),
        key=lambda idx: (
            -(methods[idx].legacy_lexical_score + methods[idx].legacy_behavior_score + methods[idx].entity_score),
            methods[idx].file,
            methods[idx].start,
        ),
    )
    legacy_behavior_order = sorted(
        range(method_count),
        key=lambda idx: (-methods[idx].legacy_behavior_score, methods[idx].file, methods[idx].start),
    )
    legacy_local_orders = {
        file_name: sorted(
            indices,
            key=lambda idx: (
                -(methods[idx].legacy_lexical_score + methods[idx].legacy_behavior_score + methods[idx].entity_score),
                methods[idx].start,
            ),
        )
        for file_name, indices in methods_by_file.items()
    }
    legacy_hierarchy_order: list[int] = []
    for depth in range(5):
        for file_name in file_order[:20]:
            local = legacy_local_orders[file_name]
            if depth < len(local):
                legacy_hierarchy_order.append(local[depth])

    relations = build_typed_namespace_graph(methods)
    seed_scores = [
        method.lexical_score + method.behavior_score + method.entity_score + 0.15 * method.file_score
        for method in methods
    ]
    seed_max = max(seed_scores) or 1.0
    propagated = [score / seed_max for score in seed_scores]
    for idx, method in enumerate(methods):
        callee_support = max((seed_scores[n] for n in relations.callers[idx]), default=0.0) / seed_max
        caller_support = max((seed_scores[n] for n in relations.callees[idx]), default=0.0) / seed_max
        class_support = max((seed_scores[n] for n in relations.same_class[idx]), default=0.0) / seed_max
        state_support = max((seed_scores[n] for n in relations.shared_state[idx]), default=0.0) / seed_max
        method.graph_score = max(
            callee_support,
            0.65 * caller_support,
            0.75 * state_support,
            0.30 * class_support,
        )

    # Public APIs named in an issue often delegate through more than one helper.
    # Propagate evidence for two hops, preserving call direction and using class
    # proximity only as weak support.
    for decay in (0.72, 0.48):
        previous = propagated
        propagated = list(previous)
        for idx in range(method_count):
            callee_support = max((previous[n] for n in relations.callers[idx]), default=0.0)
            caller_support = max((previous[n] for n in relations.callees[idx]), default=0.0)
            class_support = max((previous[n] for n in relations.same_class[idx]), default=0.0)
            state_support = max((previous[n] for n in relations.shared_state[idx]), default=0.0)
            propagated[idx] = max(
                previous[idx],
                decay * callee_support,
                decay * 0.65 * caller_support,
                decay * 0.75 * state_support,
                decay * 0.25 * class_support,
            )
    for idx, method in enumerate(methods):
        method.graph_score = max(method.graph_score, propagated[idx])

    # Expand explicit issue methods toward their implementation helpers. Calls
    # from public entry points to callees are stronger than reverse traversal.
    explicit_anchors = [
        idx for idx, method in enumerate(methods)
        if method.short_name.lower() in signals.method_symbols
        or any(
            symbol.endswith(method.qualname.lower())
            or symbol.endswith(f"{method.class_name.lower()}.{method.short_name.lower()}")
            for symbol in signals.qualified_symbols
        )
    ]
    explicit_anchors.sort(
        key=lambda idx: (-methods[idx].entity_score, -methods[idx].lexical_score, methods[idx].file, methods[idx].start),
    )
    for anchor in explicit_anchors[:12]:
        anchor_strength = 1.0 + min(1.0, methods[anchor].entity_score / 30.0)
        visited = {anchor}
        frontier = {anchor}
        for depth in range(1, 4):
            next_frontier: set[int] = set()
            for source in frontier:
                for target in relations.callees[source]:
                    if target not in visited:
                        methods[target].anchor_score = max(
                            methods[target].anchor_score,
                            anchor_strength / depth,
                        )
                        next_frontier.add(target)
                if depth == 1:
                    for target in relations.shared_state[source]:
                        if target not in visited:
                            methods[target].anchor_score = max(
                                methods[target].anchor_score,
                                0.8 * anchor_strength,
                            )
                            next_frontier.add(target)
                    for target in relations.callers[source]:
                        if target not in visited:
                            methods[target].anchor_score = max(
                                methods[target].anchor_score,
                                0.45 * anchor_strength,
                            )
                            next_frontier.add(target)
            visited.update(next_frontier)
            frontier = next_frontier
            if not frontier:
                break
    anchor_order = sorted(
        (idx for idx, method in enumerate(methods) if method.anchor_score > 0),
        key=lambda idx: (
            -methods[idx].anchor_score,
            -methods[idx].graph_score,
            -methods[idx].lexical_score,
            methods[idx].file,
            methods[idx].start,
        ),
    )
    graph_order = sorted(
        (idx for idx, method in enumerate(methods) if method.graph_score > 0),
        key=lambda idx: (-methods[idx].graph_score, -seed_scores[idx], methods[idx].file, methods[idx].start),
    )

    rank_maps = []
    for order in (lexical_order, entity_order, behavior_order, hierarchy_order, graph_order, anchor_order):
        rank_maps.append({idx: rank for rank, idx in enumerate(order, start=1)})
    weights = (1.0, 3.0, 1.1, 1.8, 0.9, 1.6)
    offsets = (30.0, 12.0, 30.0, 24.0, 24.0, 12.0)
    for idx, method in enumerate(methods):
        fused = sum(
            weight / (offset + rank_map[idx])
            for weight, offset, rank_map in zip(weights, offsets, rank_maps)
            if idx in rank_map
        )
        method.final_score = fused - 0.0002 * math.log1p(method.lines / 80.0)

    baseline_ranks = {idx: rank for rank, idx in enumerate(baseline_order, start=1)}
    for idx, method in enumerate(methods):
        method.final_score += 4.0 / (20.0 + baseline_ranks[idx])
    stable_rank_maps = [
        {idx: rank for rank, idx in enumerate(order, start=1)}
        for order in (
            legacy_lexical_order,
            entity_order,
            legacy_behavior_order,
            legacy_hierarchy_order,
            graph_order,
        )
    ]
    for idx, method in enumerate(methods):
        method.stable_score = sum(
            weight / (offset + rank_map[idx])
            for weight, offset, rank_map in zip(
                (1.0, 3.0, 1.1, 1.8, 0.9),
                (30.0, 12.0, 30.0, 24.0, 24.0),
                stable_rank_maps,
            )
            if idx in rank_map
        )
        method.stable_score += 4.0 / (20.0 + baseline_ranks[idx])
    enhanced_order = sorted(
        range(method_count),
        key=lambda idx: (-methods[idx].final_score, methods[idx].file, methods[idx].start),
    )
    if signals.file_hints or signals.qualified_symbols:
        stable_head = 8
    elif signals.method_symbols:
        stable_head = 6
    else:
        stable_head = 5
    stable_enhanced_order = sorted(
        range(method_count),
        key=lambda idx: (-methods[idx].stable_score, methods[idx].file, methods[idx].start),
    )
    stable_order = list(baseline_order[:stable_head])
    stable_seen = set(stable_order)
    stable_order.extend(idx for idx in stable_enhanced_order if idx not in stable_seen)

    # Rank files through independent evidence views. This prevents a large file
    # with many weak body matches from winning only because it contributes more
    # methods, while retaining explicit path evidence when the issue provides it.
    file_view_specs: list[tuple[list[str], float, float]] = [
        (sorted(file_scores, key=lambda name: (-file_scores[name], name)), 1.4, 10.0),
        (sorted(
            methods_by_file,
            key=lambda name: (-max(methods[idx].baseline_score for idx in methods_by_file[name]), name),
        ), 1.0, 16.0),
        (sorted(
            methods_by_file,
            key=lambda name: (
                -max(
                    methods[idx].lexical_score + methods[idx].behavior_score + methods[idx].entity_score
                    for idx in methods_by_file[name]
                ),
                name,
            ),
        ), 1.4, 12.0),
    ]
    if any(method.entity_score > 0 for method in methods):
        file_view_specs.append((sorted(
            methods_by_file,
            key=lambda name: (-max(methods[idx].entity_score for idx in methods_by_file[name]), name),
        ), 2.2, 6.0))
    if history.file_message_score:
        file_view_specs.append((sorted(
            methods_by_file,
            key=lambda name: (-history.file_message_score.get(name, 0.0), name),
        ), 1.3, 10.0))
    if history.file_change_score:
        file_view_specs.append((sorted(
            methods_by_file,
            key=lambda name: (-history.file_change_score.get(name, 0.0), name),
        ), 0.55, 18.0))

    seed_file_order = file_view_specs[0][0]
    seed_file_strength = {
        file_name: 1.0 / (8.0 + rank)
        for rank, file_name in enumerate(seed_file_order, start=1)
    }
    cochange_support: dict[str, float] = defaultdict(float)
    for source, targets in history.cochange.items():
        source_strength = seed_file_strength.get(source, 0.0)
        if not source_strength:
            continue
        for target, edge_weight in targets.items():
            if target in methods_by_file:
                cochange_support[target] = max(
                    cochange_support[target], source_strength * edge_weight,
                )
    if cochange_support:
        file_view_specs.append((sorted(
            methods_by_file,
            key=lambda name: (-cochange_support.get(name, 0.0), name),
        ), 0.75, 16.0))

    file_rank_maps = [
        ({name: rank for rank, name in enumerate(order, start=1)}, weight, offset)
        for order, weight, offset in file_view_specs
    ]
    file_rank_scores: dict[str, float] = {}
    for file_name in methods_by_file:
        file_rank_scores[file_name] = sum(
            weight / (offset + ranks[file_name])
            for ranks, weight, offset in file_rank_maps
        )
    hierarchical_file_order = sorted(
        methods_by_file,
        key=lambda name: (-file_rank_scores[name], -file_scores[name], name),
    )
    hierarchical_file_ranks = {
        name: rank for rank, name in enumerate(hierarchical_file_order, start=1)
    }

    # Rank methods locally inside each file. Local ranking makes helper methods
    # reachable even when globally common API names dominate the method list.
    local_rank_by_method: dict[int, int] = {}
    hierarchical_local_orders: dict[str, list[int]] = {}
    for file_name, indices in methods_by_file.items():
        local_view_specs: list[tuple[list[int], float, float]] = [
            (sorted(indices, key=lambda idx: (-methods[idx].baseline_score, methods[idx].start)), 1.0, 8.0),
            (sorted(
                indices,
                key=lambda idx: (
                    -(methods[idx].lexical_score + methods[idx].behavior_score + methods[idx].entity_score),
                    methods[idx].start,
                ),
            ), 2.0, 6.0),
            (sorted(indices, key=lambda idx: (-methods[idx].graph_score, methods[idx].start)), 1.5, 7.0),
        ]
        if any(methods[idx].anchor_score > 0 for idx in indices):
            local_view_specs.append((
                sorted(indices, key=lambda idx: (-methods[idx].anchor_score, methods[idx].start)),
                1.8,
                5.0,
            ))
        if any(methods[idx].entity_score > 0 for idx in indices):
            local_view_specs.append((
                sorted(indices, key=lambda idx: (-methods[idx].entity_score, methods[idx].start)),
                2.4,
                4.0,
            ))
        view_ranks = [
            ({idx: rank for rank, idx in enumerate(order, start=1)}, weight, offset)
            for order, weight, offset in local_view_specs
        ]
        for idx in indices:
            methods[idx].local_score = sum(
                weight / (offset + ranks[idx])
                for ranks, weight, offset in view_ranks
            )
        local_order = sorted(
            indices,
            key=lambda idx: (-methods[idx].local_score, -methods[idx].entity_score, methods[idx].start),
        )
        hierarchical_local_orders[file_name] = local_order
        for rank, idx in enumerate(local_order, start=1):
            local_rank_by_method[idx] = rank

    for idx, method in enumerate(methods):
        file_rank = hierarchical_file_ranks[method.file]
        local_rank = local_rank_by_method[idx]
        method.file_rank_score = file_rank_scores[method.file]
        method.hierarchical_score = (
            2.8 / (8.0 + file_rank)
            + 2.2 / (4.0 + local_rank)
            + 0.18 * method.graph_score
        )
        method.final_score = method.hierarchical_score + 0.45 * method.final_score

    hierarchical_order = sorted(
        range(method_count),
        key=lambda idx: (
            -methods[idx].final_score,
            hierarchical_file_ranks[methods[idx].file],
            local_rank_by_method[idx],
            methods[idx].start,
        ),
    )

    # Spend part of Top20 on file breadth and let the fused score spend the rest
    # on deeper methods. Strong path/symbol evidence narrows the breadth so that
    # more helpers from the leading files can be inspected.
    if signals.file_hints:
        breadth = 4
    elif signals.qualified_symbols:
        breadth = 6
    elif signals.method_symbols:
        breadth = 8
    else:
        breadth = 10
    # Keep Top20 governed by the stable multi-view fusion. Exploration expands
    # the pool after Top20 and therefore cannot evict an already strong method.
    selected = list(stable_order[:20])
    selected_set = set(selected)
    file_anchors = [
        hierarchical_local_orders[file_name][0]
        for file_name in hierarchical_file_order[:breadth]
        if hierarchical_local_orders[file_name]
    ]
    tail_order = anchor_order + hierarchical_order + file_anchors
    for idx in tail_order:
        if len(selected_set) >= 20:
            break
        if idx not in selected_set:
            selected.append(idx)
            selected_set.add(idx)
    expansion_order: list[int] = list(stable_order[20:50])
    for depth in range(15):
        for file_name in hierarchical_file_order[:3]:
            local = hierarchical_local_orders[file_name]
            if depth < len(local):
                expansion_order.append(local[depth])
    for depth in range(5):
        for file_name in hierarchical_file_order[:10]:
            local = hierarchical_local_orders[file_name]
            if depth < len(local):
                expansion_order.append(local[depth])
    expansion_order.extend(hierarchical_order)
    seen = set(selected_set)
    remainder = []
    for idx in expansion_order:
        if idx not in seen:
            remainder.append(idx)
            seen.add(idx)
    preliminary = selected + remainder
    confirmation_pool = preliminary[:100]
    fixed_head = list(stable_order[:10])
    fixed_set = set(fixed_head)
    metric_getters = [
        lambda idx: methods[idx].stable_score,
        lambda idx: methods[idx].graph_score,
        lambda idx: methods[idx].local_score,
    ]
    if any(methods[idx].history_score > 0 for idx in confirmation_pool):
        metric_getters.append(lambda idx: methods[idx].history_score)
    confirmation_rank_maps = []
    for getter in metric_getters:
        order = sorted(
            confirmation_pool,
            key=lambda idx: (-getter(idx), methods[idx].file, methods[idx].start),
        )
        confirmation_rank_maps.append({idx: rank for rank, idx in enumerate(order, start=1)})
    confirmation_tail = [idx for idx in confirmation_pool if idx not in fixed_set]
    confirmation_tail.sort(
        key=lambda idx: (
            -sum(1.0 / (60.0 + ranks[idx]) for ranks in confirmation_rank_maps),
            -methods[idx].stable_score,
            methods[idx].file,
            methods[idx].start,
        ),
    )
    confirmed = fixed_head + confirmation_tail[:10]
    confirmed_set = set(confirmed)
    final_remainder = [idx for idx in preliminary if idx not in confirmed_set]
    return [methods[idx] for idx in confirmed + final_remainder]


def run_git(args: list[str], cwd: Path | None = None, attempts: int = 3) -> None:
    last_error = ""
    for attempt in range(1, attempts + 1):
        result = subprocess.run(
            ["git", "-c", "http.version=HTTP/1.1", *args],
            cwd=cwd,
            text=True,
            capture_output=True,
        )
        if result.returncode == 0:
            return
        last_error = result.stderr.strip() or result.stdout.strip()
        if attempt < attempts:
            time.sleep(3 * attempt)
    raise RuntimeError(last_error)


def download_commit_snapshot(repo_slug: str, commit: str, cache_root: Path) -> Path:
    import requests

    repo_key = hashlib.sha1(repo_slug.encode("utf-8")).hexdigest()[:10]
    snapshot = cache_root.parent / "swb_snapshots" / repo_key / commit
    marker = snapshot / ".snapshot_complete"
    if marker.exists():
        return snapshot

    snapshot.parent.mkdir(parents=True, exist_ok=True)
    archive = snapshot.parent / f"{commit}.zip"
    url = f"https://codeload.github.com/{repo_slug}/zip/{commit}"
    last_error = ""
    for attempt in range(1, 5):
        try:
            with requests.get(url, stream=True, timeout=(30, 180)) as response:
                response.raise_for_status()
                with archive.open("wb") as handle:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            handle.write(chunk)
            break
        except Exception as exc:
            last_error = str(exc)
            archive.unlink(missing_ok=True)
            if attempt < 4:
                time.sleep(3 * attempt)
    else:
        raise RuntimeError(f"Could not download {url}: {last_error}")

    temp_dir = snapshot.parent / f".{commit}.extracting"
    if temp_dir.exists():
        shutil.rmtree(temp_dir)
    temp_dir.mkdir()
    try:
        with zipfile.ZipFile(archive) as bundle:
            root = temp_dir.resolve()
            for member in bundle.infolist():
                destination = (temp_dir / member.filename).resolve()
                if destination != root and root not in destination.parents:
                    raise RuntimeError(f"Unsafe archive member: {member.filename}")
                parts = PurePosixPath(member.filename).parts
                source_parts = parts[1:]
                if (
                    member.is_dir()
                    or not source_parts
                    or not source_parts[-1].endswith(".py")
                    or any(part.lower() in EXCLUDED_PARTS for part in source_parts[:-1])
                ):
                    continue
                target = temp_dir.joinpath(*parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(member) as source, target.open("wb") as destination_file:
                    shutil.copyfileobj(source, destination_file)
        children = [path for path in temp_dir.iterdir() if path.is_dir()]
        if len(children) != 1:
            raise RuntimeError(f"Unexpected archive layout for {repo_slug}@{commit}")
        if snapshot.exists():
            shutil.rmtree(snapshot)
        for move_attempt in range(1, 6):
            try:
                children[0].replace(snapshot)
                break
            except PermissionError:
                if move_attempt < 5:
                    time.sleep(move_attempt)
        else:
            shutil.copytree(children[0], snapshot)
        marker.touch()
    finally:
        archive.unlink(missing_ok=True)
        if temp_dir.exists():
            shutil.rmtree(temp_dir)
    return snapshot


def ensure_checkout(repo_slug: str, commit: str, cache_root: Path) -> Path:
    return download_commit_snapshot(repo_slug, commit, cache_root)


def dataset_frame(dataset: str, split: str, cache_dir: Path) -> pd.DataFrame:
    import requests

    dataset_cache = cache_dir / dataset.replace("/", "__") / split
    dataset_cache.mkdir(parents=True, exist_ok=True)
    cached = sorted(dataset_cache.glob("*.parquet"))
    if cached:
        return pd.concat([pd.read_parquet(path) for path in cached], ignore_index=True)

    response = requests.get(
        HF_PARQUET_API.format(dataset=dataset),
        headers={"User-Agent": "swebench-visual-fl/1.0"},
        timeout=60,
    )
    if response.ok:
        mapping = response.json()
        urls = mapping.get("default", {}).get(split, [])
    else:
        # Hugging Face's metadata endpoint occasionally returns a transient 400,
        # while the stable first-shard URL remains available.
        urls = [f"https://huggingface.co/api/datasets/{dataset}/parquet/default/{split}/0.parquet"]
    if not urls:
        raise ValueError(f"No default/{split} parquet found for {dataset}")
    frames = []
    for index, url in enumerate(urls):
        local = dataset_cache / f"{index}.parquet"
        if not local.exists() or local.stat().st_size == 0:
            download = requests.get(url, headers={"User-Agent": "swebench-visual-fl/1.0"}, timeout=180)
            download.raise_for_status()
            local.write_bytes(download.content)
        frames.append(pd.read_parquet(local))
    return pd.concat(frames, ignore_index=True)


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    from _release_paths import configured_fonts, fallback_fonts
    candidates = configured_fonts(bold) + [
        Path("C:/Windows/Fonts/consolab.ttf" if bold else "C:/Windows/Fonts/consola.ttf"),
        Path("C:/Windows/Fonts/DejaVuSansMono-Bold.ttf" if bold else "C:/Windows/Fonts/DejaVuSansMono.ttf"),
    ]
    candidates += fallback_fonts(bold)
    for candidate in candidates:
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size)
    return ImageFont.load_default()


def wrap_code_line(line: str, width: int = 108) -> list[str]:
    expanded = line.expandtabs(4)
    if len(expanded) <= width:
        return [expanded]
    indent = len(expanded) - len(expanded.lstrip())
    prefix = " " * min(indent + 4, 24)
    parts = [expanded[:width]]
    rest = expanded[width:]
    while rest:
        take = max(20, width - len(prefix))
        parts.append(prefix + rest[:take])
        rest = rest[take:]
    return parts


def render_candidates(methods: list[Method], problem: str, output: Path, render_k: int, compression: int) -> None:
    normal = load_font(18)
    bold = load_font(19, bold=True)
    small = load_font(16)
    line_height = 24
    card_width = 1120
    padding = 18
    # Highlight exact explicit entities only. Splitting resolve_redirects into
    # generic words such as "redirect" would color most of a networking method.
    entities = issue_entities(problem)
    preferred = {e for e in entities if "_" in e or e.endswith(("error", "exception"))}
    highlight_entities = preferred or entities

    cards: list[tuple[int, Method, list[str], int]] = []
    for rank, method in enumerate(methods[:render_k], 1):
        lines: list[str] = []
        for source_line in method.source.splitlines() or [method.signature]:
            lines.extend(wrap_code_line(source_line))
        height = 82 + line_height * len(lines)
        cards.append((rank, method, lines, height))

    columns: list[list[tuple[int, Method, list[str], int]]] = [[], [], []]
    heights = [20, 20, 20]
    for card in cards:
        column = min(range(3), key=lambda i: heights[i])
        columns[column].append(card)
        heights[column] += card[3] + 16

    canvas = Image.new("RGB", (card_width * 3 + 80, max(heights) + 30), "#f5f7fa")
    draw = ImageDraw.Draw(canvas)
    for col_idx, column in enumerate(columns):
        x = 20 + col_idx * (card_width + 20)
        y = 20
        for rank, method, lines, height in column:
            draw.rounded_rectangle((x, y, x + card_width, y + height), radius=8, fill="white", outline="#9aa9ba", width=2)
            draw.rectangle((x + 2, y + 2, x + card_width - 2, y + 49), fill="#e7f1fb")
            draw.text((x + padding, y + 12), f"C{rank}  {method.signature}", font=bold, fill="#123d63")
            draw.text((x + padding, y + 53), f"{method.file}:{method.start}-{method.end}", font=small, fill="#52606d")
            code_y = y + 80
            for code_line in lines:
                line_terms = {x.lower() for x in TOKEN_RE.findall(code_line)}
                if highlight_entities & line_terms:
                    draw.rectangle((x + 9, code_y - 1, x + card_width - 9, code_y + line_height - 1), fill="#fff3bf")
                draw.text((x + padding, code_y), code_line, font=normal, fill="#1f2933")
                code_y += line_height
            y += height + 16

    if compression > 1:
        canvas = canvas.resize((max(1, canvas.width // compression), max(1, canvas.height // compression)), Image.Resampling.LANCZOS)
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, optimize=True)


def write_stage2_prompt(problem: str, ranked: list[Method], render_k: int, output: Path) -> None:
    candidates = []
    for rank, method in enumerate(ranked, 1):
        visibility = "BODY" if rank <= render_k else "SIGNATURE"
        candidates.append(f"C{rank} [{visibility}] {method.label}")
    prompt = f"""Rank production-method candidates for issue localization.

Issue description:
{problem.strip()}

Candidate prior:
C1-C{len(ranked)} are ordered by static issue-code and call-relation evidence. Treat the order as a weak prior only.
[BODY] means the complete method body is shown in the attached code image.
[SIGNATURE] means the body was omitted to reduce visual cost; the method remains selectable.

Candidates:
{chr(10).join(candidates)}

Decision criterion:
Use only the supplied issue and code evidence. Do not use known patches, repository history, tests, or external memory.
Prefer the method where the smallest plausible source edit would resolve the described issue.
Distinguish the method that creates the incorrect value or missing state change from callers that merely propagate it.
Do not invent implementation details for [SIGNATURE] candidates.

Return exactly five distinct candidate IDs ordered from most to least likely. Use only IDs C1-C{len(ranked)}.
Return JSON only:
{{"ranked_candidate_ids":["C?","C?","C?","C?","C?"],"evidence":["C?: short evidence","C?: short evidence","C?: short evidence","C?: short evidence","C?: short evidence"]}}
"""
    output.write_text(prompt, encoding="utf-8")


def process_instance(row: pd.Series, args: argparse.Namespace) -> dict:
    instance_id = str(row["instance_id"])
    instance_dir = args.output_dir / instance_id
    instance_dir.mkdir(parents=True, exist_ok=True)
    repo = ensure_checkout(str(row["repo"]), str(row["base_commit"]), args.repo_cache)
    methods = extract_methods(repo)
    gold, unmapped = mark_gold(methods, str(row["patch"]))
    git_repo = args.repo_cache / str(row["repo"]).replace("/", "__")
    history = collect_history_evidence(
        git_repo,
        str(row["base_commit"]),
        str(row["problem_statement"]),
        0 if args.no_history else args.history_commits,
    )
    ranked_all = rank_methods(methods, str(row["problem_statement"]), history)
    ranked = ranked_all[: args.top_k]

    with (instance_dir / "candidates.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "candidate_id", "final_rank", "method", "file", "start", "end", "lines",
            "baseline_score", "legacy_lexical_score", "legacy_behavior_score", "lexical_score", "behavior_score",
            "entity_score", "file_score", "graph_score", "anchor_score",
            "file_rank_score", "local_score", "hierarchical_score", "history_score", "stable_score", "final_score", "is_gold",
        ])
        writer.writeheader()
        for rank, method in enumerate(ranked, 1):
            writer.writerow({
                "candidate_id": f"C{rank}", "final_rank": rank, "method": method.label,
                "file": method.file, "start": method.start, "end": method.end, "lines": method.lines,
                "baseline_score": f"{method.baseline_score:.6f}",
                "legacy_lexical_score": f"{method.legacy_lexical_score:.6f}",
                "legacy_behavior_score": f"{method.legacy_behavior_score:.6f}",
                "lexical_score": f"{method.lexical_score:.6f}", "behavior_score": f"{method.behavior_score:.6f}",
                "entity_score": f"{method.entity_score:.6f}",
                "file_score": f"{method.file_score:.6f}", "graph_score": f"{method.graph_score:.6f}",
                "anchor_score": f"{method.anchor_score:.6f}",
                "file_rank_score": f"{method.file_rank_score:.6f}", "local_score": f"{method.local_score:.6f}",
                "hierarchical_score": f"{method.hierarchical_score:.6f}",
                "history_score": f"{method.history_score:.6f}", "stable_score": f"{method.stable_score:.6f}",
                "final_score": f"{method.final_score:.6f}", "is_gold": int(method.is_gold),
            })

    (instance_dir / "issue.txt").write_text(str(row["problem_statement"]), encoding="utf-8")
    (instance_dir / "gold_methods.json").write_text(json.dumps({
        "gold_methods": gold, "unmapped_patch_files": unmapped,
        "candidate_gold_ids": [f"C{i}" for i, m in enumerate(ranked, 1) if m.is_gold],
    }, indent=2), encoding="utf-8")
    if not args.skip_render:
        render_candidates(ranked, str(row["problem_statement"]), instance_dir / "images" / "candidate_code.png", args.render_k, args.compression)
        write_stage2_prompt(str(row["problem_statement"]), ranked, args.render_k, instance_dir / "stage2_prompt.txt")

    evaluation_ks = [1, 3, 5, 10, 20]
    evaluation_ks.extend(k for k in (30, 50) if args.top_k >= k)
    top_hits = {f"stage1_top{k}_hit": int(any(m.is_gold for m in ranked[:k])) for k in evaluation_ks}
    summary = {
        "instance_id": instance_id, "repo": str(row["repo"]), "base_commit": str(row["base_commit"]),
        "stage1_version": STAGE1_VERSION,
        "method_count": len(methods), "gold_method_count": len(gold), "unmapped_patch_file_count": len(unmapped),
        "history_available": int(bool(history.file_change_score)),
        **top_hits,
    }
    (instance_dir / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="SWE-bench/SWE-bench_Lite")
    parser.add_argument("--split", default="test")
    parser.add_argument("--instances", nargs="*", help="Exact instance IDs. Omit to use dataset order.")
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--render-k", type=int, default=15)
    parser.add_argument("--compression", type=int, choices=(1, 2, 4), default=2)
    parser.add_argument("--repo-cache", type=Path, default=Path(".cache/frugalloc/repos"))
    parser.add_argument("--dataset-cache", type=Path, default=Path(".cache/frugalloc/datasets"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--force", action="store_true", help="Rebuild instances that already have a manifest.")
    parser.add_argument("--skip-render", action="store_true", help="Skip Stage 2 image and prompt generation.")
    parser.add_argument("--history-commits", type=int, default=600)
    parser.add_argument("--no-history", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.render_k > args.top_k:
        raise ValueError("--render-k cannot exceed --top-k")
    frame = dataset_frame(args.dataset, args.split, args.dataset_cache)
    if args.instances:
        wanted = set(args.instances)
        frame = frame[frame["instance_id"].isin(wanted)]
        missing = wanted - set(frame["instance_id"])
        if missing:
            raise ValueError(f"Unknown instance IDs: {sorted(missing)}")
    frame = frame.head(args.limit) if args.limit > 0 else frame
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for position, (_, row) in enumerate(frame.iterrows(), start=1):
        instance_dir = args.output_dir / str(row["instance_id"])
        manifest = instance_dir / "manifest.json"
        if manifest.exists() and not args.force:
            print(f"[{position}/{len(frame)}] {row['instance_id']} (cached)", flush=True)
            summaries.append(json.loads(manifest.read_text(encoding="utf-8")))
            continue
        print(f"[{position}/{len(frame)}] {row['instance_id']}", flush=True)
        summaries.append(process_instance(row, args))
    pd.DataFrame(summaries).to_csv(args.output_dir / "stage1_summary.csv", index=False)
    config = vars(args).copy()
    config.update({
        "repo_cache": str(args.repo_cache), "dataset_cache": str(args.dataset_cache),
        "output_dir": str(args.output_dir), "uses_trigger_tests": False, "uses_coverage": False,
        "stage1_version": STAGE1_VERSION,
    })
    (args.output_dir / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Prepared {len(summaries)} instances in {args.output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
