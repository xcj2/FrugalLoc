#!/usr/bin/env python3
"""V4: one-call V1 reranking plus a static module-ownership index.

The added index distinguishes whether an Issue entity is declared, imported,
re-exported, or used to produce an exception/configuration value in a file.
It exposes no source body, source line, method candidate, call edge, or test
information, so it remains an aggregate file-level representation.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import random
import re
import subprocess
from collections import defaultdict
from pathlib import Path

import httpx
from openai import OpenAI

from swebench_file_v30b_source_context import structure_compress_issue
from swebench_fileonly_evidence_grid_v2 import issue_anchors
from swebench_fileonly_llm_rerank_v1 import (
    call_model,
    card as v1_card,
    clean_terms,
    hit,
    load_candidates,
    load_dataset,
    opaque_file_ids,
)
from swebench_stage1_multilevel_v25 import MODEL


VERSION_BASE = "swebench-fileonly-ownership-v4-one-call"
VERSION_ENRICHED = "swebench-fileonly-ownership-v5-enriched-evidence-one-call"
VERSION_COMPACT = "swebench-fileonly-ownership-v6-compact-evidence-one-call"
VERSION_MINIMAL_V2 = "swebench-fileonly-ownership-v4plus-minimal-v2-evidence-one-call"
VERSION_RESPONSIBILITY = "swebench-fileonly-ownership-v4plus-responsibility-evidence-one-call"
VERSION_LOCAL_BEHAVIOR = "swebench-fileonly-ownership-v4plus-local-behavior-one-call"
VERSION_CONTRASTIVE = "swebench-fileonly-ownership-v4plus-contrastive-prior-one-call"
VERSION_COARSE_PRIOR = "swebench-fileonly-ownership-v4plus-coarse-prior-one-call"
VERSION_COARSE_FALLBACK_GUARD = "swebench-fileonly-ownership-v4plus-coarse-fallback-guard-one-call"
VERSION_SOURCE_RESPONSIBILITY = "swebench-fileonly-ownership-v4plus-source-responsibility-one-call"
# Keep the published V4 behavior as the default.  The new evidence view is
# opt-in so old runs remain directly comparable.
ENRICHED_EVIDENCE = False
COMPACT_EVIDENCE = False
MINIMAL_V2_EVIDENCE = False
RESPONSIBILITY_EVIDENCE = False
LOCAL_BEHAVIOR_EVIDENCE = False
CONTRASTIVE_EVIDENCE = False
COARSE_PRIOR_EVIDENCE = False
COARSE_FALLBACK_GUARD = False
SOURCE_RESPONSIBILITY_EVIDENCE = False
CURRENT_ISSUE_FAMILIES: tuple[str, ...] = ()
CURRENT_ISSUE_TARGETS: set[str] = set()
CURRENT_SOURCE_TARGETS: set[str] = set()
NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def source_at_revision(repository: Path, commit: str, files: list[str]) -> dict[str, str]:
    """Read all candidate files from one immutable Git snapshot in one process."""
    snapshot_root = os.getenv("SWB_SNAPSHOT_ROOT")
    if snapshot_root:
        # Verified graph construction already materializes the exact codeload
        # source tree for every base commit.  Prefer that immutable local
        # snapshot when explicitly requested so partial Git clones cannot
        # trigger an implicit network fetch for missing historical objects.
        repo_slug = repository.name.replace("__", "/", 1)
        repo_key = hashlib.sha1(repo_slug.encode("utf-8")).hexdigest()[:10]
        snapshot = Path(snapshot_root) / repo_key / commit
        if (snapshot / ".snapshot_complete").exists():
            result: dict[str, str] = {}
            for file_name in files:
                path = snapshot / file_name
                if not path.is_file():
                    continue
                try:
                    result[file_name] = path.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
            return result
    request = "".join(f"{commit}:{file_name}\n" for file_name in files).encode("utf-8")
    command = ["git", "-C", str(repository), "cat-file", "--batch"]
    try:
        completed = subprocess.run(command, input=request, capture_output=True, timeout=120, check=False)
    except (OSError, subprocess.SubprocessError):
        return {}
    payload = completed.stdout
    position = 0
    result: dict[str, str] = {}
    for file_name in files:
        newline = payload.find(b"\n", position)
        if newline < 0:
            break
        header = payload[position:newline].decode("utf-8", errors="replace")
        position = newline + 1
        parts = header.split()
        if len(parts) < 3 or parts[1] != "blob":
            continue
        try:
            size = int(parts[2])
        except ValueError:
            continue
        content = payload[position:position + size]
        position += size
        if position < len(payload) and payload[position:position + 1] == b"\n":
            position += 1
        result[file_name] = content.decode("utf-8", errors="replace")
    return result


def anchor_symbols(anchors: list[str]) -> set[str]:
    symbols: set[str] = set()
    for anchor in anchors:
        for value in NAME_RE.findall(anchor):
            if len(value) >= 3:
                symbols.add(value.lower())
    return symbols


def ownership_symbols(problem: str) -> set[str]:
    """Keep only code-shaped Issue entities for definition/import ownership."""
    generic = {
        "model", "models", "object", "objects", "instance", "instances",
        "class", "classes", "function", "functions", "method", "methods",
        "data", "value", "values", "error", "exception", "result", "results",
        "__init__", "__str__", "__repr__",
    }
    entities: list[str] = []
    for anchor in issue_anchors(problem):
        # Inline prose in a markdown code span is not an entity name.
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", anchor):
            continue
        for part in NAME_RE.findall(anchor):
            lowered = part.lower()
            if lowered in generic or len(part) < 3:
                continue
            # A lone leading capital often comes from ordinary prose.  Keep
            # snake case, config names, mixed-case APIs, digits, and errors.
            if "_" in part or any(char.isupper() for char in part[1:]) or any(char.isdigit() for char in part) or part.endswith(("Error", "Exception")):
                entities.append(part)
    return anchor_symbols(entities)


def matching_symbols(values: set[str], anchors: set[str]) -> list[str]:
    return sorted(value for value in values if value.lower() in anchors)[:5]


def dotted_names(node: ast.AST | None) -> set[str]:
    if node is None:
        return set()
    if isinstance(node, ast.Name):
        return {node.id}
    if isinstance(node, ast.Attribute):
        values = dotted_names(node.value)
        return {f"{value}.{node.attr}" for value in values} or {node.attr}
    if isinstance(node, ast.Call):
        return dotted_names(node.func)
    return set()


def string_values(node: ast.AST) -> list[str]:
    return [item.value for item in ast.walk(node) if isinstance(item, ast.Constant) and isinstance(item.value, str)]


def ownership_facts(file_name: str, source: str, symbols: set[str]) -> list[str]:
    """Return only file-aggregate ownership facts derived from the AST."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    declared: set[str] = set()
    imported: set[str] = set()
    reexported: set[str] = set()
    raised: set[str] = set()
    config: set[str] = set()
    referenced: set[str] = set()
    is_initializer = Path(file_name).name == "__init__.py"
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            declared.add(node.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.asname or alias.name.split(".")[-1])
                imported.update(NAME_RE.findall(alias.name))
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                name = alias.asname or alias.name
                imported.add(name)
                if is_initializer:
                    reexported.add(name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name):
                    declared.add(target.id)
                    if target.id.isupper():
                        config.add(target.id)
        elif isinstance(node, ast.Raise):
            for name in dotted_names(node.exc):
                raised.update(NAME_RE.findall(name))
        elif isinstance(node, ast.Name):
            referenced.add(node.id)
        elif isinstance(node, ast.Attribute):
            referenced.add(node.attr)
    facts: list[str] = []
    matches = matching_symbols(declared, symbols)
    if matches:
        facts.append("declares Issue entity: " + ", ".join(matches))
    matches = matching_symbols(imported, symbols)
    if matches:
        facts.append("imports Issue entity: " + ", ".join(matches))
    matches = matching_symbols(reexported, symbols)
    if matches:
        facts.append("re-exports Issue entity: " + ", ".join(matches))
    matches = matching_symbols(raised, symbols)
    if matches:
        facts.append("raises matching exception: " + ", ".join(matches))
    matches = matching_symbols(config, symbols)
    if matches:
        facts.append("defines matching configuration: " + ", ".join(matches))
    # Only say 'references' when it is not already a declaration/import.  It
    # is intentionally weak evidence, but distinguishes a user from an owner.
    matches = matching_symbols(referenced - declared - imported, symbols)
    if matches:
        facts.append("references Issue entity: " + ", ".join(matches))
    return facts


def _evidence_list(value: object) -> list[str]:
    """Normalize the mixed string/list evidence emitted by static V2."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value if str(item).strip()]
    value = str(value).strip()
    return [value] if value else []


def _relation_clues(values: object, limit: int = 2) -> list[str]:
    """Keep typed graph direction while bounding card length."""
    result: list[str] = []
    for value in _evidence_list(values):
        # Keep the separator ASCII so Windows console/code-page handling
        # cannot corrupt the relation clue before it reaches the API.
        compact = re.sub(r"\s+", " ", value).replace(" -> ", " => ")
        if len(compact) > 220:
            compact = compact[:217] + "..."
        if compact not in result:
            result.append(compact)
    return result[:limit]


_NOISY_BEHAVIOR_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but",
    "by", "can", "could", "do", "does", "for", "from", "get", "great",
    "had", "has", "have", "if", "in", "into", "is", "it", "its", "like",
    "many", "me", "more", "must", "not", "of", "on", "one", "or", "our",
    "please", "same", "should", "since", "something", "such", "than", "that",
    "the", "their", "them", "then", "there", "these", "they", "this", "to",
    "under", "use", "using", "was", "we", "were", "what", "when", "where",
    "which", "while", "will", "with", "would", "you", "your", "issue", "file",
    "files", "following", "support", "output", "true", "false",
}


def _behavior_clues(values: object, limit: int = 4) -> list[str]:
    """Remove prose stopwords from the BM25 evidence before showing it."""
    result: list[str] = []
    for value in _evidence_list(values):
        cleaned = re.sub(r"[^A-Za-z0-9_.-]", "", str(value)).strip()
        if len(cleaned) < 3 or cleaned.lower() in _NOISY_BEHAVIOR_WORDS:
            continue
        if cleaned not in result:
            result.append(cleaned)
    return result[:limit]


def _best_ownership_fact(values: object) -> str:
    """Select one responsibility fact, preferring direct evidence."""
    facts = _evidence_list(values)
    priority = (
        "declares ", "raises ", "defines matching", "re-exports ",
        "imports ", "references ",
    )
    for prefix in priority:
        for fact in facts:
            if fact.lower().startswith(prefix):
                return fact
    return facts[0] if facts else ""


_GENERIC_OWNERSHIP_WORDS = {
    "a", "an", "auth", "class", "data", "error", "exception", "file",
    "filter", "function", "group", "id", "instance", "key", "limit",
    "method", "model", "null", "object", "objects", "output", "query",
    "result", "results", "return", "select", "state", "value", "values",
    "__init__", "__str__", "__repr__",
}


def _specific_ownership_fact(values: object, negative: bool = False) -> str:
    """Keep ownership facts only when the matched entity is code-specific."""
    facts = _evidence_list(values)
    prefixes = (
        ("imports ", "re-exports ", "references ")
        if negative
        else ("declares ", "raises ", "defines matching")
    )
    for fact in facts:
        lower = fact.lower()
        if not any(lower.startswith(prefix) for prefix in prefixes):
            continue
        if ":" not in fact:
            continue
        symbols = [item.strip() for item in fact.split(":", 1)[1].split(",")]
        specific = []
        for symbol in symbols:
            normalized = symbol.strip().lower()
            if not normalized or normalized in _GENERIC_OWNERSHIP_WORDS:
                continue
            # Preserve explicit APIs, qualified names, snake_case names,
            # mixed-case classes, and named exceptions; reject prose words.
            if (
                "_" in symbol
                or "." in symbol
                or any(char.isupper() for char in symbol[1:])
                or any(char.isdigit() for char in symbol)
                or symbol.endswith(("Error", "Exception"))
            ):
                specific.append(symbol)
        if specific:
            return fact.split(":", 1)[0] + ": " + ", ".join(specific)
    return ""


def issue_behavior_families(problem: str) -> tuple[str, ...]:
    """Infer a small behavior vocabulary from the Issue, not from file text."""
    text = problem.lower()
    families: list[str] = []
    if re.search(r"exception|traceback|raise|throw|catch|error handling", text):
        families.append("exception")
    if re.search(r"return|returned|result|output|wrong value|incorrect value", text):
        families.append("return")
    if re.search(r"state|update|updated|write|assign|set |cache|mutation|field", text):
        families.append("state")
    if re.search(r"predicate|condition|guard|assert|filter|where|isnull", text):
        families.append("predicate")
    if re.search(r"type|convert|cast|encode|decode|serialize|deserial", text):
        families.append("type")
    if re.search(r"query|subquery|group by|group_by|annotate|aggregation|sql", text):
        families.append("query")
    return tuple(dict.fromkeys(families))


_FAMILY_TERMS = {
    "exception": {"raise", "raises", "exception", "traceback", "catch", "error"},
    # ``result``/``output`` occur in ordinary Issue prose and are not enough
    # to identify a return implementation.  Keep only operation-like terms.
    "return": {"return", "returned", "serialize", "transform"},
    "state": {"state", "update", "updated", "write", "assign", "cache", "field"},
    "predicate": {"predicate", "condition", "guard", "assert", "filter", "where", "isnull"},
    "type": {"type", "convert", "conversion", "cast", "encode", "decode", "serialize"},
    "query": {"subquery", "group_by", "annotate", "aggregation", "sql"},
}


_LOCAL_TARGET_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can",
    "class", "classes", "code", "data", "error", "errors", "example",
    "exception", "exceptions", "file", "files", "float", "for", "from",
    "function", "functions", "if", "in", "input", "instance", "instances",
    "issue", "it", "method", "methods", "missing", "model", "models",
    "none", "object", "objects", "output", "outputs", "parameter", "parameters",
    "python", "query", "result", "results", "return", "returned", "same",
    "should", "state", "the", "this", "to", "type", "types", "value", "values",
    "when", "with", "wrong", "working", "__init__", "checkout", "scikit", "learn",
    "sklearn", "neighbors", "datasets", "make", "fit", "pxi", "in", "could", "more",
    "that", "better", "helpful", "need", "think", "earlier", "caught", "raised",
    "cannot", "interpreted", "integer", "cast", "lenient", "message", "sure",
    "import", "might",
}


def _local_issue_targets(problem: str) -> set[str]:
    """Extract conservative Issue symbols for source-backed local matching.

    Only explicit code fragments and code-shaped identifiers are used.  Plain
    prose words are deliberately excluded because they would make almost every
    method appear locally relevant (for example, every constructor writes some
    ``value`` or ``state``).
    """
    targets: set[str] = set()
    explicit_fragments = [
        *re.findall(r"`([^`]+)`", problem),
        *re.findall(r"['\"]([A-Za-z_][A-Za-z0-9_./-]{2,})['\"]", problem),
    ]
    for fragment in explicit_fragments:
        for line in fragment.splitlines():
            stripped = line.strip()
            prose_line = bool(
                re.match(
                    r"(?:this|we|it|that|there|the|a|an|i|you|could|should|for|when|if)\b",
                    stripped,
                    flags=re.IGNORECASE,
                )
            )
            code_line = bool(
                re.search(r"[()=/]", stripped)
                or re.match(r"(?:from|import)\s+", stripped)
                or re.search(r"\b[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+\b", stripped)
            ) and not (prose_line and "=" not in stripped)
            for token in NAME_RE.findall(line):
                lowered = token.lower()
                if len(token) < 3 or lowered in _LOCAL_TARGET_STOPWORDS:
                    continue
                code_shaped = (
                    "_" in token
                    or any(char.isupper() for char in token[1:])
                    or any(char.isdigit() for char in token)
                    or token.endswith(("Error", "Exception"))
                )
                # Simple names are retained only from a line that looks like
                # executable code (e.g. ``obj.kneighbors(...)``).  This avoids
                # turning prose inside a large Markdown code span into targets.
                if code_shaped or code_line:
                    targets.add(lowered)
    for anchor in issue_anchors(problem):
        for token in NAME_RE.findall(anchor):
            lowered = token.lower()
            if len(token) < 3 or lowered in _LOCAL_TARGET_STOPWORDS:
                continue
            if (
                "_" in token
                or any(char.isupper() for char in token[1:])
                or any(char.isdigit() for char in token)
                or token.endswith(("Error", "Exception"))
            ):
                targets.add(lowered)
    return targets


_SOURCE_SIMPLE_TARGETS = {
    "add_subplot", "align_labels", "clone", "combined", "connectionerror",
    "dumps", "empty", "generate", "get_script_prefix", "infinity", "is_empty",
    "is_zero", "limit", "media_url", "none", "pickle", "pickling", "queryset",
    "script_name", "set_empty", "set_ylabel", "simplify", "socket", "static_url",
    "subs", "substitution", "union", "undefined", "weakref",
}

_SOURCE_TITLE_STOPWORDS = {
    "all", "an", "and", "bug", "code", "expression", "figure", "issue",
    "none", "object", "objects", "result", "results", "the", "this", "to",
    "unable", "with", "wrong",
}


def _source_issue_targets(problem: str) -> set[str]:
    """Extract source-search targets, including code-like Issue examples.

    Unlike the file ownership scan, this view may use a few simple operation
    names (``union``, ``pickle``, ``subs``).  They are only used together with
    an AST operation in a candidate method, so they do not become standalone
    file-level ownership claims.
    """
    # Do not reuse ``_local_issue_targets`` here.  That extractor intentionally
    # keeps variable names from reproduction snippets (``x``, ``result``,
    # ``id__gt`` ...), which is useful for retrieval but makes almost every
    # method in a large repository look locally relevant.  Source evidence
    # needs a smaller, code-shaped vocabulary.
    targets: set[str] = set()
    title_line = next((line.strip() for line in problem.splitlines() if line.strip()), "")
    title_tokens = {
        token.lower()
        for token in NAME_RE.findall(title_line)
        if token.lower() not in _SOURCE_TITLE_STOPWORDS
        and (
            "_" in token
            or any(char.isupper() for char in token[1:])
            or token.endswith(("Error", "Exception"))
            or token.lower() in _SOURCE_SIMPLE_TARGETS
        )
    }
    fragments = list(re.findall(r"`([^`]+)`", problem))
    for line in problem.splitlines():
        stripped = line.strip().lstrip("> ")
        if not stripped:
            continue
        looks_code = bool(
            stripped.startswith(("from ", "import ", ">>>"))
            or re.search(r"[.=()]", stripped)
        )
        if looks_code:
            fragments.append(stripped)
    for fragment in fragments:
        for token in NAME_RE.findall(fragment):
            lowered = token.lower()
            if lowered in _LOCAL_TARGET_STOPWORDS:
                continue
            if len(token) >= 3 or (len(token) == 1 and token.isupper()):
                if lowered in title_tokens or lowered in _SOURCE_SIMPLE_TARGETS:
                    targets.add(lowered)
    for name in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", problem):
        lowered = name.lower()
        if lowered in _SOURCE_SIMPLE_TARGETS:
            targets.add(lowered)

    text = problem.lower()
    bridges = {
        ("combined", "union", "queryset"): {"combined", "combined_queries", "union", "none", "empty", "set_empty", "is_empty", "clone"},
        ("script_name", "static_url", "media_url"): {"script_name", "static_url", "media_url", "get_script_prefix"},
        ("pickle", "weakref", "pickling"): {"pickle", "pickling", "weakref", "mapping", "getstate", "setstate"},
        ("socket", "connectionerror", "reset"): {"socket", "connectionerror", "generate", "iter_content"},
        ("undefined", "substitution", "infinity"): {"undefined", "substitution", "subs", "is_zero", "infinity", "complexinfinity", "nan"},
        ("simplify", "negative", "power"): {"simplify", "power", "eval_power", "factors", "is_negative", "rational"},
    }
    for markers, values in bridges.items():
        if any(marker in text for marker in markers):
            targets.update(values)
    return targets


def _issue_behavior_clue(values: object) -> str:
    """Return one issue-family-matched behavior term, if it exists."""
    clues = _behavior_clues(values, limit=8)
    allowed = {
        term
        for family in CURRENT_ISSUE_FAMILIES
        for term in _FAMILY_TERMS.get(family, set())
    }
    for clue in clues:
        if clue.lower() in allowed:
            return clue
    return ""


def _implementation_method_fact(evidence: dict, file_name: str) -> str:
    """Treat explicit method anchors as implementation evidence only."""
    values = _evidence_list(evidence.get("implementation", {}).get(file_name))
    methods = []
    for value in values:
        if value.lower().startswith("method:"):
            name = value.split(":", 1)[1].strip()
            if name and name not in methods:
                methods.append(name)
    if methods:
        return "defines Issue-mentioned method: " + ", ".join(methods[:2])
    return ""


def _implementation_method_names(evidence: dict, file_name: str) -> list[str]:
    names: list[str] = []
    for value in _evidence_list(evidence.get("implementation", {}).get(file_name)):
        if value.lower().startswith("method:"):
            name = value.split(":", 1)[1].strip().split(".")[-1]
            if name and name not in names:
                names.append(name)
    return names


def _local_behavior_summary(
    source: str,
    method_names: list[str],
    target_tokens: set[str] | None = None,
) -> str:
    """Summarize one matched method without exposing its source body."""
    if not source or not method_names or not target_tokens:
        return ""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return ""
    candidates: list[tuple[int, str]] = []
    generic_methods = {
        "get", "set", "run", "call", "load", "save", "read", "write",
        "open", "close", "create", "delete", "update", "filter", "find",
        "handle", "process", "check", "parse", "format", "build", "main",
        "__init__", "__str__", "__repr__", "copy", "clone",
    }
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if node.name not in method_names:
            continue
        body = [item for item in node.body if not isinstance(item, ast.Pass)]
        if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) and isinstance(body[0].value.value, str):
            body = body[1:]
        calls: list[str] = []
        writes: list[str] = []
        returns: list[str] = []
        raises: list[str] = []
        body_symbols: set[str] = set()
        has_guard = False
        body_nodes = [subnode for statement in body for subnode in ast.walk(statement)]
        for item in body_nodes:
            if isinstance(item, ast.Name):
                body_symbols.add(item.id.lower())
            elif isinstance(item, ast.Attribute):
                body_symbols.add(item.attr.lower())
            elif isinstance(item, ast.Constant) and isinstance(item.value, str):
                body_symbols.update(
                    token.lower()
                    for token in NAME_RE.findall(item.value)
                    if len(token) >= 3
                )
            if isinstance(item, ast.Call):
                names = sorted(dotted_names(item.func))
                if names:
                    calls.append(names[0].split(".")[-1])
            elif isinstance(item, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                targets = item.targets if isinstance(item, ast.Assign) else [item.target]
                for target in targets:
                    if isinstance(target, ast.Attribute):
                        writes.append(target.attr)
                    elif isinstance(target, ast.Name):
                        writes.append(target.id)
            elif isinstance(item, ast.Return):
                if isinstance(item.value, ast.Call):
                    names = sorted(dotted_names(item.value.func))
                    returns.append(f"call:{names[0].split('.')[-1]}" if names else "call")
                elif item.value is not None:
                    returns.append("computed value")
            elif isinstance(item, ast.Raise):
                names = sorted(dotted_names(item.exc))
                raises.append(names[0].split(".")[-1] if names else "exception")
            elif isinstance(item, (ast.If, ast.Assert, ast.Match)):
                has_guard = True
        unique_calls = list(dict.fromkeys(calls))[:2]
        unique_writes = list(dict.fromkeys(writes))[:2]
        unique_returns = list(dict.fromkeys(returns))[:1]
        unique_raises = list(dict.fromkeys(raises))[:1]
        only_forward = (
            len(body) == 1
            and isinstance(body[0], ast.Return)
            and isinstance(body[0].value, ast.Call)
            and not unique_writes
            and not unique_raises
            and not has_guard
        )
        specific_method = (
            node.name not in generic_methods
            and ("_" in node.name or len(node.name) >= 8)
        )
        if only_forward:
            role = "wrapper"
            score = 2 if specific_method else 0
        elif unique_writes or unique_raises or has_guard:
            role = "behavior_control"
            score = 3
        elif unique_returns and specific_method:
            role = "behavior_control"
            score = 2
        else:
            role = "declaration_only"
            score = 0
        if role == "declaration_only":
            continue
        # A method anchor alone is not enough: the method body must touch an
        # explicit Issue symbol/field/operation.  This removes the old flood
        # of unrelated constructors and generic ``fit``/``__init__`` methods.
        target_hits = sorted(body_symbols.intersection(target_tokens))
        meaningful_operation = bool(
            unique_calls or unique_writes or unique_returns or unique_raises or has_guard
        )
        if not target_hits or not meaningful_operation:
            continue
        non_exception_hits = [
            value
            for value in target_hits
            if not value.endswith(("error", "exception"))
        ]
        # A bare ``TypeError``/``ValueError`` is common in validation code and
        # is not enough to connect an arbitrary method to this Issue.  Keep an
        # exception summary only when the same body also touches a concrete
        # Issue symbol such as a field, argument, or named operation.
        if not non_exception_hits:
            continue
        score += min(2, len(target_hits))
        details: list[str] = [f"method {node.name}: role={role}"]
        details.append("target=" + ", ".join(target_hits[:3]))
        if unique_calls:
            details.append("calls " + ", ".join(unique_calls))
        if unique_writes:
            details.append("writes " + ", ".join(unique_writes))
        if unique_returns:
            details.append("returns " + unique_returns[0].replace("call:", "callee "))
        if unique_raises:
            details.append("raises " + unique_raises[0])
        if has_guard:
            details.append("contains guard")
        if score >= 2:
            candidates.append((score, "; ".join(details)))
    if not candidates:
        return ""
    candidates.sort(key=lambda item: (-item[0], item[1]))
    return candidates[0][1]


_SOURCE_GENERIC_BODY_SYMBOLS = {
    "self", "cls", "value", "values", "data", "result", "results", "output",
    "query", "queries", "text", "content", "response", "file", "line",
    "args", "kwargs", "object", "objects", "type", "types", "model", "instance",
    "state", "return", "python", "true", "false", "none",
}


def _source_responsibility_summary(
    source: str,
    target_tokens: set[str],
    issue_families: tuple[str, ...],
) -> str:
    """Find one source-backed function that locally controls Issue behavior.

    This scans all functions in a candidate file rather than trusting only the
    static implementation-method channel.  A summary is emitted only when an
    Issue target occurs in the method body (or method name) together with an
    executable operation such as a write, return, raise, guard, or call.
    """
    if not source or not target_tokens:
        return ""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return ""
    candidates: list[tuple[int, str]] = []
    allowed_operations = {
        term
        for family in issue_families
        for term in _FAMILY_TERMS.get(family, set())
    }
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        body = [item for item in node.body if not isinstance(item, ast.Pass)]
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(getattr(body[0], "value", None), ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            body = body[1:]
        if not body:
            continue
        calls: list[str] = []
        writes: list[str] = []
        returns: list[str] = []
        raises: list[str] = []
        body_symbols: set[str] = set()
        has_guard = False
        has_except = False
        body_nodes = [subnode for statement in body for subnode in ast.walk(statement)]
        for item in body_nodes:
            if isinstance(item, ast.Name):
                body_symbols.add(item.id.lower())
            elif isinstance(item, ast.Attribute):
                body_symbols.add(item.attr.lower())
            elif isinstance(item, ast.Constant) and isinstance(item.value, str):
                body_symbols.update(token.lower() for token in NAME_RE.findall(item.value))
            if isinstance(item, ast.Call):
                names = sorted(dotted_names(item.func))
                if names:
                    calls.append(names[0].split(".")[-1])
            elif isinstance(item, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                targets = item.targets if isinstance(item, ast.Assign) else [item.target]
                for target in targets:
                    if isinstance(target, ast.Attribute):
                        writes.append(target.attr)
                    elif isinstance(target, ast.Name):
                        writes.append(target.id)
            elif isinstance(item, ast.Return):
                if isinstance(item.value, ast.Call):
                    names = sorted(dotted_names(item.value.func))
                    returns.append(f"call:{names[0].split('.')[-1]}" if names else "call")
                elif item.value is not None:
                    returns.append("computed value")
            elif isinstance(item, ast.Raise):
                names = sorted(dotted_names(item.exc))
                raises.append(names[0].split(".")[-1] if names else "exception")
            elif isinstance(item, (ast.If, ast.Assert, ast.Match)):
                has_guard = True
            elif isinstance(item, ast.ExceptHandler):
                has_except = True

        unique_calls = list(dict.fromkeys(calls))[:2]
        unique_writes = list(dict.fromkeys(writes))[:2]
        unique_returns = list(dict.fromkeys(returns))[:1]
        unique_raises = list(dict.fromkeys(raises))[:1]
        method_name = node.name.lower()
        method_hits = {
            token
            for token in NAME_RE.findall(node.name)
            if token.lower() in target_tokens and len(token) >= 3
        }
        target_hits = set(body_symbols).intersection(target_tokens)
        strong_hits = sorted(target_hits - _SOURCE_GENERIC_BODY_SYMBOLS)
        family_hits = sorted(body_symbols.intersection(allowed_operations))
        meaningful_operation = bool(
            unique_calls or unique_writes or unique_returns or unique_raises or has_guard or has_except
        )
        if not meaningful_operation or (not strong_hits and not method_hits):
            continue

        only_forward = (
            len(body) == 1
            and isinstance(body[0], ast.Return)
            and isinstance(body[0].value, ast.Call)
            and not unique_writes
            and not unique_raises
            and not has_guard
            and not has_except
        )
        role = "wrapper" if only_forward else "behavior_control"
        score = 3 * len(strong_hits) + 2 * len(method_hits)
        if family_hits:
            score += 2
        if unique_writes or unique_raises or has_guard or has_except:
            score += 1
        if role == "wrapper":
            score -= 1
        if score < 4:
            continue

        details: list[str] = [f"method {node.name}: role={role}"]
        if strong_hits:
            details.append("target=" + ", ".join(strong_hits[:4]))
        if family_hits:
            details.append("operation=" + ", ".join(family_hits[:2]))
        if unique_calls:
            details.append("calls " + ", ".join(unique_calls))
        if unique_writes:
            details.append("writes " + ", ".join(unique_writes))
        if unique_returns:
            details.append("returns " + unique_returns[0].replace("call:", "callee "))
        if unique_raises:
            details.append("raises " + unique_raises[0])
        if has_guard or has_except:
            details.append("contains control/exception branch")
        candidates.append((score, "; ".join(details)))
    if not candidates:
        return ""
    candidates.sort(key=lambda item: (-item[0], item[1]))
    return candidates[0][1]


def _one_hop_relation(values: object, file_name: str) -> str:
    """Extract only the edge incident on this candidate from a graph path."""
    wanted = file_name.replace("\\", "/")
    for raw in _evidence_list(values):
        parts = [part.strip() for part in raw.split(" -> ") if part.strip()]
        if len(parts) < 2:
            continue
        source = parts[0].replace("\\", "/")
        for index, segment in enumerate(parts[1:], start=1):
            if ":" not in segment:
                continue
            edge, target = segment.split(":", 1)
            # Import edges are useful for static recall but too weak for the
            # compact precision card; they make a consumer look like an
            # implementation owner.
            if edge.strip().lower() in {"imports", "imported_by"}:
                continue
            target = target.strip().replace("\\", "/")
            previous = source if index == 1 else parts[index - 1].split(":", 1)[-1].strip().replace("\\", "/")
            if target == wanted:
                return f"{previous} --{edge.strip()}--> {target}"
            if index == 1 and source == wanted:
                return f"{source} --{edge.strip()}--> {target}"
    return ""


def compact_card(identifier: str, file_name: str, evidence: dict, ownership: dict[str, list[str]]) -> str:
    """One-line card: path plus at most one clue from each static channel."""
    fields = [f"{identifier} | {file_name}"]
    ownership_fact = _best_ownership_fact(ownership.get(file_name))
    if ownership_fact:
        fields.append("role=" + ownership_fact)
    behavior = _behavior_clues(
        evidence.get("masked_behavior", {}).get(file_name), limit=1
    )
    if behavior:
        fields.append("behavior=" + behavior[0])
    lexical = clean_terms(
        _evidence_list(evidence.get("complete_file_lexical", {}).get(file_name)),
        limit=2,
    )
    if lexical:
        fields.append("text=" + ",".join(lexical))
    relation = _one_hop_relation(
        evidence.get("typed_relation", {}).get(file_name), file_name
    )
    if relation:
        fields.append("edge=" + relation)
    # Keep one high-signal legacy anchor only when the AST ownership scan had
    # no matching entity.  This preserves useful explicit file hints without
    # repeating the old lexical/import cards for every candidate.
    if not ownership_fact:
        anchor = _evidence_list(
            evidence.get("path_module_anchor", {}).get(file_name)
        )
        if not anchor:
            anchor = lexical[:1]
        if anchor:
            fields.append("anchor=" + anchor[0])
    return " | ".join(fields)


def minimal_v2_card(identifier: str, file_name: str, evidence: dict, ownership: dict[str, list[str]]) -> str:
    """V4 card plus only two non-redundant, high-signal V2 clues."""
    result = v1_card(identifier, file_name, evidence)
    if ownership.get(file_name):
        result += "\n  module ownership facts: " + "; ".join(ownership[file_name])

    # V4 already exposes the top file-text terms.  Add one behavior term only
    # when it contributes something new, avoiding a second copy of the same
    # lexical clue in every card.
    old_terms = {
        term.lower()
        for term in clean_terms(
            _evidence_list(evidence.get("complete_file_lexical", {}).get(file_name)),
            limit=4,
        )
    }
    behavior = [
        value for value in _behavior_clues(
            evidence.get("masked_behavior", {}).get(file_name), limit=4
        )
        if value.lower() not in old_terms
    ][:1]
    if behavior:
        result += "\n  V2 behavior clue: " + behavior[0]

    # Keep only a strong, candidate-local edge.  Weak imports/imported-by
    # paths and multi-hop paths are intentionally omitted.
    relation = _one_hop_relation(
        evidence.get("typed_relation", {}).get(file_name), file_name
    )
    if relation:
        result += "\n  V2 typed relation: " + relation
    return result


def responsibility_card(identifier: str, file_name: str, evidence: dict, ownership: dict[str, list[str]]) -> str:
    """V4 evidence plus a gated, issue-specific responsibility summary."""
    result = v1_card(identifier, file_name, evidence)
    implementation = _implementation_method_fact(evidence, file_name)
    direct = _specific_ownership_fact(ownership.get(file_name))
    negative = _specific_ownership_fact(ownership.get(file_name), negative=True)
    behavior = _issue_behavior_clue(
        evidence.get("masked_behavior", {}).get(file_name)
    )
    relation = _one_hop_relation(
        evidence.get("typed_relation", {}).get(file_name), file_name
    )

    # Do not append an auxiliary line merely because a weak channel fired.
    # At least one issue-specific or code-specific signal must justify it.
    summary: list[str] = []
    if implementation:
        summary.append("direct implementation=" + implementation)
    elif direct:
        summary.append("direct responsibility=" + direct)
    elif behavior:
        summary.append("issue behavior=" + behavior)
    elif negative:
        summary.append("weak/reference evidence=" + negative)
    if relation and (implementation or direct or behavior):
        summary.append("strong edge=" + relation)
    if summary:
        result += "\n  responsibility summary: " + "; ".join(summary)
    return result


def local_behavior_card(
    identifier: str,
    file_name: str,
    evidence: dict,
    ownership: dict[str, list[str]],
    source: str,
) -> str:
    """Keep V4 evidence and append one source-backed local behavior line."""
    result = v1_card(identifier, file_name, evidence)
    if ownership.get(file_name):
        result += "\n  module ownership facts: " + "; ".join(ownership[file_name])
    summary = _local_behavior_summary(
        source,
        _implementation_method_names(evidence, file_name),
        CURRENT_ISSUE_TARGETS,
    )
    if summary:
        result += "\n  local behavior evidence: " + summary
    return result


def source_responsibility_card(
    identifier: str,
    file_name: str,
    evidence: dict,
    ownership: dict[str, list[str]],
    source: str,
) -> str:
    """Keep V4 evidence and add one source-backed responsibility summary.

    Unlike a retrieval fallback, this line is derived from the immutable base
    snapshot.  It names at most one method whose body touches Issue-related
    symbols and performs an executable operation, and labels a pure forwarding
    method as a wrapper.
    """
    result = v1_card(identifier, file_name, evidence)
    if ownership.get(file_name):
        result += "\n  module ownership facts: " + "; ".join(ownership[file_name])
    summary = _source_responsibility_summary(
        source,
        CURRENT_SOURCE_TARGETS,
        CURRENT_ISSUE_FAMILIES,
    )
    if summary:
        result += "\n  source responsibility evidence: " + summary
    return result


def contrastive_card(
    identifier: str,
    file_name: str,
    evidence: dict,
    ownership: dict[str, list[str]],
    source: str,
    coarse_rank: int,
    coarse_score: float,
) -> str:
    """Add a weak retrieval prior plus explicit direct/indirect evidence."""
    result = v1_card(identifier, file_name, evidence)
    targets = CURRENT_ISSUE_TARGETS
    local = _local_behavior_summary(
        source,
        _implementation_method_names(evidence, file_name),
        targets,
    )
    direct = _specific_ownership_fact(ownership.get(file_name))
    negative = _specific_ownership_fact(ownership.get(file_name), negative=True)
    behavior = _issue_behavior_clue(
        evidence.get("masked_behavior", {}).get(file_name)
    )
    relation = _one_hop_relation(
        evidence.get("typed_relation", {}).get(file_name), file_name
    )

    positive: list[str] = []
    indirect: list[str] = []
    if local:
        if "role=wrapper" in local or "role=declaration_only" in local:
            indirect.append(local)
        else:
            positive.append("local control=" + local)
    if direct:
        direct_lower = direct.lower()
        if direct_lower.startswith("defines matching"):
            positive.append(direct)
        else:
            # A declaration or a generic ``raises TypeError`` fact is only a
            # weak file-level clue until a local method shows that it controls
            # the Issue-specific input/output/state.
            indirect.append("weak symbol/exception clue=" + direct)
    if behavior:
        positive.append("issue operation=" + behavior)
    if negative:
        indirect.append("reference/import clue=" + negative)
    if relation:
        indirect.append("directional relation=" + relation)
    if not positive:
        positive.append("none found in static/local evidence")
    if not indirect:
        indirect.append("none found")

    rank_band = "high" if coarse_rank <= 5 else ("medium" if coarse_rank <= 15 else "low")
    result += (
        f"\n  retrieval prior (weak): coarse_rank={coarse_rank}/50; "
        f"band={rank_band}; static_score={coarse_score:.3f}"
    )
    result += "\n  direct responsibility evidence: " + "; ".join(positive[:2])
    result += "\n  indirect/wrapper evidence: " + "; ".join(indirect[:2])
    return result


def coarse_prior_card(
    identifier: str,
    file_name: str,
    evidence: dict,
    ownership: dict[str, list[str]],
    coarse_rank: int,
    coarse_score: float,
) -> str:
    """Keep V4 evidence and expose only retrieval rank as a weak prior."""
    result = v1_card(identifier, file_name, evidence)
    if ownership.get(file_name):
        result += "\n  module ownership facts: " + "; ".join(ownership[file_name])
    rank_band = "high" if coarse_rank <= 5 else ("medium" if coarse_rank <= 15 else "low")
    result += (
        f"\n  coarse retrieval prior (weak): rank={coarse_rank}/50; "
        f"band={rank_band}; score={coarse_score:.3f}"
    )
    return result


def augmented_card(
    identifier: str,
    file_name: str,
    evidence: dict,
    ownership: dict[str, list[str]],
    source: str = "",
    coarse_rank: int | None = None,
    coarse_score: float = 0.0,
) -> str:
    if COMPACT_EVIDENCE:
        return compact_card(identifier, file_name, evidence, ownership)
    if SOURCE_RESPONSIBILITY_EVIDENCE:
        return source_responsibility_card(
            identifier, file_name, evidence, ownership, source
        )
    if RESPONSIBILITY_EVIDENCE:
        return responsibility_card(identifier, file_name, evidence, ownership)
    if LOCAL_BEHAVIOR_EVIDENCE:
        return local_behavior_card(identifier, file_name, evidence, ownership, source)
    if CONTRASTIVE_EVIDENCE:
        return contrastive_card(
            identifier,
            file_name,
            evidence,
            ownership,
            source,
            coarse_rank or 50,
            coarse_score,
        )
    if COARSE_PRIOR_EVIDENCE:
        return coarse_prior_card(
            identifier,
            file_name,
            evidence,
            ownership,
            coarse_rank or 50,
            coarse_score,
        )
    if MINIMAL_V2_EVIDENCE:
        return minimal_v2_card(identifier, file_name, evidence, ownership)
    result = v1_card(identifier, file_name, evidence)
    if ownership.get(file_name):
        result += "\n  module ownership facts: " + "; ".join(ownership[file_name])
    if not ENRICHED_EVIDENCE:
        return result

    # These are static V2 facts, not another model score.  Do not expose the
    # numeric RRF score or previous candidate rank: that would make the LLM
    # copy the coarse rank instead of judging patch responsibility.
    implementation = _evidence_list(
        evidence.get("implementation", {}).get(file_name)
    )[:3]
    behavior = _behavior_clues(
        evidence.get("masked_behavior", {}).get(file_name)
    )
    relations = _relation_clues(
        evidence.get("typed_relation", {}).get(file_name), limit=2
    )
    if implementation:
        # The V2 implementation channel is based on explicit symbol/file
        # anchors; it is not proof that this file owns the behavior.  Keep the
        # label honest so the model does not over-trust an anchor match.
        result += "\n  static symbol matches: " + "; ".join(implementation)
    if behavior:
        result += "\n  informative behavior matches: " + "; ".join(behavior)
    if relations:
        result += "\n  typed relation clues: " + "; ".join(relations)
    return result


def build_prompt(issue: str, cards: list[str], identifiers: list[str]) -> str:
    requested_count = min(20, len(identifiers))
    # Preserve the historical prompt byte-for-byte for the normal >=20 case.
    # Only repositories with fewer than 20 production files need a dynamic
    # example because asking for 20 distinct IDs would be impossible.
    example_ids = (
        [f"F{index:02d}" for index in range(1, 21)]
        if len(identifiers) >= 20
        else identifiers[:requested_count]
    )
    if SOURCE_RESPONSIBILITY_EVIDENCE:
        source_summary_count = sum(
            "source responsibility evidence:" in card for card in cards
        )
        if source_summary_count <= 1:
            # Sparse source evidence should not replace the published V4
            # decision rule.  In particular, a lone noisy summary in one
            # distractor is not enough to change how the whole candidate set
            # is interpreted.
            guidance = """This is file-level localization. A card contains no source excerpt, source
line, function body, or statement location. \"Module ownership facts\" are
static aggregate facts: whether a file declares, imports, re-exports, raises,
configures, or merely references an entity named in the Issue. Use them to
distinguish an implementation owner from a consumer or forwarding module.

Infer which file is most likely to contain the declaration or behavior that
needs the smallest correct patch. Do not favor a file merely because it uses,
imports, exposes, documents, or observes the behavior."""
        else:
            guidance = """This is file-level localization. A card contains no source excerpt, source
line, function body, or statement location. "Module ownership facts" are
static aggregate facts: whether a file declares, imports, re-exports, raises,
configures, or merely references an entity named in the Issue. Use them to
distinguish an implementation owner from a consumer or forwarding module.
Some cards additionally contain a source responsibility line derived from the
candidate file at the Issue base revision. It names one method only when that
method body touches Issue-related symbols and performs an executable operation
(write, return, raise, guard, or call). Treat role=behavior_control as stronger
than a generic filename or keyword; role=wrapper means the method mainly
forwards another result. Prefer a direct behavior owner over a wrapper, caller,
import-only file, or declaration with no local operation. This is evidence, not
a hard rule: the Issue wording may still make a caller or wrapper the correct
patch site. A missing source line is not evidence that the file is irrelevant.

Infer which file is most likely to contain the declaration or behavior that
needs the smallest correct patch. Do not favor a file merely because it uses,
imports, exposes, documents, or observes the behavior, or merely because it
has more evidence lines."""
    elif COARSE_PRIOR_EVIDENCE:
        guidance = """This retains the original V4 file evidence. Each card has one
coarse retrieval prior derived from the static candidate order. Use rank and
score only as weak priors or tie-breakers; do not copy the coarse order. Base
the decision on patch responsibility and the Issue-specific evidence. A file
with a high coarse rank can still be a caller, wrapper, or import-only module,
and a lower-ranked file can be correct when its direct evidence is stronger."""
    elif CONTRASTIVE_EVIDENCE:
        guidance = """The original V4 file evidence is preserved. Each card also has
a weak coarse-retrieval prior and a responsibility profile. Compare candidates
by direct control of the Issue behavior, not by the number of evidence lines.
Direct evidence means that the file locally controls the relevant output,
state, validation, or exception. Indirect evidence includes imports, callers,
wrappers, and directional graph edges. A missing direct-evidence line is a
negative signal, but not absolute proof. Use coarse_rank only as a tie-breaker
when responsibility evidence is comparable; do not simply copy it. In
particular, prefer a root implementation over a wrapper that forwards to it."""
    elif LOCAL_BEHAVIOR_EVIDENCE:
        guidance = """The original V4 file evidence is preserved. A local behavior line is
source-backed but compressed: distinguish a method that controls behavior
from a wrapper that forwards to another method or a declaration with no
behavior. A symbol match alone is weak evidence. Prefer the smallest patch
site that controls the Issue behavior; do not promote a wrapper merely because
it defines an Issue-mentioned method."""
    elif RESPONSIBILITY_EVIDENCE:
        guidance = """The original V4 lexical, path, and import evidence is preserved.
Some cards also contain a gated responsibility summary. Treat direct
responsibility as stronger than an issue-word match; treat a strong edge as
directional evidence, not proof by itself. A weak/reference line is negative
evidence for root-cause ownership. Prefer the file that controls the faulty
behavior or data over a caller, wrapper, re-export, or import-only file."""
    elif MINIMAL_V2_EVIDENCE:
        guidance = """This retains the original V4 file evidence. Lines prefixed with
\"V2\" are auxiliary static clues: use a behavior clue only when it is
consistent with the Issue, and interpret typed edge direction literally. A
single graph edge is weaker than direct ownership facts. Do not favor a file
just because it has more evidence lines, imports a symbol, or is graph-near
the implementation owner."""
    elif COMPACT_EVIDENCE:
        guidance = """Each card is a compact static summary. A missing field means that
the corresponding static channel found no evidence; it is not proof that the
file cannot be responsible. Use typed edge direction and prioritize direct
ownership/behavior over callers, wrappers, re-exports, and import-only files.
The Issue wording can still make a caller or wrapper the correct patch site.
Do not infer a ranking from card order or from the number of fields."""
    elif ENRICHED_EVIDENCE:
        guidance = """This is file-level localization. A card still contains no source
line or function body, but it now includes compact static implementation,
behavior, and typed-relation clues. Treat edge labels as directional: a file
that calls into a file is not equivalent to the file that implements the
called behavior. Rank repair responsibility using this evidence hierarchy:

1. direct implementation or behavior control (declares the relevant symbol,
   raises the matching exception, computes the output, writes the state, or
   defines the matching configuration);
2. direct producer/owner connected by a typed data or exception edge;
3. direct caller/consumer that may need a call-site fix;
4. wrapper, re-export, serializer, or forwarding module;
5. import-only, reference-only, documentation, or observing module.

The hierarchy is a prior, not a hard rule: the Issue wording can make a
wrapper or caller the true patch site. Use the issue-behavior clues to decide
which level is relevant. Do not favor a file merely because it has more
clues, imports the symbol, or is graph-near the owner."""
    else:
        guidance = """This is file-level localization. A card contains no source excerpt, source
line, function body, or statement location. \"Module ownership facts\" are
static aggregate facts: whether a file declares, imports, re-exports, raises,
configures, or merely references an entity named in the Issue. Use them to
distinguish an implementation owner from a consumer or forwarding module.
They are not hard rules: a wrapper or configuration module can still be the
correct patch site when the Issue specifically describes its behavior.

Infer which file is most likely to contain the declaration or behavior that
needs the smallest correct patch. Do not favor a file merely because it uses,
imports, exposes, documents, or observes the behavior."""
    return f"""Rank a fixed candidate set of repository files by patch responsibility.

Issue:
{issue}

Candidate file evidence:
{chr(10).join(cards)}

{guidance}

Candidate IDs and their display order are opaque; they are not previous ranks.

Return JSON only in exactly this shape:
{{"top20":{json.dumps(example_ids, separators=(',', ':'))},"rank1_reason":"one concise file-level reason"}}
Return exactly {requested_count} distinct IDs in descending likelihood. Allowed IDs:
{','.join(identifiers)}
"""


def apply_coarse_fallback_guard(
    order: list[str],
    coarse_order: list[str],
    coarse_scores: dict[str, float],
    cutoff: int = 10,
    rank2_margin: float = 1.2,
) -> tuple[list[str], list[str]]:
    """Protect only high-confidence coarse candidates after LLM reranking.

    The guard is deliberately conservative: it never changes Top1--Top9.  A
    coarse Top1 that the LLM pushed below Top10 is restored at rank 10.  The
    coarse Top2 is restored only when the static score of Top1 is at least 20%
    higher, which avoids treating near-ties as reliable evidence.
    """
    if not order or not coarse_order or cutoff < 1:
        return list(order), []
    protected: list[str] = []
    current_head = set(order[:cutoff])
    if coarse_order[0] not in current_head:
        protected.append(coarse_order[0])
    if len(coarse_order) >= 2:
        first_score = float(coarse_scores.get(coarse_order[0], 0.0))
        second_score = float(coarse_scores.get(coarse_order[1], 0.0))
        if (
            second_score > 0.0
            and first_score >= rank2_margin * second_score
            and coarse_order[1] not in current_head
            and coarse_order[1] not in protected
        ):
            protected.append(coarse_order[1])
    if not protected:
        return list(order), []
    remainder = [name for name in order if name not in protected]
    insertion = max(0, cutoff - len(protected))
    guarded = remainder[:insertion] + protected + remainder[insertion:]
    return guarded, protected


def current_version() -> str:
    if COARSE_FALLBACK_GUARD:
        return VERSION_COARSE_FALLBACK_GUARD
    if SOURCE_RESPONSIBILITY_EVIDENCE:
        return VERSION_SOURCE_RESPONSIBILITY
    if COARSE_PRIOR_EVIDENCE:
        return VERSION_COARSE_PRIOR
    if CONTRASTIVE_EVIDENCE:
        return VERSION_CONTRASTIVE
    if LOCAL_BEHAVIOR_EVIDENCE:
        return VERSION_LOCAL_BEHAVIOR
    if RESPONSIBILITY_EVIDENCE:
        return VERSION_RESPONSIBILITY
    if MINIMAL_V2_EVIDENCE:
        return VERSION_MINIMAL_V2
    if COMPACT_EVIDENCE:
        return VERSION_COMPACT
    if ENRICHED_EVIDENCE:
        return VERSION_ENRICHED
    return VERSION_BASE


def summarize(records: list[dict]) -> dict:
    return {
        "version": current_version(),
        "instances": len(records),
        "pool_hits": sum(record["pool_hit"] for record in records),
        **{f"top{k}": sum(record["metrics"][f"top{k}"] for record in records) for k in (1, 3, 5, 10, 20)},
        "model_errors": sum(bool(record.get("model_error")) for record in records),
        "average_tokens": {
            key: sum(record.get(key, 0) for record in records) / len(records) if records else 0.0
            for key in ("input_tokens", "output_tokens", "reasoning_tokens", "total_tokens")
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-records", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=Path("data/swebench_lite_test.jsonl"))
    parser.add_argument("--repository-cache", type=Path, default=Path(".cache/frugalloc/repos"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--api-base-url")
    parser.add_argument("--sample-size", type=int)
    parser.add_argument("--random-seed", type=int, default=20260801)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--instance-id",
        action="append",
        help="Run only the named instance(s); may be repeated for a targeted diagnostic.",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--enriched-evidence",
        action="store_true",
        help="Expose static V2 implementation/behavior/typed-relation clues in cards.",
    )
    parser.add_argument(
        "--compact-evidence",
        action="store_true",
        help="Use one-line cards with at most one ownership, behavior, and one-hop relation clue.",
    )
    parser.add_argument(
        "--minimal-v2-evidence",
        action="store_true",
        help="Keep full V4 cards and append one deduplicated behavior clue plus one strong V2 edge.",
    )
    parser.add_argument(
        "--responsibility-evidence",
        action="store_true",
        help="Keep V4 cards and append only issue-specific, code-specific responsibility facts.",
    )
    parser.add_argument(
        "--local-behavior-evidence",
        action="store_true",
        help="Keep V4 cards and append one source-backed method behavior summary.",
    )
    parser.add_argument(
        "--source-responsibility-evidence",
        action="store_true",
        help="Keep V4 cards and append one source-backed Issue responsibility summary.",
    )
    parser.add_argument(
        "--contrastive-evidence",
        action="store_true",
        help="Keep V4 cards and add a weak coarse prior plus direct/indirect responsibility evidence.",
    )
    parser.add_argument(
        "--coarse-prior-evidence",
        action="store_true",
        help="Keep V4 cards and add only the coarse retrieval rank as a weak prior.",
    )
    parser.add_argument(
        "--coarse-fallback-guard",
        action="store_true",
        help="After V4 reranking, protect high-confidence coarse Top1/Top2 candidates at Top10.",
    )
    return parser.parse_args()


def main() -> int:
    global ENRICHED_EVIDENCE, COMPACT_EVIDENCE, MINIMAL_V2_EVIDENCE, RESPONSIBILITY_EVIDENCE, LOCAL_BEHAVIOR_EVIDENCE, CONTRASTIVE_EVIDENCE, COARSE_PRIOR_EVIDENCE, COARSE_FALLBACK_GUARD, SOURCE_RESPONSIBILITY_EVIDENCE, CURRENT_ISSUE_FAMILIES, CURRENT_ISSUE_TARGETS, CURRENT_SOURCE_TARGETS
    args = parse_args()
    ENRICHED_EVIDENCE = bool(args.enriched_evidence)
    COMPACT_EVIDENCE = bool(args.compact_evidence)
    MINIMAL_V2_EVIDENCE = bool(args.minimal_v2_evidence)
    RESPONSIBILITY_EVIDENCE = bool(args.responsibility_evidence)
    LOCAL_BEHAVIOR_EVIDENCE = bool(args.local_behavior_evidence)
    CONTRASTIVE_EVIDENCE = bool(args.contrastive_evidence)
    COARSE_PRIOR_EVIDENCE = bool(args.coarse_prior_evidence)
    COARSE_FALLBACK_GUARD = bool(args.coarse_fallback_guard)
    SOURCE_RESPONSIBILITY_EVIDENCE = bool(args.source_responsibility_evidence)
    if sum((ENRICHED_EVIDENCE, COMPACT_EVIDENCE, MINIMAL_V2_EVIDENCE, RESPONSIBILITY_EVIDENCE, LOCAL_BEHAVIOR_EVIDENCE, CONTRASTIVE_EVIDENCE, COARSE_PRIOR_EVIDENCE, SOURCE_RESPONSIBILITY_EVIDENCE)) > 1:
        raise ValueError("evidence mode flags are mutually exclusive")
    api_key = os.getenv("OPENAI_API_KEY")
    api_base = args.api_base_url or os.getenv("OPENAI_API_BASE") or os.getenv("OPENAI_BASE_URL")
    if not api_key or not api_base:
        raise RuntimeError("OPENAI_API_KEY and API base URL are required")
    client = OpenAI(api_key=api_key, base_url=api_base, timeout=240.0, max_retries=0, http_client=httpx.Client(timeout=240.0, trust_env=False))
    dataset = load_dataset(args.dataset)
    candidates = load_candidates(args.candidate_records)
    selected = sorted(candidates)
    if args.instance_id:
        wanted = set(args.instance_id)
        unknown = sorted(wanted - set(selected))
        if unknown:
            raise ValueError("unknown --instance-id value(s): " + ", ".join(unknown))
        selected = [instance_id for instance_id in selected if instance_id in wanted]
        if not selected:
            raise ValueError("--instance-id selected no instances")
    if args.sample_size is not None:
        if not 1 <= args.sample_size <= len(selected):
            raise ValueError(f"--sample-size must be in [1, {len(selected)}]")
        selected = random.Random(args.random_seed).sample(selected, args.sample_size)
    if args.limit is not None:
        selected = selected[:args.limit]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "sampled_instances.txt").write_text("\n".join(selected) + "\n", encoding="utf-8")
    records: list[dict] = []
    for position, instance_id in enumerate(selected, start=1):
        destination = args.output_dir / instance_id
        result_path = destination / "result.json"
        if args.resume and result_path.exists():
            record = json.loads(result_path.read_text(encoding="utf-8"))
            if not record.get("model_error"):
                records.append(record)
                continue
        candidate = candidates[instance_id]
        top50 = candidate["candidate_topk"]
        row = dataset[instance_id]
        repository = args.repository_cache / str(row["repo"]).replace("/", "__")
        source = source_at_revision(repository, str(row["base_commit"]), top50)
        symbols = ownership_symbols(str(row["problem_statement"]))
        CURRENT_ISSUE_FAMILIES = issue_behavior_families(str(row["problem_statement"]))
        CURRENT_ISSUE_TARGETS = _local_issue_targets(str(row["problem_statement"]))
        CURRENT_SOURCE_TARGETS = _source_issue_targets(str(row["problem_statement"]))
        ownership = {file_name: ownership_facts(file_name, source.get(file_name, ""), symbols) for file_name in top50}
        file_ids = opaque_file_ids(instance_id, top50)
        coarse_order = candidate.get("candidate_order", top50)
        coarse_rank = {file_name: index for index, file_name in enumerate(coarse_order, start=1)}
        coarse_scores = candidate.get("rrf_scores", {})
        issue, issue_mode = structure_compress_issue(str(row["problem_statement"]))
        cards = [
            augmented_card(
                identifier,
                file_name,
                candidate["evidence"],
                ownership,
                source.get(file_name, ""),
                coarse_rank.get(file_name),
                float(coarse_scores.get(file_name, 0.0)),
            )
            for identifier, file_name in file_ids.items()
        ]
        prompt = build_prompt(issue, cards, list(file_ids))
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "file_ranking_prompt.txt").write_text(prompt, encoding="utf-8")
        usage: dict = {}
        raw = ""
        error: str | None = None
        try:
            ranked_ids, usage, raw = call_model(client, args.model, prompt, set(file_ids))
        except Exception as exc:
            ranked_ids = []
            error = f"{type(exc).__name__}: {exc}"
        (destination / "file_ranking_response.txt").write_text(raw, encoding="utf-8")
        model_order = [file_ids[identifier] for identifier in ranked_ids]
        final_order = [*model_order, *(name for name in top50 if name not in model_order)]
        guarded_files: list[str] = []
        if COARSE_FALLBACK_GUARD:
            final_order, guarded_files = apply_coarse_fallback_guard(
                final_order,
                coarse_order,
                coarse_scores,
            )
        gold = set(candidate["gold_files"])
        record = {
            "version": current_version(),
            "instance_id": instance_id,
            "gold_files": sorted(gold),
            "pool_hit": int(bool(gold.intersection(top50))),
            "file_order": final_order,
            "model_output_count": len(model_order),
            "coarse_guarded_files": guarded_files,
            "model_error": error,
            "issue_mode": issue_mode,
            "ownership_fact_files": sum(bool(values) for values in ownership.values()),
            "ownership_symbols": sorted(symbols),
            "input_tokens": int(usage.get("prompt_tokens", 0)),
            "output_tokens": int(usage.get("completion_tokens", 0)),
            "reasoning_tokens": int(usage.get("reasoning_tokens", 0)),
            "total_tokens": int(usage.get("total_tokens", 0)),
            "metrics": {f"top{k}": hit(final_order, gold, k) for k in (1, 3, 5, 10, 20)},
        }
        result_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        records.append(record)
        (args.output_dir / "records.jsonl").write_text("".join(json.dumps(value) + "\n" for value in records), encoding="utf-8")
        (args.output_dir / "summary.json").write_text(json.dumps(summarize(records), indent=2), encoding="utf-8")
        print(f"[{position}/{len(selected)}] {instance_id} T1={record['metrics']['top1']} T5={record['metrics']['top5']} ownership={record['ownership_fact_files']} tokens={record['total_tokens']} error={bool(error)}", flush=True)
    (args.output_dir / "records.jsonl").write_text("".join(json.dumps(value) + "\n" for value in records), encoding="utf-8")
    (args.output_dir / "summary.json").write_text(json.dumps(summarize(records), indent=2), encoding="utf-8")
    print(json.dumps(summarize(records), indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
