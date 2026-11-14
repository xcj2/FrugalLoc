"""Context-aware patch-to-function mapping.

The historical mapper trusts unified-diff hunk line numbers.  A few SWE-bench
patches have stale offsets while their old-side context still matches the base
file.  This module locates each hunk by that context before assigning changed
lines to methods, and falls back to the historical mapping when context cannot
be located.
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

from swebench_static_stage1 import (
    HUNK_RE,
    method_touched_by_patch,
    patch_added_old_line_texts,
    patch_changed_old_line_events,
)


def _hunks(patch: str):
    current_file: str | None = None
    current: dict | None = None
    for line in patch.splitlines():
        if line.startswith("+++ b/"):
            current_file = line[6:].strip()
            continue
        match = HUNK_RE.match(line)
        if match:
            if current is not None:
                yield current
            current = {
                "file": current_file,
                "old_start": int(match.group(1)),
                "lines": [],
            }
            continue
        if current is not None and line.startswith((" ", "+", "-")):
            current["lines"].append(line)
    if current is not None:
        yield current


def _locate_old_lines(source: list[str], old_lines: list[str]) -> int | None:
    if not old_lines or len(old_lines) > len(source):
        return None
    first = old_lines[0]
    starts = [index for index, line in enumerate(source) if line == first]
    for start in starts:
        if source[start : start + len(old_lines)] == old_lines:
            return start + 1
    # Whitespace-only differences are uncommon, but safe to tolerate because
    # line indentation is retained in the diff and method mapping uses ranges.
    normalized = [line.rstrip() for line in old_lines]
    for start in starts:
        if [line.rstrip() for line in source[start : start + len(old_lines)]] == normalized:
            return start + 1
    return None


def contextual_changed_events(
    patch: str,
    repository: Path,
) -> tuple[dict[str, list[tuple[int, str]]], dict[str, list[tuple[int, str]]], set[str]]:
    """Return resolved change events, added text, and files needing fallback."""
    changed: dict[str, list[tuple[int, str]]] = defaultdict(list)
    added: dict[str, list[tuple[int, str]]] = defaultdict(list)
    unresolved: set[str] = set()
    source_cache: dict[str, list[str] | None] = {}

    for hunk in _hunks(patch):
        file_name = hunk.get("file")
        if not file_name:
            continue
        if file_name not in source_cache:
            try:
                source_cache[file_name] = (repository / file_name).read_text(
                    encoding="utf-8", errors="replace"
                ).splitlines()
            except OSError:
                source_cache[file_name] = None
        source = source_cache[file_name]
        old_lines = [line[1:] for line in hunk["lines"] if line.startswith((" ", "-"))]
        start = _locate_old_lines(source or [], old_lines)
        if start is None:
            unresolved.add(file_name)
            continue
        cursor = start
        for line in hunk["lines"]:
            if line.startswith("-"):
                changed[file_name].append((cursor, "remove"))
                cursor += 1
            elif line.startswith("+"):
                changed[file_name].append((cursor, "add"))
                added[file_name].append((cursor, line[1:]))
            else:
                cursor += 1
    return changed, added, unresolved


def gold_labels_contextual(bundle, patch: str, repository: Path) -> tuple[set[str], bool]:
    """Map a patch to function labels; return labels and fallback indicator."""
    contextual, added, unresolved = contextual_changed_events(patch, repository)
    fallback = patch_changed_old_line_events(patch)
    changed: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for file_name in set(fallback) | set(contextual):
        if file_name in unresolved or not contextual.get(file_name):
            changed[file_name].extend(fallback.get(file_name, ()))
        else:
            changed[file_name].extend(contextual[file_name])
    added_fallback = patch_added_old_line_texts(patch)
    for file_name in set(added_fallback) | set(added):
        if file_name in unresolved or not added.get(file_name):
            added[file_name] = list(added_fallback.get(file_name, ()))

    source_cache: dict[str, list[str] | None] = {}

    def body_insertion_at_method_end(method, line: int) -> bool:
        if line != method.end + 1:
            return False
        if method.file not in source_cache:
            try:
                source_cache[method.file] = (repository / method.file).read_text(
                    encoding="utf-8", errors="replace"
                ).splitlines()
            except OSError:
                source_cache[method.file] = None
        source_lines = source_cache[method.file]
        if not source_lines or not 1 <= method.start <= len(source_lines):
            return False
        definition = source_lines[method.start - 1]
        definition_indent = len(definition) - len(definition.lstrip(" \t"))
        for added_line, text in added.get(method.file, ()):
            if added_line != line or not text.strip():
                continue
            indent = len(text) - len(text.lstrip(" \t"))
            stripped = text.lstrip()
            if indent > definition_indent and not stripped.startswith(
                ("def ", "async def ", "class ")
            ):
                return True
        return False

    labels = {
        method.label
        for method in bundle.methods
        if method_touched_by_patch(method.start, method.end, changed.get(method.file, []))
        or any(
            body_insertion_at_method_end(method, line)
            for line, kind in changed.get(method.file, [])
            if kind == "add"
        )
    }
    return labels, bool(unresolved)
