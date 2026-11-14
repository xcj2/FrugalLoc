#!/usr/bin/env python3
"""Statement-level two-stage localization over V8 function Top10.

The script deliberately keeps the function gate and the statement ranker
separate.  It consumes the final V8 function ranking, builds executable
statement candidates from the cached local program graphs, performs a static
coarse ranking using issue/slice/structure evidence, and optionally asks
qwen3.7-plus to rerank the coarse candidates from compact code images.

The primary labels follow BugCerberus: only executable statements whose base
version spans overlap deleted/modified old-side patch lines are positive.
Addition-only instances are retained for diagnostics but are excluded from
the primary accuracy denominator.
"""

from __future__ import annotations

import argparse
import ast
import base64
import io
import json
import keyword
import math
import os
import re
import time
import tokenize
from collections import defaultdict, deque
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable

import httpx
from openai import OpenAI
from PIL import Image, ImageDraw, ImageFont

from swebench_program_graph_v11 import GraphBundle, LocalProgramGraph, load_bundle
from swebench_stage1_static_graph_v10 import extract_line_anchors, source_path_matches
from swebench_static_stage1 import (
    dataset_frame,
    ensure_checkout,
    patch_changed_old_line_events,
    split_identifier,
)


MODEL = "qwen3.7-plus"
ID_RE = re.compile(r"^S(\d{1,4})$", re.I)
FUNCTION_ID_RE = re.compile(r"^C(\d{1,4})$", re.I)
EXCEPTION_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*(?:Error|Exception|Warning)\b")
CONTROL_RE = re.compile(r"^\s*(?:if|elif|else|for|while|try|except|finally|with|match|case|assert)\b")
EXIT_RE = re.compile(r"^\s*(?:return|raise|yield)\b")
ASSIGN_RE = re.compile(r"(?:^|\s)[A-Za-z_][A-Za-z0-9_.\[\]]*\s*(?:=|\+=|-=|\*=|/=|//=|%=|\|=|&=|\^=|<<=|>>=)")
MUTATION_RE = re.compile(r"\.(?:append|extend|update|add|remove|discard|pop|clear|setdefault)\s*\(")
COMPOUND_KINDS = {
    "If", "For", "AsyncFor", "While", "With", "AsyncWith", "Try", "Match",
    "FunctionDef", "AsyncFunctionDef", "ClassDef",
}
NON_SUBSTANTIVE_KINDS = {"Pass"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--function-records", type=Path, required=True,
                        help="V8 final function records.jsonl; final_candidate_ids must be V8 output order.")
    parser.add_argument("--stage1-records", type=Path,
                        default=Path("runs/function/records.jsonl"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--graph-cache", type=Path, default=Path(".cache/frugalloc/graphs"))
    parser.add_argument("--repo-cache", type=Path, default=Path(".cache/frugalloc/repos"))
    parser.add_argument("--dataset-cache", type=Path, default=Path(".cache/frugalloc/datasets"))
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--api-base-url")
    parser.add_argument("--function-top-k", type=int, default=10)
    parser.add_argument("--coarse-k", type=int, default=48)
    parser.add_argument("--final-size", type=int, default=10)
    parser.add_argument("--max-per-function", type=int, default=16)
    parser.add_argument("--issue-chars", type=int, default=6000)
    parser.add_argument("--image-width", type=int, default=1800)
    parser.add_argument("--max-image-height", type=int, default=1500)
    parser.add_argument("--input-mode", choices=("image", "text", "both"), default="image")
    parser.add_argument("--skip-llm", action="store_true",
                        help="Only build and score static candidates; final ranking is the coarse order.")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--instance-ids-file", type=Path)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_instance_ids(path: Path | None) -> set[str] | None:
    if path is None:
        return None
    text = path.read_text(encoding="utf-8")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return {line.strip() for line in text.splitlines() if line.strip()}
    values = payload.get("instance_ids", []) if isinstance(payload, dict) else payload
    if not isinstance(values, list):
        raise ValueError("instance IDs file must contain a JSON list or instance_ids field")
    return {str(value.get("instance_id")) if isinstance(value, dict) else str(value) for value in values}


def normalize_id(value: object, prefix: str, allowed: set[str]) -> str | None:
    pattern = FUNCTION_ID_RE if prefix == "C" else ID_RE
    match = pattern.match(str(value).strip())
    if not match:
        return None
    candidate = f"{prefix}{int(match.group(1)):0{2 if prefix == 'C' else 3}d}"
    return candidate if candidate in allowed else None


def parse_json_object(raw: str) -> dict:
    decoder = json.JSONDecoder()
    for position, char in enumerate(raw):
        if char != "{":
            continue
        try:
            payload, _ = decoder.raw_decode(raw[position:])
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            return payload
    raise ValueError("no JSON object in model response")


def parse_statement_ids(raw: str, expected: int, allowed: set[str]) -> list[str]:
    payload = parse_json_object(raw)
    values = payload.get("ranked_statement_ids")
    if not isinstance(values, list):
        raise ValueError("ranked_statement_ids is not a list")
    result: list[str] = []
    for value in values:
        candidate = normalize_id(value, "S", allowed)
        if candidate and candidate not in result:
            result.append(candidate)
    if len(result) != expected:
        raise ValueError(f"expected {expected} statement IDs, got {result}")
    return result


def response_usage(response: object) -> dict:
    usage = getattr(response, "usage", None)
    if usage is None:
        return {}
    if hasattr(usage, "model_dump"):
        return usage.model_dump(exclude_none=True)
    return dict(usage) if isinstance(usage, dict) else {}


def thinking_control(model: str) -> dict:
    """Use DeepSeek's documented switch while preserving the legacy setting."""
    if str(model).lower().startswith("deepseek"):
        return {"thinking": {"type": "disabled"}}
    return {"enable_thinking": False}


def call_text_model(client: OpenAI, model: str, content: list[dict], max_completion_tokens: int = 1024) -> tuple[str, dict]:
    last_error: Exception | None = None
    for attempt in range(1, 3):
        try:
            stream = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": content}],
                temperature=0,
                max_completion_tokens=max_completion_tokens,
                extra_body=thinking_control(model),
                stream=True,
                stream_options={"include_usage": True},
            )
            parts: list[str] = []
            usage: dict = {}
            for chunk in stream:
                if chunk.choices:
                    value = chunk.choices[0].delta.content
                    if isinstance(value, str):
                        parts.append(value)
                chunk_usage = response_usage(chunk)
                if chunk_usage:
                    usage = chunk_usage
            answer = "".join(parts).strip()
            if not answer:
                raise RuntimeError("empty model response")
            return answer, usage
        except Exception as exc:
            last_error = exc
            if attempt < 2:
                time.sleep(2 * attempt)
    raise RuntimeError(str(last_error))


def data_url(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def compact_text(value: str, limit: int = 420) -> str:
    value = " ".join(value.split())
    return value if len(value) <= limit else value[: limit - 1] + "…"


def norm01(values: Iterable[float]) -> list[float]:
    values = list(values)
    if not values:
        return []
    low, high = min(values), max(values)
    if high <= low:
        return [0.0 for _ in values]
    return [(value - low) / (high - low) for value in values]


def line_set(events: list[tuple[int, str]], kind: str) -> set[int]:
    return {line for line, event_kind in events if event_kind == kind}


def method_label(bundle: GraphBundle, method_index: int) -> str:
    return bundle.methods[method_index].label


def resolve_function_candidates(
    function_record: dict,
    stage1_record: dict,
    function_top_k: int,
) -> tuple[list[dict], dict]:
    """Map V8 C-IDs back to the exact Stage-1 method records.

    V8 historically saved only C IDs, while the Stage-1 record preserves the
    method_index and label.  Current V8 card construction numbers cards by
    Stage-1 ranked position, so C01 maps to ranked_candidates[0].
    """
    ids = function_record.get("final_candidate_ids") or []
    stage1_ranked = stage1_record.get("ranked_candidates") or []
    resolved: list[dict] = []
    warnings: list[str] = []
    if len(ids) < function_top_k:
        warnings.append(f"V8 record has {len(ids)} final functions; requested {function_top_k}. "
                        "Rerun V8 with --output-size 10 before the primary run.")
    for rank, value in enumerate(ids[:function_top_k], start=1):
        match = FUNCTION_ID_RE.match(str(value).strip())
        if not match:
            continue
        position = int(match.group(1)) - 1
        if not (0 <= position < len(stage1_ranked)):
            warnings.append(f"{value} has no Stage-1 candidate")
            continue
        item = dict(stage1_ranked[position])
        item["function_rank"] = rank
        item["function_id"] = f"C{position + 1:02d}"
        resolved.append(item)
    return resolved, {"warnings": warnings, "available": len(resolved), "requested": function_top_k}


def parse_source_tree(repository: Path, file_name: str) -> tuple[ast.AST | None, str, list[str]]:
    path = repository / file_name
    try:
        source = path.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(source, filename=str(path))
    except (OSError, SyntaxError, ValueError):
        return None, "", []
    return tree, source, source.splitlines()


def statement_header_end(node: ast.AST, default_end: int) -> int:
    """Return the end line of a compound statement's own header.

    The cached graph stores the full AST span for ``if``/``try``/etc.  Using
    that span as a gold interval would make an inner changed line falsely hit
    the parent.  The first body line gives a safe header boundary, including
    multiline conditions.
    """
    if type(node).__name__ not in COMPOUND_KINDS:
        return default_end
    body = getattr(node, "body", None)
    if isinstance(body, list) and body:
        first = getattr(body[0], "lineno", 0)
        if first and first > getattr(node, "lineno", 0):
            return first - 1
    return int(getattr(node, "lineno", default_end))


def source_span_lookup(tree: ast.AST) -> dict[tuple[str, int, int, int], tuple[int, int]]:
    spans: dict[tuple[str, int, int, int], tuple[int, int]] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.stmt):
            continue
        start = int(getattr(node, "lineno", 0))
        end = int(getattr(node, "end_lineno", start))
        col = int(getattr(node, "col_offset", 0))
        key = (type(node).__name__, start, end, col)
        spans.setdefault(key, (start, statement_header_end(node, end)))
    return spans


def substantive_statement(kind: str, text: str) -> bool:
    stripped = text.strip()
    if not stripped or kind in NON_SUBSTANTIVE_KINDS:
        return False
    if stripped.startswith("#"):
        return False
    if kind == "Expr":
        try:
            expression = ast.parse(stripped, mode="eval").body
        except SyntaxError:
            expression = None
        if isinstance(expression, ast.Constant) and isinstance(expression.value, str):
            return False
    return True


def local_edges(graph: LocalProgramGraph) -> tuple[dict[int, set[int]], dict[int, set[int]]]:
    forward: dict[int, set[int]] = defaultdict(set)
    backward: dict[int, set[int]] = defaultdict(set)
    for source, target in [*graph.ddg_edges, *graph.cdg_edges]:
        if source in graph.statement_text and target in graph.statement_text:
            forward[source].add(target)
            backward[target].add(source)
    return forward, backward


def bounded_slice(start: int, adjacency: dict[int, set[int]], max_nodes: int = 8, max_hops: int = 3) -> list[int]:
    result: list[int] = []
    queue = deque([(start, 0)])
    visited = {start}
    while queue and len(result) < max_nodes:
        node, depth = queue.popleft()
        if node != start:
            result.append(node)
        if depth >= max_hops:
            continue
        for target in sorted(adjacency.get(node, ())):
            if target not in visited:
                visited.add(target)
                queue.append((target, depth + 1))
    return result


def method_call_neighbors(bundle: GraphBundle, method_index: int) -> tuple[list[int], list[int]]:
    method_nodes = {
        node_id: node_id
        for node_id, kind in enumerate(bundle.repository_graph.node_types[:len(bundle.methods)])
        if kind == "method"
    }
    node_to_method = {node_id: index for index, node_id in method_nodes.items()}
    current = method_nodes.get(method_index)
    if current is None:
        return [], []
    callees: list[int] = []
    callers: list[int] = []
    for source, target in bundle.repository_graph.edges.get("calls", []):
        if source == current and target in node_to_method:
            callees.append(node_to_method[target])
        if target == current and source in node_to_method:
            callers.append(node_to_method[source])
    return sorted(set(callees)), sorted(set(callers))


@dataclass
class StatementCandidate:
    id: str
    method_index: int
    function_rank: int
    function_id: str
    function_label: str
    file: str
    qualname: str
    kind: str
    start: int
    end: int
    node_id: int
    text: str
    definitions: tuple[str, ...]
    uses: tuple[str, ...]
    backward_ids: list[int]
    forward_ids: list[int]
    backward_text: list[str]
    forward_text: list[str]
    callee_methods: list[str]
    caller_methods: list[str]
    lexical_score: float = 0.0
    line_score: float = 0.0
    slice_score: float = 0.0
    role_score: float = 0.0
    function_prior: float = 0.0
    static_score: float = 0.0
    coarse_rank: int = 0
    coarse_selected: bool = False

    def as_json(self) -> dict:
        return asdict(self)

    def audit_json(self) -> dict:
        """Persist enough candidate metadata to audit coarse recall later."""
        return {
            "id": self.id,
            "method_index": self.method_index,
            "function_rank": self.function_rank,
            "function_id": self.function_id,
            "function_label": self.function_label,
            "file": self.file,
            "qualname": self.qualname,
            "kind": self.kind,
            "start": self.start,
            "end": self.end,
            "node_id": self.node_id,
            "text": self.text,
            "definitions": list(self.definitions),
            "uses": list(self.uses),
            "backward_ids": self.backward_ids,
            "forward_ids": self.forward_ids,
            "callee_methods": self.callee_methods,
            "caller_methods": self.caller_methods,
            "lexical_score": self.lexical_score,
            "line_score": self.line_score,
            "slice_score": self.slice_score,
            "role_score": self.role_score,
            "function_prior": self.function_prior,
            "static_score": self.static_score,
            "coarse_rank": self.coarse_rank,
            "coarse_selected": self.coarse_selected,
        }


def build_statement_candidates(
    bundle: GraphBundle,
    repository: Path,
    functions: list[dict],
    issue: str,
    coarse_k: int,
    max_per_function: int,
) -> tuple[list[StatementCandidate], list[StatementCandidate]]:
    issue_tokens = set(split_identifier(issue))
    issue_lower = issue.lower()
    line_anchors = extract_line_anchors(issue)
    by_method_rank = {int(item["method_index"]): item for item in functions if isinstance(item.get("method_index"), int)}
    source_cache: dict[str, tuple[ast.AST | None, str, list[str], dict[tuple[str, int, int, int], tuple[int, int]]]] = {}
    raw: list[StatementCandidate] = []
    for method_index, function in sorted(by_method_rank.items(), key=lambda pair: pair[1].get("function_rank", 999)):
        if not (0 <= method_index < len(bundle.methods)):
            continue
        method = bundle.methods[method_index]
        if method.file not in source_cache:
            tree, source, lines = parse_source_tree(repository, method.file)
            source_cache[method.file] = (tree, source, lines, source_span_lookup(tree) if tree else {})
        tree, _source, source_lines, spans = source_cache[method.file]
        graph = next((item for item in bundle.local_graphs if item.method_index == method_index), None)
        if graph is None:
            continue
        forward, backward = local_edges(graph)
        id_to_text = graph.statement_text
        callee_indices, caller_indices = method_call_neighbors(bundle, method_index)
        callee_labels = [bundle.methods[index].label for index in callee_indices if index < len(bundle.methods)][:8]
        caller_labels = [bundle.methods[index].label for index in caller_indices if index < len(bundle.methods)][:8]
        for node_id, text_value in sorted(graph.statement_text.items(), key=lambda pair: (graph.nodes[pair[0]][1], pair[0])):
            kind, node_start, node_end, col = graph.nodes[node_id]
            if not substantive_statement(kind, text_value):
                continue
            start, end = node_start, node_end
            if spans:
                start, end = spans.get((kind, node_start, node_end, col), (node_start, node_end))
            # ``ast.get_source_segment`` for a compound node contains the
            # entire body.  That duplicates nested statements in the image
            # and lets a parent ``if/try/for`` inherit the body's vocabulary.
            # Use only the node's own header span for ranking and display.
            candidate_text = text_value
            if kind in COMPOUND_KINDS and source_lines and start > 0 and end >= start:
                header = "\n".join(source_lines[start - 1:min(end, len(source_lines))]).strip()
                if header:
                    candidate_text = header
            candidate_text = compact_text(candidate_text, 700)
            back_nodes = bounded_slice(node_id, backward)
            forward_nodes = bounded_slice(node_id, forward)
            tokens = set(split_identifier(candidate_text))
            overlap = len(tokens & issue_tokens)
            lexical = overlap / math.sqrt(max(1, len(tokens)))
            line_score = 0.0
            for path, line, weight, _reason in line_anchors:
                if source_path_matches(method.file, path) and start <= line <= end:
                    line_score = max(line_score, float(weight))
            # A local slice is useful only if it carries issue vocabulary;
            # slice length by itself is not a relevance signal.
            slice_tokens = set(split_identifier(" ".join(
                [candidate_text, *(id_to_text.get(node, "") for node in [*back_nodes, *forward_nodes])]
            )))
            slice_score = len(slice_tokens & issue_tokens) / math.sqrt(max(1, len(slice_tokens)))
            normalized = candidate_text.strip().lower()
            role = 0.0
            if CONTROL_RE.search(normalized):
                role += 0.10
            if EXCEPTION_RE.search(candidate_text):
                role += 0.08
            if EXIT_RE.search(normalized):
                role += 0.06
            if ASSIGN_RE.search(candidate_text) or MUTATION_RE.search(candidate_text):
                role += 0.05
            if any(word in issue_lower for word in ("exception", "error", "raise", "invalid")) and EXCEPTION_RE.search(candidate_text):
                role += 0.06
            function_rank = int(function.get("function_rank", 999))
            function_prior = 1.0 / max(1, function_rank)
            candidate = StatementCandidate(
                id="",
                method_index=method_index,
                function_rank=function_rank,
                function_id=str(function.get("function_id", f"C{function_rank:02d}")),
                function_label=method.label,
                file=method.file,
                qualname=method.qualname,
                kind=kind,
                start=int(start),
                end=int(end),
                node_id=node_id,
                text=candidate_text,
                definitions=tuple(graph.definitions.get(node_id, ())),
                uses=tuple(graph.uses.get(node_id, ())),
                backward_ids=back_nodes,
                forward_ids=forward_nodes,
                backward_text=[id_to_text.get(node, "") for node in back_nodes],
                forward_text=[id_to_text.get(node, "") for node in forward_nodes],
                callee_methods=callee_labels,
                caller_methods=caller_labels,
                lexical_score=lexical,
                line_score=line_score,
                slice_score=slice_score,
                role_score=role,
                function_prior=function_prior,
            )
            raw.append(candidate)

    if not raw:
        return [], []
    # Repaired V1 mainline: retain the transparent fixed-weight static ranker.
    # RRF variants are kept as ablations, not as the primary configuration.
    lexical = norm01(item.lexical_score for item in raw)
    line = norm01(item.line_score for item in raw)
    slice_values = norm01(item.slice_score for item in raw)
    role = norm01(item.role_score for item in raw)
    prior = norm01(item.function_prior for item in raw)
    for item, l, a, s, r, p in zip(raw, lexical, line, slice_values, role, prior):
        item.static_score = 0.30 * l + 0.25 * a + 0.27 * s + 0.10 * r + 0.08 * p

    ordered = sorted(raw, key=lambda item: (-item.static_score, item.function_rank, item.file, item.start, item.node_id))
    # IDs cover every statement in the V8 Top10 function gate.  The prompt
    # receives only the coarse subset, but keeping IDs for the full gate lets
    # us distinguish "coarse ranker dropped the gold" from "V8 missed it".
    for number, item in enumerate(ordered, start=1):
        item.id = f"S{number:03d}"
    selected: list[StatementCandidate] = []
    counts: dict[int, int] = defaultdict(int)
    # Preserve one candidate per V8 function when the global budget permits it.
    # The ordering within this pass is still the fused RRF ordering; this is a
    # diversity safeguard, not a separate score or hand-tuned channel weight.
    selected_ids: set[int] = set()
    for item in ordered:
        if len(selected) >= coarse_k:
            break
        if counts[item.method_index] != 0:
            continue
        item.coarse_selected = True
        selected.append(item)
        counts[item.method_index] += 1
        selected_ids.add(id(item))
    for item in ordered:
        if len(selected) >= coarse_k:
            break
        if id(item) in selected_ids:
            continue
        if counts[item.method_index] >= max_per_function:
            continue
        item.coarse_selected = True
        selected.append(item)
        counts[item.method_index] += 1
        selected_ids.add(id(item))
    # If there are fewer than coarse_k candidates because of the per-function
    # cap, fill from the remaining ordered list without the cap.
    if len(selected) < min(coarse_k, len(ordered)):
        selected_ids = {id(item) for item in selected}
        for item in ordered:
            if id(item) in selected_ids:
                continue
            item.coarse_selected = True
            selected.append(item)
            if len(selected) >= coarse_k:
                break
    selected.sort(key=lambda item: (-item.static_score, item.function_rank, item.file, item.start, item.node_id))
    selected_set = {id(item) for item in selected}
    for rank, item in enumerate(selected, start=1):
        item.coarse_rank = rank
    for item in ordered:
        if id(item) not in selected_set:
            item.coarse_rank = 0
    return ordered, selected


def slice_line(candidate: StatementCandidate, direction: str) -> str:
    values = candidate.backward_text if direction == "back" else candidate.forward_text
    if not values:
        return "-"
    return " || ".join(compact_text(value, 180) for value in values[:5])


def text_candidate_lines(candidates: list[StatementCandidate]) -> str:
    lines: list[str] = []
    for item in candidates:
        lines.append(
            f"{item.id}|{item.file}:{item.start}-{item.end}|fn={item.qualname}|kind={item.kind}|"
            f"code={compact_text(item.text)}|back={slice_line(item, 'back')}|forward={slice_line(item, 'forward')}|"
            f"defs={','.join(item.definitions[:6]) or '-'}|uses={','.join(item.uses[:6]) or '-'}|"
            f"calls={','.join(item.callee_methods[:3]) or '-'}|called_by={','.join(item.caller_methods[:3]) or '-'}|"
            f"static={item.static_score:.3f}|function_rank={item.function_rank}"
        )
    return "\n".join(lines)


def load_font(size: int, bold: bool = False):
    from _release_paths import configured_fonts, fallback_fonts
    candidates = configured_fonts(bold) + [
        Path("C:/Windows/Fonts/consolab.ttf" if bold else "C:/Windows/Fonts/consola.ttf"),
        Path("C:/Windows/Fonts/DejaVuSansMono-Bold.ttf" if bold else "C:/Windows/Fonts/DejaVuSansMono.ttf"),
    ]
    candidates += fallback_fonts(bold)
    for path in candidates:
        if path.exists():
            try:
                return ImageFont.truetype(str(path), size)
            except OSError:
                pass
    return ImageFont.load_default()


def wrap_for_image(value: str, width: int = 105) -> list[str]:
    value = compact_text(value, 1000)
    if len(value) <= width:
        return [value]
    return [value[index:index + width] for index in range(0, len(value), width)]


def wrap_code_for_image(value: str, width: int = 105) -> list[str]:
    """Wrap a rendered code line without collapsing its structural markers."""
    if not value:
        return [""]
    return [value[index:index + width] for index in range(0, len(value), width)]


def function_docstring_lines(source: str, method_start: int, method_end: int) -> set[int]:
    """Return line numbers occupied by the matched function's leading docstring."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return set()
    matches = [
        node for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and int(getattr(node, "lineno", -1)) == method_start
        and int(getattr(node, "end_lineno", method_end)) <= method_end
    ]
    if not matches:
        return set()
    node = min(matches, key=lambda item: int(getattr(item, "end_lineno", method_end)))
    if not node.body:
        return set()
    first = node.body[0]
    if not (
        isinstance(first, ast.Expr)
        and isinstance(getattr(first, "value", None), ast.Constant)
        and isinstance(first.value.value, str)
    ):
        return set()
    start = int(getattr(first, "lineno", 0))
    end = int(getattr(first, "end_lineno", start))
    return set(range(start, end + 1))


def render_panels(
    candidates: list[StatementCandidate],
    bundle: GraphBundle,
    repository: Path,
    output: Path,
    width: int,
    max_height: int,
) -> list[Path]:
    output.mkdir(parents=True, exist_ok=True)
    font = load_font(23)
    title_font = load_font(27, bold=True)
    small_font = load_font(19)
    panels: list[Path] = []
    # Render one compact full-function context per function.  Candidate source
    # text is not repeated; candidate lines are highlighted in place and the
    # legend carries only a compact ID/line index.
    by_function: dict[tuple[int, str], list[StatementCandidate]] = defaultdict(list)
    function_order: list[tuple[int, str]] = []
    for item in candidates:
        key = (item.method_index, item.function_label)
        if key not in by_function:
            function_order.append(key)
        by_function[key].append(item)
    panel_index = 0
    body_rows_per_panel = max(1, (max_height - 104) // 34)
    for key in function_order:
        group = by_function[key]
        method_index = group[0].method_index
        method = bundle.methods[method_index]
        source_path = repository / method.file
        try:
            source = source_path.read_text(encoding="utf-8", errors="replace")
            source_lines = source.splitlines()
            docstring_lines = function_docstring_lines(source, method.start, method.end)
        except OSError:
            source_lines = []
            docstring_lines = set()

        selected_by_line: dict[int, list[StatementCandidate]] = defaultdict(list)
        for item in group:
            for line_number in range(max(method.start, item.start), min(method.end, item.end) + 1):
                selected_by_line[line_number].append(item)

        code_rows: list[tuple[str, str]] = []
        if source_lines:
            start = max(1, method.start)
            end = min(len(source_lines), method.end)
            for line_number in range(start, end + 1):
                source_line = source_lines[line_number - 1].rstrip()
                # Blank-Free Rendering: omit whitespace-only rows and encode
                # indentation explicitly with ASCII structural markers.
                if (
                    not source_line.strip()
                    or line_number in docstring_lines
                    or source_line.lstrip().startswith("#")
                ):
                    continue
                leading = source_line[:len(source_line) - len(source_line.lstrip(" \t"))]
                indent_width = len(leading.expandtabs(4))
                depth = min(12, indent_width // 4)
                markers = ">" * depth
                highlighted = sorted(
                    selected_by_line.get(line_number, []),
                    key=lambda item: (item.coarse_rank, item.id),
                )
                labels = ",".join(item.id for item in highlighted)
                label_text = f"[{labels}] " if labels else "      "
                prefix = f"{line_number:>4} {label_text}{markers} "
                body = source_line.lstrip()
                body_width = max(20, 105 - len(prefix))
                chunks = wrap_code_for_image(body, body_width)
                for chunk_index, chunk in enumerate(chunks):
                    row_prefix = prefix if chunk_index == 0 else " " * len(prefix)
                    code_rows.append((row_prefix + chunk, "candidate" if highlighted else "code"))
        else:
            for item in group:
                code_rows.append((f"[{item.id}] {compact_text(item.text, 1000)}", "candidate"))

        legend_rows: list[tuple[str, str]] = [(
            "HIGHLIGHTED CANDIDATES (> = indentation depth; blanks/docstrings/comments omitted)",
            "legend_title",
        )]
        index_text = "INDEX " + " ".join(
            f"{item.id}@{item.start}-{item.end}(r{item.coarse_rank},{item.kind})"
            for item in sorted(group, key=lambda value: (value.coarse_rank, value.id))
        )
        legend_rows.extend((line, "legend") for line in wrap_for_image(index_text, 105))

        body_rows = code_rows + legend_rows
        for chunk_start in range(0, len(body_rows), body_rows_per_panel):
            chunk = body_rows[chunk_start:chunk_start + body_rows_per_panel]
            panel_index += 1
            part = chunk_start // body_rows_per_panel + 1
            title = (
                f"FUNCTION CONTEXT {group[0].function_id} | {method.file}::{method.qualname} "
                f"candidates={len(group)} part={part}"
            )
            rows: list[tuple[str, object, str]] = [(title, title_font, "title")]
            rows.extend((text_value, font if kind in {"code", "candidate"} else small_font, kind) for text_value, kind in chunk)
            height = 70 + len(rows) * 34
            image = Image.new("RGB", (width, height), "white")
            draw = ImageDraw.Draw(image)
            y = 18
            for text_value, row_font, kind in rows:
                if kind == "candidate":
                    draw.rectangle((0, y - 1, width, y + 29), fill="#fff0b3")
                elif kind == "code":
                    draw.rectangle((0, y - 1, width, y + 29), fill="#f7f7f7")
                elif kind in {"legend", "legend_title"}:
                    draw.rectangle((0, y - 1, width, y + 29), fill="#fff8e6")
                draw.text((18, y), text_value, fill="#101010", font=row_font)
                y += 34
            path = output / f"statement_panel_{panel_index:02d}.png"
            image.save(path, format="PNG", optimize=True)
            panels.append(path)
    return panels


def _control_header_lines(tree: ast.AST | None, start: int, end: int) -> list[int]:
    """Return the closest enclosing control headers for a statement span."""
    if tree is None:
        return []
    controls = (
        ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.With,
        ast.AsyncWith, ast.ExceptHandler,
    )
    matches: list[tuple[int, int]] = []
    for node in ast.walk(tree):
        if not isinstance(node, controls):
            continue
        node_start = int(getattr(node, "lineno", -1))
        node_end = int(getattr(node, "end_lineno", node_start))
        if node_start <= start and end <= node_end and node_start != start:
            matches.append((node_end - node_start, node_start))
    matches.sort()
    return [line for _span, line in matches[:2]]


def render_compact_function_panels(
    candidates: list[StatementCandidate],
    bundle: GraphBundle,
    repository: Path,
    output: Path,
    functions_per_image: int = 3,
    anchors_per_function: int = 3,
    patch_size: int = 28,
    relation_aware: bool = False,
    issue: str = "",
) -> list[Path]:
    """Render task-conditioned function slices in a dense, patch-aligned layout.

    This is a black-box-API approximation of CodeShrink's blank-free idea.  It
    keeps source text needed to audit a function-level decision but does not
    pretend to implement attention-based visual-token pruning or an adaptive
    configuration agent.
    """
    output.mkdir(parents=True, exist_ok=True)
    font = load_font(20)
    title_font = load_font(22, bold=True)
    small_font = load_font(17)
    by_function: dict[tuple[int, str], list[StatementCandidate]] = defaultdict(list)
    function_order: list[tuple[int, str]] = []
    for item in sorted(candidates, key=lambda value: (value.function_rank, -value.static_score, value.start)):
        key = (item.method_index, item.function_label)
        if key not in by_function:
            function_order.append(key)
        by_function[key].append(item)

    # Build typed candidate-to-candidate relations before laying out pages.
    relation_rows: list[tuple[tuple[int, str], tuple[int, str], str, float]] = []
    key_by_method = {key[0]: key for key in function_order}
    seen_relations: set[tuple[tuple[int, str], tuple[int, str], str]] = set()
    if relation_aware:
        target_keys_by_name: dict[str, list[tuple[int, str]]] = defaultdict(list)
        for key in function_order:
            method = bundle.methods[key[0]]
            target_keys_by_name[method.qualname.rsplit(".", 1)[-1]].append(key)

        tree_cache: dict[str, ast.AST | None] = {}
        dispatch_cache: dict[str, dict[str, dict[str, str]]] = {}
        for source_key in function_order:
            source_method = bundle.methods[source_key[0]]
            if source_method.file not in tree_cache:
                tree, _source, _lines = parse_source_tree(repository, source_method.file)
                tree_cache[source_method.file] = tree
                mappings: dict[str, dict[str, str]] = defaultdict(dict)
                if tree is not None:
                    for node in getattr(tree, "body", []):
                        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
                            continue
                        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                        value = node.value
                        if not isinstance(value, ast.Dict):
                            continue
                        mapping_names = [target.id for target in targets if isinstance(target, ast.Name)]
                        for mapping_name in mapping_names:
                            for key_node, value_node in zip(value.keys, value.values):
                                if (
                                    isinstance(key_node, ast.Constant)
                                    and isinstance(key_node.value, str)
                                    and isinstance(value_node, ast.Name)
                                ):
                                    mappings[mapping_name][key_node.value] = value_node.id
                dispatch_cache[source_method.file] = dict(mappings)
            tree = tree_cache[source_method.file]
            if tree is None:
                continue
            source_nodes = [
                node for node in ast.walk(tree)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and int(getattr(node, "lineno", -1)) == source_method.start
            ]
            if not source_nodes:
                continue
            source_node = source_nodes[0]
            for call in (node for node in ast.walk(source_node) if isinstance(node, ast.Call)):
                direct_name = None
                if isinstance(call.func, ast.Name):
                    direct_name = call.func.id
                elif isinstance(call.func, ast.Attribute):
                    direct_name = call.func.attr
                if direct_name:
                    for target_key in target_keys_by_name.get(direct_name, []):
                        if target_key == source_key:
                            continue
                        marker = (source_key, target_key, "calls")
                        if marker not in seen_relations:
                            seen_relations.add(marker)
                            relation_rows.append((source_key, target_key, "calls", 4.0))
                    continue

                if not isinstance(call.func, ast.Subscript) or not isinstance(call.func.value, ast.Name):
                    continue
                mapping_name = call.func.value.id
                mapping = dispatch_cache.get(source_method.file, {}).get(mapping_name, {})
                if not mapping:
                    continue
                slice_node = call.func.slice
                literal_key = slice_node.value if isinstance(slice_node, ast.Constant) else None
                entries = (
                    [(literal_key, mapping[literal_key])]
                    if isinstance(literal_key, str) and literal_key in mapping
                    else list(mapping.items())
                )
                for dispatch_key, target_name in entries:
                    for target_key in target_keys_by_name.get(target_name, []):
                        if target_key == source_key:
                            continue
                        label = f"dispatch[{dispatch_key}]"
                        marker = (source_key, target_key, label)
                        if marker in seen_relations:
                            continue
                        seen_relations.add(marker)
                        issue_match = bool(dispatch_key and dispatch_key in issue)
                        relation_rows.append((source_key, target_key, label, 6.0 if issue_match else 3.5))

        writers: dict[str, set[tuple[int, str]]] = defaultdict(set)
        readers: dict[str, set[tuple[int, str]]] = defaultdict(set)
        for key in function_order:
            for item in by_function[key]:
                for symbol in item.definitions:
                    if "." in symbol:
                        writers[str(symbol)].add(key)
                for symbol in item.uses:
                    if "." in symbol:
                        readers[str(symbol)].add(key)
        for symbol in sorted(set(writers) & set(readers)):
            for source_key in writers[symbol]:
                for target_key in readers[symbol]:
                    if source_key == target_key:
                        continue
                    label = f"writes {symbol} -> reads"
                    marker = (source_key, target_key, label)
                    if marker not in seen_relations:
                        seen_relations.add(marker)
                        relation_rows.append((source_key, target_key, label, 3.0))

        for left_pos, left_key in enumerate(function_order):
            left_method = bundle.methods[left_key[0]]
            left_owner = left_method.qualname.rsplit(".", 1)[0] if "." in left_method.qualname else ""
            for right_key in function_order[left_pos + 1:]:
                right_method = bundle.methods[right_key[0]]
                right_owner = right_method.qualname.rsplit(".", 1)[0] if "." in right_method.qualname else ""
                label = None
                weight = 0.0
                if left_method.file == right_method.file and left_owner and left_owner == right_owner:
                    label, weight = "same class", 1.5
                elif left_method.file == right_method.file:
                    label, weight = "same file", 1.0
                if label:
                    relation_rows.append((left_key, right_key, label, weight))

    rank_by_key = {
        key: min(item.function_rank for item in by_function[key])
        for key in function_order
    }
    pair_weight: dict[frozenset[tuple[int, str]], float] = defaultdict(float)
    for source_key, target_key, _label, weight in relation_rows:
        pair = frozenset((source_key, target_key))
        pair_weight[pair] = max(pair_weight[pair], weight)

    page_groups: list[list[tuple[int, str]]] = []
    unassigned = set(function_order)
    while unassigned:
        seed = min(unassigned, key=lambda key: (rank_by_key[key], key[0]))
        group_keys = [seed]
        unassigned.remove(seed)
        while unassigned and len(group_keys) < max(1, functions_per_image):
            candidate = min(
                unassigned,
                key=lambda key: (
                    -sum(pair_weight.get(frozenset((key, member)), 0.0) for member in group_keys),
                    rank_by_key[key],
                    key[0],
                ),
            )
            group_keys.append(candidate)
            unassigned.remove(candidate)
        page_groups.append(group_keys)

    block_by_key: dict[tuple[int, str], list[tuple[str, str, object]]] = {}
    for key in function_order:
        group = sorted(
            by_function[key],
            key=lambda value: (-value.static_score, value.start, value.node_id),
        )
        anchors = group[:max(1, anchors_per_function)]
        method = bundle.methods[key[0]]
        source_path = repository / method.file
        try:
            source = source_path.read_text(encoding="utf-8", errors="replace")
            source_lines = source.splitlines()
            tree, _source, _lines = parse_source_tree(repository, method.file)
        except OSError:
            source_lines = []
            tree = None
        graph = next((item for item in bundle.local_graphs if item.method_index == key[0]), None)

        line_tags: dict[int, set[str]] = defaultdict(set)
        if source_lines:
            line_tags[method.start].add("signature")
        for anchor in anchors:
            # Compound AST nodes span their whole body; only their header is an
            # anchor, but retain the next three source rows so the first body
            # statement and a nearby else/elif branch are not hidden.
            anchor_end = (
                min(method.end, anchor.start + 3)
                if anchor.kind in COMPOUND_KINDS
                else min(anchor.end, anchor.start + 2)
            )
            for line_number in range(anchor.start, anchor_end + 1):
                line_tags[line_number].add(anchor.id)
            for line_number in _control_header_lines(tree, anchor.start, anchor.end):
                line_tags[line_number].add(f"ctrl:{anchor.id}")
            if graph is not None:
                for direction, node_ids in (("in", anchor.backward_ids[:1]), ("out", anchor.forward_ids[:1])):
                    for node_id in node_ids:
                        if not (0 <= node_id < len(graph.nodes)):
                            continue
                        node = graph.nodes[node_id]
                        dep_start = int(node[1])
                        if method.start <= dep_start <= method.end:
                            line_tags[dep_start].add(f"{direction}:{anchor.id}")

        # Function exits remain visible even when lexical ranking favors a
        # nearby guard or assignment.  They are essential for deciding whether
        # the function produces the faulty value or only consumes it.
        exits = [
            item for item in group
            if item.kind in {"Return", "Raise", "Yield", "YieldFrom"}
        ]
        for exit_item in exits[:2]:
            for line_number in range(exit_item.start, min(exit_item.end, exit_item.start + 2) + 1):
                line_tags[line_number].add(f"exit:{exit_item.id}")

        block: list[tuple[str, str, object]] = []
        header = (
            f"{anchors[0].function_id}  rank={anchors[0].function_rank}  "
            f"{method.file}::{method.qualname}"
        )
        block.append((header, "title", title_font))
        anchor_summary = "anchors " + "  ".join(
            f"{item.id}@L{item.start}:{item.kind}" for item in anchors
        )
        block.append((anchor_summary, "meta", small_font))
        previous = None
        for line_number in sorted(line_tags):
            if not (1 <= line_number <= len(source_lines)):
                continue
            source_line = source_lines[line_number - 1].rstrip()
            if not source_line.strip() or source_line.lstrip().startswith("#"):
                continue
            if previous is not None and line_number > previous + 1:
                block.append(("      ...", "gap", small_font))
            leading = source_line[:len(source_line) - len(source_line.lstrip(" \t"))]
            depth = min(12, len(leading.expandtabs(4)) // 4)
            tags = sorted(line_tags[line_number])
            anchor_tags = [
                tag for tag in tags
                if not tag.startswith(("ctrl:", "in:", "out:", "exit:"))
                and tag != "signature"
            ]
            relation_tags = [
                tag for tag in tags
                if tag.startswith(("ctrl:", "in:", "out:", "exit:"))
            ]
            label = ",".join(anchor_tags or relation_tags)[:24]
            prefix = f"{line_number:>4} [{label:<24}] {'>' * depth} "
            body_width = max(28, 92 - len(prefix))
            chunks = wrap_code_for_image(source_line.lstrip(), body_width)
            kind = "anchor" if anchor_tags else ("relation" if relation_tags else "code")
            for chunk_index, chunk in enumerate(chunks):
                row_prefix = prefix if chunk_index == 0 else " " * len(prefix)
                block.append((row_prefix + chunk, kind, font))
            previous = line_number
        block.append(("", "spacer", small_font))
        block_by_key[key] = block

    panels: list[Path] = []
    for page_index, group_keys in enumerate(page_groups, 1):
        rows: list[tuple[str, str, object]] = []
        if relation_aware:
            ids = {key: by_function[key][0].function_id for key in group_keys}
            visible_relations = []
            ordered_relations = sorted(relation_rows, key=lambda item: (-item[3], item[2]))
            for source_key, target_key, label, _weight in ordered_relations:
                if source_key in ids and target_key in ids:
                    visible_relations.append(f"{ids[source_key]} --{label}--> {ids[target_key]}")
            relation_text = "RELATIONS: " + (" | ".join(visible_relations[:6]) or "no typed edge; grouped by retrieval rank")
            rows.extend((line, "relations", small_font) for line in wrap_for_image(relation_text, 105))
            rows.append(("", "spacer", small_font))
        rows.extend(row for key in group_keys for row in block_by_key[key])
        probe = Image.new("RGB", (16, 16), "white")
        probe_draw = ImageDraw.Draw(probe)
        max_text_width = max(
            (probe_draw.textbbox((0, 0), value or " ", font=row_font)[2] for value, _kind, row_font in rows),
            default=760,
        )
        width = max(784, min(1400, max_text_width + 48))
        width = patch_size * ((width + patch_size - 1) // patch_size)
        row_height = 29
        height = 28 + len(rows) * row_height
        height = patch_size * ((height + patch_size - 1) // patch_size)
        image = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(image)
        y = 14
        for value, kind, row_font in rows:
            if kind == "anchor":
                text_width = draw.textbbox((0, 0), value or " ", font=row_font)[2]
                draw.rectangle((8, y - 1, min(width - 8, text_width + 28), y + 24), fill="#fff0b3")
            elif kind == "relation":
                text_width = draw.textbbox((0, 0), value or " ", font=row_font)[2]
                draw.rectangle((8, y - 1, min(width - 8, text_width + 28), y + 24), fill="#e7f2ff")
            elif kind == "title":
                draw.line((8, y + 25, width - 8, y + 25), fill="#486581", width=2)
            elif kind == "relations":
                text_width = draw.textbbox((0, 0), value or " ", font=row_font)[2]
                draw.rectangle((8, y - 1, min(width - 8, text_width + 28), y + 23), fill="#f0e9ff")
            draw.text((14, y), value, fill="#101010", font=row_font)
            y += row_height
        path = output / f"compact_function_panel_{page_index:02d}.png"
        image.save(path, format="PNG", optimize=True)
        panels.append(path)
    return panels


def _python_visual_tokens(source: str) -> list[tuple[str, str]]:
    """Tokenize one compact source row for CodeOCR-style syntax coloring."""
    colors = {
        "keyword": "#0000cc",
        "string": "#a31515",
        "number": "#098658",
        "comment": "#008000",
        "decorator": "#795e26",
        "plain": "#202020",
    }
    spans: list[tuple[str, str]] = []
    cursor = 0
    try:
        stream = tokenize.generate_tokens(io.StringIO(source).readline)
        for item in stream:
            if item.type in {tokenize.ENCODING, tokenize.ENDMARKER, tokenize.NEWLINE, tokenize.NL}:
                continue
            start = max(0, int(item.start[1]))
            end = max(start, int(item.end[1]))
            if start > cursor:
                spans.append((source[cursor:start], colors["plain"]))
            value = source[start:end]
            if item.type == tokenize.NAME and keyword.iskeyword(value):
                color = colors["keyword"]
            elif item.type == tokenize.STRING:
                color = colors["string"]
            elif item.type == tokenize.NUMBER:
                color = colors["number"]
            elif item.type == tokenize.COMMENT:
                color = colors["comment"]
            elif item.type == tokenize.OP and value == "@":
                color = colors["decorator"]
            else:
                color = colors["plain"]
            spans.append((value, color))
            cursor = end
        if cursor < len(source):
            spans.append((source[cursor:], colors["plain"]))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        spans = [(source, colors["plain"])]
    return [(value, color) for value, color in spans if value]


def _paper_visual_tokens(source: str) -> list[tuple[str, str]]:
    """Return VS-like Pygments spans, with a tokenizer-only fallback."""
    try:
        from pygments import lex
        from pygments.lexers import PythonLexer
        from pygments.styles import get_style_by_name

        style = get_style_by_name("vs")
        spans: list[tuple[str, str]] = []
        for token_type, value in lex(source, PythonLexer(stripnl=False)):
            value = value.replace("\r", "").replace("\n", "")
            if not value:
                continue
            token_style = style.style_for_token(token_type)
            color = token_style.get("color")
            spans.append((value, f"#{color}" if color else "#202020"))
        return spans or [(source, "#202020")]
    except (ImportError, TypeError, ValueError):
        return _python_visual_tokens(source)


def _wrap_paper_spans(
    spans: list[tuple[str, str, str]],
    draw: ImageDraw.ImageDraw,
    font: ImageFont.FreeTypeFont,
    max_width: int,
) -> list[list[tuple[str, str, str]]]:
    """Wrap colored spans without discarding source characters."""
    rows: list[list[tuple[str, str, str]]] = [[]]
    width = 0.0
    for value, color, kind in spans:
        pieces = re.findall(r"\s+|[^\s]+", value) or [value]
        for piece in pieces:
            pending = piece
            while pending:
                piece_width = draw.textlength(pending, font=font)
                if width + piece_width <= max_width or not rows[-1]:
                    rows[-1].append((pending, color, kind))
                    width += piece_width
                    pending = ""
                    continue
                if pending.isspace():
                    rows.append([])
                    width = 0.0
                    pending = ""
                    continue
                available = max(1.0, max_width - width)
                lo, hi = 1, len(pending)
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    if draw.textlength(pending[:mid], font=font) <= available:
                        lo = mid
                    else:
                        hi = mid - 1
                if lo <= 0 or (lo == 1 and width > 0 and draw.textlength(pending[:1], font=font) > available):
                    rows.append([])
                    width = 0.0
                    continue
                rows[-1].append((pending[:lo], color, kind))
                pending = pending[lo:]
                width += draw.textlength(rows[-1][-1][0], font=font)
                if pending:
                    rows.append([])
                    width = 0.0
    return [row for row in rows if row]


def render_paper_bfr_function_panels(
    candidates: list[StatementCandidate],
    bundle: GraphBundle,
    repository: Path,
    output: Path,
    functions_per_image: int = 5,
    anchors_per_function: int = 2,
    patch_size: int = 28,
    visual_token_budget: int = 3600,
    complete_signatures: bool = False,
) -> list[Path]:
    """Render the same static source selection with a paper-faithful BFR layout.

    This ablation isolates presentation: it keeps the candidate functions and
    static source-row selection unchanged, but linearizes indentation, removes
    blank lines, fills horizontal space, aligns to the visual patch grid, and
    selects the largest readable font under a fixed patch budget. It does not
    claim CodeShrink's attention-based DTS or learned ACC.
    """
    output.mkdir(parents=True, exist_ok=True)
    by_function: dict[tuple[int, str], list[StatementCandidate]] = defaultdict(list)
    order: list[tuple[int, str]] = []
    for item in sorted(candidates, key=lambda value: (value.function_rank, -value.static_score, value.start)):
        key = (item.method_index, item.function_label)
        if key not in by_function:
            order.append(key)
        by_function[key].append(item)

    block_data: dict[tuple[int, str], dict] = {}
    for key in order:
        group = sorted(
            by_function[key],
            key=lambda value: (-value.static_score, value.coarse_rank, value.start),
        )
        anchors = group[:max(1, anchors_per_function)]
        method = bundle.methods[key[0]]
        try:
            source = (repository / method.file).read_text(encoding="utf-8", errors="replace")
            source_lines = source.splitlines()
            tree, _source, _lines = parse_source_tree(repository, method.file)
        except OSError:
            source_lines = []
            tree = None
        graph = next((item for item in bundle.local_graphs if item.method_index == key[0]), None)
        line_kinds: dict[int, set[str]] = defaultdict(set)
        signature_end = method.start
        if complete_signatures and tree is not None:
            matching_nodes = [
                node for node in ast.walk(tree)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and getattr(node, "lineno", None) == method.start
            ]
            if matching_nodes and matching_nodes[0].body:
                # The first body statement starts after the full (possibly
                # multiline) declaration.  Showing every declaration row is
                # necessary when the fault is a missing/exposed parameter;
                # a cropped signature cannot provide valid absence evidence.
                signature_end = max(
                    method.start,
                    min(getattr(item, "lineno", method.start + 1) for item in matching_nodes[0].body) - 1,
                )
        for line_number in range(method.start, min(method.end, signature_end) + 1):
            line_kinds[line_number].add("signature")
        for anchor in anchors:
            anchor_end = min(method.end, anchor.start + (5 if anchor.kind in COMPOUND_KINDS else 1))
            line_kinds[anchor.start].add("anchor")
            for line_number in range(anchor.start + 1, anchor_end + 1):
                line_kinds[line_number].add("dependency")
            for line_number in _control_header_lines(tree, anchor.start, anchor.end):
                line_kinds[line_number].add("dependency")
            if graph is not None:
                for node_id in list(anchor.backward_ids[:1]) + list(anchor.forward_ids[:1]):
                    if 0 <= node_id < len(graph.nodes):
                        line_number = int(graph.nodes[node_id][1])
                        if method.start <= line_number <= method.end:
                            line_kinds[line_number].add("dependency")
        exits = [item for item in group if item.kind in {"Return", "Raise", "Yield", "YieldFrom"}]
        if exits:
            line_kinds[exits[0].start].add("dependency")

        spans: list[tuple[str, str, str]] = []
        previous_line = None
        previous_depth = 0
        for line_number in sorted(line_kinds):
            if not 1 <= line_number <= len(source_lines):
                continue
            raw = source_lines[line_number - 1].rstrip()
            if not raw.strip() or raw.lstrip().startswith("#"):
                continue
            if previous_line is not None and line_number > previous_line + 1:
                spans.append((" <GAP> ", "#7a7a7a", "marker"))
            depth = min(12, len(raw) - len(raw.lstrip(" \t")))
            depth = len(raw[:depth].expandtabs(4)) // 4
            if depth > previous_depth:
                spans.append((("<INDENT> " * (depth - previous_depth)), "#6a5acd", "marker"))
            elif depth < previous_depth:
                spans.append((("<DEDENT> " * (previous_depth - depth)), "#6a5acd", "marker"))
            kind = "anchor" if "anchor" in line_kinds[line_number] else "dependency"
            spans.append((f"L{line_number} ", "#5b6573", kind))
            spans.extend((value, color, kind) for value, color in _paper_visual_tokens(raw.lstrip()))
            spans.append((" <NL> ", "#795e26", "marker"))
            previous_line = line_number
            previous_depth = depth
        if previous_depth:
            spans.append((("<DEDENT> " * previous_depth), "#6a5acd", "marker"))
        block_data[key] = {
            "title": f"{anchors[0].function_id}  {method.file}::{method.qualname}",
            "spans": spans,
        }

    budget = max(1024, int(visual_token_budget))
    aspect = 1.35
    height_patches = max(24, int(math.sqrt(budget / aspect)))
    width_patches = max(36, budget // height_patches)
    while width_patches * height_patches > budget:
        width_patches -= 1
    canvas_width = width_patches * patch_size
    canvas_height = height_patches * patch_size
    panels: list[Path] = []
    for page_index, start in enumerate(range(0, len(order), max(1, functions_per_image)), 1):
        page_keys = order[start:start + max(1, functions_per_image)]
        probe = Image.new("RGB", (16, 16), "white")
        probe_draw = ImageDraw.Draw(probe)
        chosen_font = 10
        chosen_rows: dict[tuple[int, str], list[list[tuple[str, str, str]]]] = {}
        for font_size in range(40, 9, -1):
            font = load_font(font_size)
            title_font = load_font(max(12, font_size), bold=True)
            row_height = max(font_size + 7, 18)
            header_height = max(font_size + 10, 22)
            rows_by_key = {
                key: _wrap_paper_spans(
                    block_data[key]["spans"], probe_draw, font, canvas_width - 28,
                )
                for key in page_keys
            }
            needed = 16 + sum(
                header_height + row_height * len(rows_by_key[key]) + 6
                for key in page_keys
            )
            if needed <= canvas_height:
                chosen_font = font_size
                chosen_rows = rows_by_key
                break
        font = load_font(chosen_font)
        title_font = load_font(max(12, chosen_font), bold=True)
        row_height = max(chosen_font + 7, 18)
        header_height = max(chosen_font + 10, 22)
        if not chosen_rows:
            chosen_rows = {
                key: _wrap_paper_spans(
                    block_data[key]["spans"], probe_draw, font, canvas_width - 28,
                )
                for key in page_keys
            }
        image = Image.new("RGB", (canvas_width, canvas_height), "white")
        draw = ImageDraw.Draw(image)
        y = 8
        for key in page_keys:
            draw.rectangle((6, y, canvas_width - 6, y + header_height - 2), fill="#eef1f5")
            draw.text((12, y + 2), block_data[key]["title"], fill="#202020", font=title_font)
            y += header_height
            for row in chosen_rows[key]:
                x = 12.0
                for value, color, kind in row:
                    token_width = draw.textlength(value, font=font)
                    if kind == "anchor":
                        draw.rectangle((x, y, x + token_width, y + row_height - 2), fill="#fff2b2")
                    elif kind == "dependency":
                        draw.rectangle((x, y, x + token_width, y + row_height - 2), fill="#eaf3ff")
                    draw.text((x, y), value, fill=color, font=font)
                    x += token_width
                y += row_height
            y += 6
        # CodeShrink's BFR removes the trailing partial/blank patch rows. Keep
        # the result patch-aligned while avoiding a fixed empty canvas tail.
        used_height = min(canvas_height, patch_size * max(1, (y + 8 + patch_size - 1) // patch_size))
        if used_height < canvas_height:
            image = image.crop((0, 0, canvas_width, used_height))
        path = output / f"paper_bfr_panel_{page_index:02d}.png"
        image.save(path, format="PNG", optimize=True)
        panels.append(path)
    return panels


def render_source_context_function_panels(
    candidates: list[StatementCandidate],
    bundle: GraphBundle,
    repository: Path,
    output: Path,
    functions_per_image: int = 5,
    anchors_per_function: int = 2,
    patch_size: int = 28,
    visual_token_budget: int = 3600,
    max_source_rows_per_function: int = 14,
) -> list[Path]:
    """Render readable source windows without flattening Python structure.

    Small functions are shown in full.  For larger functions, the image keeps
    the complete signature plus contiguous windows around task-conditioned
    statement anchors, enclosing control headers, and nearby dependence nodes.
    Normal newlines and indentation are preserved; omitted regions occupy their
    own rows instead of being encoded as inline marker tokens.
    """
    output.mkdir(parents=True, exist_ok=True)
    by_function: dict[tuple[int, str], list[StatementCandidate]] = defaultdict(list)
    order: list[tuple[int, str]] = []
    for item in sorted(candidates, key=lambda value: (value.function_rank, -value.static_score, value.start)):
        key = (item.method_index, item.function_label)
        if key not in by_function:
            order.append(key)
        by_function[key].append(item)

    blocks: dict[tuple[int, str], dict] = {}
    for key in order:
        group = sorted(
            by_function[key],
            key=lambda value: (-value.static_score, value.coarse_rank, value.start),
        )
        anchors = group[:max(1, anchors_per_function)]
        method = bundle.methods[key[0]]
        try:
            source = (repository / method.file).read_text(encoding="utf-8", errors="replace")
            source_lines = source.splitlines()
            tree, _source, _lines = parse_source_tree(repository, method.file)
        except OSError:
            source_lines = []
            tree = None

        signature_end = method.start
        if tree is not None:
            matching_nodes = [
                node for node in ast.walk(tree)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and getattr(node, "lineno", None) == method.start
            ]
            if matching_nodes and matching_nodes[0].body:
                signature_end = max(
                    method.start,
                    min(getattr(item, "lineno", method.start + 1) for item in matching_nodes[0].body) - 1,
                )

        substantive = [
            line_number for line_number in range(method.start, method.end + 1)
            if 1 <= line_number <= len(source_lines)
            and source_lines[line_number - 1].strip()
            and not source_lines[line_number - 1].lstrip().startswith("#")
        ]
        line_kind: dict[int, str] = {}
        if len(substantive) <= max_source_rows_per_function:
            selected = set(substantive)
            for line_number in selected:
                line_kind[line_number] = "context"
        else:
            priority: dict[int, int] = {}

            def retain(line_number: int, value: int, kind: str = "context") -> None:
                if not method.start <= line_number <= method.end:
                    return
                if not 1 <= line_number <= len(source_lines):
                    return
                if not source_lines[line_number - 1].strip():
                    return
                priority[line_number] = min(priority.get(line_number, 99), value)
                if kind == "anchor" or line_number not in line_kind:
                    line_kind[line_number] = kind

            for line_number in range(method.start, signature_end + 1):
                retain(line_number, 0, "signature")
            graph = next(
                (item for item in bundle.local_graphs if item.method_index == key[0]),
                None,
            )
            for anchor in anchors:
                anchor_end = min(method.end, anchor.start + (4 if anchor.kind in COMPOUND_KINDS else 0))
                for line_number in range(anchor.start, anchor_end + 1):
                    retain(line_number, 0, "anchor")
                for distance in (1, 2, 3):
                    retain(anchor.start - distance, distance + 1)
                    retain(anchor_end + distance, distance + 1)
                for line_number in _control_header_lines(tree, anchor.start, anchor.end):
                    retain(line_number, 1)
                if graph is not None:
                    for node_id in list(anchor.backward_ids[:1]) + list(anchor.forward_ids[:1]):
                        if 0 <= node_id < len(graph.nodes):
                            line_number = int(graph.nodes[node_id][1])
                            retain(line_number, 1, "dependency")
                            retain(line_number - 1, 3)
                            retain(line_number + 1, 3)
            exits = [item for item in group if item.kind in {"Return", "Raise", "Yield", "YieldFrom"}]
            if exits:
                retain(exits[0].start, 2, "dependency")
            selected = {
                line_number for line_number, _value in sorted(
                    priority.items(), key=lambda item: (item[1], item[0])
                )[:max_source_rows_per_function]
            }

        rows: list[dict] = []
        previous = None
        for line_number in sorted(selected):
            if previous is not None and line_number > previous + 1:
                rows.append({"gap": True, "text": "... omitted source lines ..."})
            raw = source_lines[line_number - 1].expandtabs(4).rstrip()
            rows.append({
                "gap": False,
                "line": line_number,
                "text": raw,
                "kind": line_kind.get(line_number, "context"),
            })
            previous = line_number
        blocks[key] = {
            "title": f"{anchors[0].function_id}  {method.file}::{method.qualname}",
            "rows": rows,
        }

    budget = max(1024, int(visual_token_budget))
    aspect = 1.35
    height_patches = max(24, int(math.sqrt(budget / aspect)))
    width_patches = max(36, budget // height_patches)
    while width_patches * height_patches > budget:
        width_patches -= 1
    canvas_width = width_patches * patch_size
    canvas_height = height_patches * patch_size
    panels: list[Path] = []
    for page_index, start in enumerate(range(0, len(order), max(1, functions_per_image)), 1):
        page_keys = order[start:start + max(1, functions_per_image)]
        probe = Image.new("RGB", (16, 16), "white")
        probe_draw = ImageDraw.Draw(probe)
        chosen_font_size = 12
        chosen_rows: dict[tuple[int, str], list[dict]] = {}
        for font_size in range(25, 11, -1):
            font = load_font(font_size)
            row_height = max(font_size + 7, 19)
            header_height = max(font_size + 11, 25)
            page_rows: dict[tuple[int, str], list[dict]] = {}
            for key in page_keys:
                rendered: list[dict] = []
                for row in blocks[key]["rows"]:
                    if row.get("gap"):
                        rendered.append(row)
                        continue
                    prefix = f"{int(row['line']):>5}  "
                    spans = [(prefix, "#687386", "line")]
                    spans.extend(
                        (value, color, str(row.get("kind", "context")))
                        for value, color in _paper_visual_tokens(str(row["text"]))
                    )
                    wrapped = _wrap_paper_spans(
                        spans, probe_draw, font, canvas_width - 32,
                    )
                    for wrap_index, values in enumerate(wrapped):
                        rendered.append({
                            "gap": False,
                            "spans": values,
                            "kind": row.get("kind", "context"),
                            "continuation": wrap_index > 0,
                        })
                page_rows[key] = rendered
            needed = 12 + sum(
                header_height + row_height * len(page_rows[key]) + 5
                for key in page_keys
            )
            if needed <= canvas_height:
                chosen_font_size = font_size
                chosen_rows = page_rows
                break
        if not chosen_rows:
            # The row cap normally keeps a page within budget.  Retain the
            # smallest-font rendering instead of producing an empty image if
            # unusually long wrapped lines still exceed the nominal height.
            chosen_rows = page_rows
        font = load_font(chosen_font_size)
        title_font = load_font(max(13, chosen_font_size), bold=True)
        row_height = max(chosen_font_size + 7, 19)
        header_height = max(chosen_font_size + 11, 25)
        image = Image.new("RGB", (canvas_width, canvas_height), "white")
        draw = ImageDraw.Draw(image)
        y = 6
        for key in page_keys:
            draw.rectangle((5, y, canvas_width - 5, y + header_height - 2), fill="#eef1f5")
            draw.text((12, y + 2), blocks[key]["title"], fill="#202020", font=title_font)
            y += header_height
            for row in chosen_rows.get(key, []):
                if row.get("gap"):
                    draw.text((66, y), str(row["text"]), fill="#80868f", font=font)
                    y += row_height
                    continue
                background = None
                if row.get("kind") == "anchor":
                    background = "#fff2b2"
                elif row.get("kind") in {"dependency", "signature"}:
                    background = "#eaf3ff"
                if background:
                    draw.rectangle((8, y, canvas_width - 8, y + row_height - 2), fill=background)
                x = 12.0
                if row.get("continuation"):
                    x = 78.0
                for value, color, _kind in row.get("spans", []):
                    draw.text((x, y), value, fill=color, font=font)
                    x += draw.textlength(value, font=font)
                y += row_height
            y += 5
        used_height = min(canvas_height, patch_size * max(1, (y + 8 + patch_size - 1) // patch_size))
        if used_height < canvas_height:
            image = image.crop((0, 0, canvas_width, used_height))
        path = output / f"source_context_panel_{page_index:02d}.png"
        image.save(path, format="PNG", optimize=True)
        panels.append(path)
    return panels


def render_structured_code_graph_panels(
    candidates: list[StatementCandidate],
    bundle: GraphBundle,
    repository: Path,
    output: Path,
    issue: str = "",
    functions_per_image: int = 4,
    anchors_per_function: int = 2,
    patch_size: int = 28,
    visual_token_budget: int = 2200,
    max_nodes_per_function: int = 10,
    defect_owner_anchors: bool = False,
) -> list[Path]:
    """Render issue-guided statement graphs for function-level reranking.

    Unlike the source-context sheets, this view makes the retained program
    structure explicit.  Each executable statement is a node; blue, orange,
    and gray arrows denote data, control, and control-flow relations.  Node
    selection is issue-conditioned but never uses gold patch locations.

    The layout follows the practical lessons of CodeOCR and CodeShrink rather
    than claiming to reimplement their learned modules: syntax-coloured code,
    dense blank-free cards, a patch-aligned canvas, and the largest readable
    font that fits the requested visual-token budget.
    """
    output.mkdir(parents=True, exist_ok=True)
    by_function: dict[tuple[int, str], list[StatementCandidate]] = defaultdict(list)
    order: list[tuple[int, str]] = []
    for item in sorted(candidates, key=lambda value: (value.function_rank, -value.static_score, value.start)):
        key = (item.method_index, item.function_label)
        if key not in by_function:
            order.append(key)
        by_function[key].append(item)

    blocks: dict[tuple[int, str], dict] = {}
    local_by_method = {item.method_index: item for item in bundle.local_graphs}
    issue_lower = issue.lower().replace("\\", "/")
    trace_lines: dict[str, set[int]] = defaultdict(set)
    for match in re.finditer(
        r"(?:file\s+[\"'](?P<quoted>[^\"']+?\.py)[\"']\s*,?\s*line\s*|"
        r"(?P<plain>[A-Za-z0-9_./\\-]+\.py)[:\s]+)(?P<line>\d+)",
        issue,
        re.I,
    ):
        path_value = (match.group("quoted") or match.group("plain") or "").replace("\\", "/").lower()
        if path_value:
            trace_lines[path_value].add(int(match.group("line")))
    for key in order:
        group = sorted(
            by_function[key],
            key=lambda value: (-value.static_score, value.coarse_rank, value.start, value.node_id),
        )
        if not group:
            continue
        graph = local_by_method.get(key[0])
        if graph is None:
            continue
        anchors = group[:max(1, anchors_per_function)]
        if defect_owner_anchors and len(anchors) > 1:
            # Keep the strongest Issue-related statement, but use the second
            # anchor to expose where an Issue-related value/state is produced.
            # This avoids spending both anchors on nearby exception or output
            # statements that merely reveal an upstream invalid state.
            issue_tokens = set(split_identifier(issue))

            def owns_value(item: StatementCandidate) -> tuple[int, int, int, float, int]:
                item_tokens = set(split_identifier(item.text))
                issue_related = int(bool(item_tokens & issue_tokens) or item.slice_score > 0)
                producer_kind = int(item.kind in {
                    "Assign", "AnnAssign", "AugAssign", "NamedExpr", "Return",
                })
                defines_value = int(bool(item.definitions))
                return (
                    issue_related,
                    producer_kind,
                    defines_value,
                    item.lexical_score + item.slice_score,
                    -item.start,
                )

            producer = max(group, key=owns_value)
            chosen = [anchors[0]]
            if producer.node_id != anchors[0].node_id and owns_value(producer)[:3] > (0, 0, 0):
                chosen.append(producer)
            for item in group:
                if len(chosen) >= max(1, anchors_per_function):
                    break
                if all(item.node_id != value.node_id for value in chosen):
                    chosen.append(item)
            anchors = chosen
        candidate_by_node = {item.node_id: item for item in group}
        priorities: dict[int, tuple[int, float, int]] = {}
        roles: dict[int, str] = {}

        def keep(node_id: int, priority: int, role: str) -> None:
            item = candidate_by_node.get(node_id)
            if item is None:
                return
            value = (priority, -item.static_score, item.start)
            if node_id not in priorities or value < priorities[node_id]:
                priorities[node_id] = value
            if role == "anchor" or node_id not in roles:
                roles[node_id] = role

        for anchor in anchors:
            keep(anchor.node_id, 0, "anchor")
            for source, target in graph.cdg_edges:
                if target == anchor.node_id:
                    keep(source, 1, "control")
                elif source == anchor.node_id:
                    keep(target, 1, "control")
            for source, target in graph.ddg_edges:
                if target == anchor.node_id:
                    keep(source, 1, "data")
                elif source == anchor.node_id:
                    keep(target, 2, "data")
            for source, target in graph.cfg_edges:
                if source == anchor.node_id:
                    keep(target, 4, "flow")
                    break

        # A partial try/if without its outcome is actively misleading. Keep
        # representative first/last exits of each kind so exception fallbacks
        # and normal returns remain visible even when they share few Issue words.
        exits = sorted(
            (item for item in group if item.kind in {"Return", "Raise", "Yield", "YieldFrom"}),
            key=lambda item: (item.start, item.node_id),
        )
        for exit_kind in ("Return", "Raise", "Yield", "YieldFrom"):
            typed = [item for item in exits if item.kind == exit_kind]
            for item in ([typed[0], typed[-1]] if len(typed) > 1 else typed):
                keep(item.node_id, 2, "exit")
        for item in group:
            if len(priorities) >= max_nodes_per_function:
                break
            keep(item.node_id, 5, "context")

        retained = set(
            node_id for node_id, _value in sorted(
                priorities.items(), key=lambda pair: pair[1]
            )[:max(3, max_nodes_per_function)]
        )
        selected = sorted(
            (candidate_by_node[node_id] for node_id in retained),
            key=lambda item: (item.start, item.end, item.node_id),
        )
        method = bundle.methods[key[0]]
        method_path = method.file.replace("\\", "/").lower()
        path_mentioned = method_path in issue_lower or Path(method_path).name in issue_lower
        raw_symbol_name = method.qualname.rsplit(".", 1)[-1]
        symbol_name = raw_symbol_name.lower()
        # Do not turn an ordinary prose word (for example ``path`` or
        # ``value``) into a visual repair hint.  A symbol badge is reserved
        # for syntactically explicit mentions: a call, a traceback frame, an
        # explicitly named program entity, or a distinctive underscored /
        # CamelCase identifier.  The broader Issue text still influences the
        # yellow statement anchors; this red badge has a stricter meaning.
        generic_symbol_words = {
            "call", "check", "code", "data", "error", "file", "format",
            "get", "name", "path", "result", "run", "set", "test", "value",
        }
        escaped_symbol = re.escape(symbol_name)
        explicit_symbol_patterns = (
            rf"(?<![A-Za-z0-9_]){escaped_symbol}\s*\(",
            rf"\bin\s+{escaped_symbol}(?![A-Za-z0-9_])",
            rf"\b(?:function|method|class)\s+[`'\"]?{escaped_symbol}(?![A-Za-z0-9_])",
        )
        distinctive_symbol = (
            "_" in raw_symbol_name
            or any(character.isupper() for character in raw_symbol_name[1:])
        )
        symbol_mentioned = bool(
            symbol_name
            and symbol_name not in generic_symbol_words
            and (
                any(re.search(pattern, issue_lower) for pattern in explicit_symbol_patterns)
                or (
                    distinctive_symbol
                    and re.search(
                        rf"(?<![A-Za-z0-9_]){escaped_symbol}(?![A-Za-z0-9_])",
                        issue_lower,
                    )
                )
            )
        )
        method_trace_lines: set[int] = set()
        for trace_path, values in trace_lines.items():
            if (
                method_path.endswith(trace_path)
                or trace_path.endswith(method_path)
                or Path(method_path).name == Path(trace_path).name
            ):
                method_trace_lines.update(values)
        handler_specs: list[dict] = []
        try:
            tree, _source, source_lines = parse_source_tree(repository, method.file)
        except OSError:
            tree, source_lines = None, []
        if tree is not None:
            method_nodes = [
                node for node in ast.walk(tree)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and int(getattr(node, "lineno", -1)) == method.start
            ]
            if method_nodes:
                for try_node in (
                    node for node in ast.walk(method_nodes[0]) if isinstance(node, ast.Try)
                ):
                    for handler in try_node.handlers:
                        line = int(getattr(handler, "lineno", 0))
                        if not (method.start <= line <= method.end):
                            continue
                        text_value = (
                            source_lines[line - 1].strip()
                            if 1 <= line <= len(source_lines) else "except:"
                        )
                        body_lines = [
                            int(getattr(value, "lineno", line)) for value in handler.body
                        ]
                        body_ends = [
                            int(getattr(value, "end_lineno", getattr(value, "lineno", line)))
                            for value in handler.body
                        ]
                        handler_specs.append({
                            "line": line,
                            "text": re.sub(r"\s+", " ", text_value),
                            "try_line": int(getattr(try_node, "lineno", line)),
                            "body_start": min(body_lines, default=line),
                            "body_end": max(body_ends, default=line),
                        })
        # Exception handler headers are structural code, but ast.ExceptHandler
        # is not an ast.stmt and is therefore absent from the cached statement
        # graph. Add at most two explicit nodes so the image does not show a
        # misleading bare try block.
        handler_specs = sorted(handler_specs, key=lambda value: value["line"])[:2]
        entries: list[tuple[str, object, int]] = [
            ("statement", item, item.start) for item in selected
        ] + [
            ("handler", item, int(item["line"])) for item in handler_specs
        ]
        entries.sort(key=lambda value: (value[2], 0 if value[0] == "handler" else 1))
        display_id: dict[int, str] = {}
        handler_id: dict[int, str] = {}
        for position, (entry_kind, value, _line) in enumerate(entries, 1):
            if entry_kind == "statement":
                display_id[value.node_id] = f"S{position}"
            else:
                handler_id[int(value["line"])] = f"S{position}"
        signature_text = re.sub(r"\s+", " ", str(method.signature).strip())
        nodes = [{
            "id": "S0", "node_id": None, "line": method.start,
            "kind": "Signature", "role": "signature", "text": signature_text,
        }]
        for entry_kind, value, _line in entries:
            if entry_kind == "statement":
                text_value = " ".join(part.strip() for part in value.text.splitlines() if part.strip())
                text_value = re.sub(r"\s+", " ", text_value)
                nodes.append({
                    "id": display_id[value.node_id],
                    "node_id": value.node_id,
                    "line": value.start,
                    "kind": value.kind,
                    "role": roles.get(value.node_id, "context"),
                    "text": text_value,
                    "issue_trace": any(
                        value.start <= line <= value.end for line in method_trace_lines
                    ),
                })
            else:
                nodes.append({
                    "id": handler_id[int(value["line"])],
                    "node_id": None,
                    "line": int(value["line"]),
                    "kind": "Except",
                    "role": "handler",
                    "text": str(value["text"]),
                    "issue_trace": int(value["line"]) in method_trace_lines,
                })
        edges: list[tuple[str, str, str]] = []
        if entries:
            first_kind, first_value, _line = entries[0]
            first_id = (
                display_id[first_value.node_id]
                if first_kind == "statement" else handler_id[int(first_value["line"])]
            )
            edges.append(("F", "S0", first_id))
        edge_seen: set[tuple[str, str, str]] = set()
        for label, values in (
            ("D", graph.ddg_edges),
            ("C", graph.cdg_edges),
            ("F", graph.cfg_edges),
        ):
            for source, target in values:
                if source not in retained or target not in retained or source == target:
                    continue
                edge = (label, display_id[source], display_id[target])
                if edge not in edge_seen:
                    edge_seen.add(edge)
                    edges.append(edge)
        for handler in handler_specs:
            try_candidates = [
                item for item in selected
                if item.kind == "Try" and item.start == int(handler["try_line"])
            ]
            current_handler_id = handler_id[int(handler["line"])]
            if try_candidates:
                edges.append(("C", display_id[try_candidates[0].node_id], current_handler_id))
            body_candidates = [
                item for item in selected
                if int(handler["body_start"]) <= item.start <= int(handler["body_end"])
            ]
            if body_candidates:
                edges.append(("F", current_handler_id, display_id[body_candidates[0].node_id]))
        blocks[key] = {
            "title": f"{anchors[0].function_id}  {method.file}::{method.qualname}",
            "nodes": nodes,
            "edges": edges,
            "path_mentioned": path_mentioned,
            "symbol_mentioned": symbol_mentioned,
        }

    order = [key for key in order if key in blocks]
    if not order:
        return []
    budget = max(1200, int(visual_token_budget))
    aspect = 1.50
    height_patches = max(24, int(math.sqrt(budget / aspect)))
    width_patches = max(36, budget // height_patches)
    while width_patches * height_patches > budget:
        width_patches -= 1
    canvas_width = width_patches * patch_size
    canvas_height = height_patches * patch_size
    edge_colors = {"D": "#2f72c4", "C": "#d9822b", "F": "#7a838e"}
    role_fills = {
        "anchor": "#fff0ad", "data": "#e7f1ff", "control": "#fff0df",
        "exit": "#f0e9ff", "flow": "#f2f4f6", "context": "#ffffff",
        "signature": "#e8f5e9", "handler": "#fff0df",
    }

    def arrow(draw: ImageDraw.ImageDraw, points: list[tuple[float, float]], color: str) -> None:
        draw.line(points, fill=color, width=2)
        x, y = points[-1]
        draw.polygon([(x, y), (x - 6, y - 4), (x - 6, y + 4)], fill=color)

    panels: list[Path] = []
    per_page = max(1, functions_per_image)
    columns = 2 if per_page > 1 else 1
    rows = math.ceil(per_page / columns)
    for page_index, start in enumerate(range(0, len(order), per_page), 1):
        page_keys = order[start:start + per_page]
        margin = 12
        gap = 12
        card_width = (canvas_width - 2 * margin - (columns - 1) * gap) // columns
        card_height = (canvas_height - 2 * margin - (rows - 1) * gap) // rows
        chosen_font_size = 14
        max_nodes = max(len(blocks[key]["nodes"]) for key in page_keys)
        for font_size in range(19, 11, -1):
            node_height = max(31, font_size * 2 + 8)
            header_height = max(34, font_size + 17)
            legend_height = max(22, font_size + 6)
            if header_height + legend_height + max_nodes * node_height + 12 <= card_height:
                chosen_font_size = font_size
                break
        font = load_font(chosen_font_size)
        small_font = load_font(max(11, chosen_font_size - 2))
        title_font = load_font(max(13, chosen_font_size), bold=True)
        node_height = max(31, chosen_font_size * 2 + 8)
        header_height = max(34, chosen_font_size + 17)
        legend_height = max(22, chosen_font_size + 6)
        image = Image.new("RGB", (canvas_width, canvas_height), "white")
        draw = ImageDraw.Draw(image)
        for position, key in enumerate(page_keys):
            row = position // columns
            column = position % columns
            left = margin + column * (card_width + gap)
            top = margin + row * (card_height + gap)
            right = left + card_width
            bottom = top + card_height
            draw.rounded_rectangle((left, top, right, bottom), radius=9, fill="#fbfcfd", outline="#7f8b99", width=2)
            draw.rectangle((left + 1, top + 1, right - 1, top + header_height), fill="#e9edf2")
            draw.text((left + 10, top + 6), blocks[key]["title"], fill="#1f2933", font=title_font)
            badge_right = right - 10
            for show, caption in (
                (blocks[key].get("symbol_mentioned"), "Issue symbol"),
                (blocks[key].get("path_mentioned"), "Issue path"),
            ):
                if not show:
                    continue
                badge_width = draw.textlength(caption, font=small_font) + 14
                draw.rounded_rectangle(
                    (badge_right - badge_width, top + 5, badge_right, top + header_height - 5),
                    radius=5, fill="#ffe7e7", outline="#c94f4f", width=1,
                )
                draw.text(
                    (badge_right - badge_width + 7, top + 7), caption,
                    fill="#a52a2a", font=small_font,
                )
                badge_right -= badge_width + 6
            legend_y = top + header_height + 2
            legend_x = left + 10
            for label, caption in (("D", "data"), ("C", "control"), ("F", "flow")):
                color = edge_colors[label]
                draw.line((legend_x, legend_y + 8, legend_x + 18, legend_y + 8), fill=color, width=3)
                draw.text((legend_x + 22, legend_y), caption, fill=color, font=small_font)
                legend_x += 88
            graph_top = legend_y + legend_height
            node_left = left + 56
            node_right = right - 10
            nodes = blocks[key]["nodes"]
            node_y: dict[str, float] = {}
            for node_position, node in enumerate(nodes):
                y = graph_top + node_position * node_height
                node_y[node["id"]] = y + node_height / 2
                fill = role_fills.get(node["role"], "#ffffff")
                border = (
                    "#c63d3d" if node.get("issue_trace") else
                    "#c89000" if node["role"] == "anchor" else "#8f9ba8"
                )
                draw.rounded_rectangle(
                    (node_left, y + 2, node_right, y + node_height - 3),
                    radius=5, fill=fill, outline=border, width=2,
                )
                if node.get("issue_trace"):
                    draw.text(
                        (node_right - 54, y + 5), "TRACE",
                        fill="#b42318", font=small_font,
                    )
                prefix = f"{node['id']} L{node['line']} {node['kind']}: "
                draw.text((node_left + 7, y + 5), prefix, fill="#34495e", font=small_font)
                prefix_width = draw.textlength(prefix, font=small_font)
                first_width = max(80, node_right - node_left - prefix_width - 14)
                second_width = max(80, node_right - node_left - 14)
                remaining = str(node["text"])

                def take_line(value: str, width: float) -> tuple[str, str]:
                    if draw.textlength(value, font=font) <= width:
                        return value, ""
                    cut = len(value)
                    while cut > 1 and draw.textlength(value[:cut], font=font) > width:
                        cut -= 1
                    boundary = max(value.rfind(" ", 0, cut), value.rfind(",", 0, cut))
                    if boundary >= max(8, cut // 2):
                        cut = boundary + 1
                    return value[:cut].rstrip(), value[cut:].lstrip()

                first_line, remaining = take_line(remaining, first_width)
                second_line, tail = take_line(remaining, second_width)
                if tail and len(second_line) > 3:
                    second_line = second_line[:-3].rstrip() + "..."
                for line_index, (code, x) in enumerate((
                    (first_line, node_left + 7 + prefix_width),
                    (second_line, node_left + 7),
                )):
                    if not code:
                        continue
                    text_y = y + 3 + line_index * (chosen_font_size + 4)
                    for value, color in _paper_visual_tokens(code):
                        draw.text((x, text_y), value, fill=color, font=font)
                        x += draw.textlength(value, font=font)
            lane_use = defaultdict(int)
            for label, source, target in blocks[key]["edges"]:
                if source not in node_y or target not in node_y:
                    continue
                lane = lane_use[label]
                lane_use[label] += 1
                x_lane = left + 16 + (lane % 4) * 8
                source_y = node_y[source]
                target_y = node_y[target]
                color = edge_colors[label]
                arrow(draw, [
                    (node_left, source_y), (x_lane, source_y),
                    (x_lane, target_y), (node_left, target_y),
                ], color)
                draw.text((x_lane - 3, min(source_y, target_y) + 2), label, fill=color, font=small_font)
        used_rows = math.ceil(len(page_keys) / columns)
        used_height = min(canvas_height, patch_size * max(1, math.ceil((margin + used_rows * card_height + (used_rows - 1) * gap + margin) / patch_size)))
        if used_height < canvas_height:
            image = image.crop((0, 0, canvas_width, used_height))
        path = output / f"structured_code_graph_{page_index:02d}.png"
        image.save(path, format="PNG", optimize=True)
        panels.append(path)
    return panels


def render_codeocr_bfr_function_panels(
    candidates: list[StatementCandidate],
    bundle: GraphBundle,
    repository: Path,
    output: Path,
    functions_per_image: int = 5,
    anchors_per_function: int = 2,
    patch_size: int = 28,
) -> list[Path]:
    """Render dense syntax-highlighted code sheets for function reranking.

    The renderer combines CodeOCR's code-image separation and moderate visual
    enhancement with CodeShrink's blank-free, patch-aligned layout.  Static
    relevance chooses the visible source rows; this selection policy is our
    fault-localization design, not an implementation of CodeShrink's internal
    attention-based DTS or learned ACC modules.
    """
    output.mkdir(parents=True, exist_ok=True)
    code_font = load_font(21)
    meta_font = load_font(17)
    title_font = load_font(21, bold=True)
    row_height = 29
    by_function: dict[tuple[int, str], list[StatementCandidate]] = defaultdict(list)
    order: list[tuple[int, str]] = []
    for item in sorted(candidates, key=lambda value: (value.function_rank, -value.static_score, value.start)):
        key = (item.method_index, item.function_label)
        if key not in by_function:
            order.append(key)
        by_function[key].append(item)

    blocks: dict[tuple[int, str], list[dict]] = {}
    for key in order:
        group = sorted(
            by_function[key],
            key=lambda value: (-value.static_score, value.coarse_rank, value.start),
        )
        anchors = group[:max(1, anchors_per_function)]
        method = bundle.methods[key[0]]
        try:
            source = (repository / method.file).read_text(encoding="utf-8", errors="replace")
            source_lines = source.splitlines()
            tree, _source, _lines = parse_source_tree(repository, method.file)
        except OSError:
            source_lines = []
            tree = None
        graph = next((item for item in bundle.local_graphs if item.method_index == key[0]), None)
        line_kinds: dict[int, set[str]] = defaultdict(set)
        line_kinds[method.start].add("signature")
        for anchor in anchors:
            # A control header alone is rarely enough to distinguish repair
            # responsibility.  Keep the first few body rows, including a
            # nearby else branch and its first assignment (e.g., nested-model
            # matrix construction), while still omitting the rest of a long
            # function.
            anchor_end = min(method.end, anchor.start + (5 if anchor.kind in COMPOUND_KINDS else 1))
            line_kinds[anchor.start].add("anchor")
            for line_number in range(anchor.start + 1, anchor_end + 1):
                line_kinds[line_number].add("dependency")
            for line_number in _control_header_lines(tree, anchor.start, anchor.end):
                line_kinds[line_number].add("dependency")
            if graph is not None:
                for node_id in list(anchor.backward_ids[:1]) + list(anchor.forward_ids[:1]):
                    if not 0 <= node_id < len(graph.nodes):
                        continue
                    line_number = int(graph.nodes[node_id][1])
                    if method.start <= line_number <= method.end:
                        line_kinds[line_number].add("dependency")

        # Keep one explicit exit so the image distinguishes producers from
        # wrappers/consumers even when the lexical anchor is a nearby guard.
        exits = [item for item in group if item.kind in {"Return", "Raise", "Yield", "YieldFrom"}]
        if exits:
            line_kinds[exits[0].start].add("dependency")

        rows: list[dict] = [{
            "kind": "title",
            "plain": f"{anchors[0].function_id}  {method.file}::{method.qualname}",
            "font": title_font,
        }, {
            "kind": "meta",
            "plain": "yellow=Issue-conditioned operation   blue=control/data context   > = indent",
            "font": meta_font,
        }]
        previous_line = None
        for line_number in sorted(line_kinds):
            if not 1 <= line_number <= len(source_lines):
                continue
            raw = source_lines[line_number - 1].rstrip()
            if not raw.strip() or raw.lstrip().startswith("#"):
                continue
            if previous_line is not None and line_number > previous_line + 1:
                rows.append({"kind": "gap", "plain": "      ...", "font": meta_font})
            leading = raw[:len(raw) - len(raw.lstrip(" \t"))]
            depth = min(12, len(leading.expandtabs(4)) // 4)
            prefix = f"{line_number:>4}  {'>' * depth:<12} "
            body = raw.lstrip()
            # Keep every selected source character, wrapping long lines rather
            # than shrinking the entire sheet until identifiers become blurry.
            width = 102
            chunks = [body[index:index + width] for index in range(0, len(body), width)] or [""]
            kind = "anchor" if "anchor" in line_kinds[line_number] else "dependency"
            for chunk_index, chunk in enumerate(chunks):
                row_prefix = prefix if chunk_index == 0 else " " * len(prefix)
                rows.append({
                    "kind": kind,
                    "prefix": row_prefix,
                    "tokens": _python_visual_tokens(chunk),
                    "plain": row_prefix + chunk,
                    "font": code_font,
                })
            previous_line = line_number
        rows.append({"kind": "spacer", "plain": "", "font": meta_font})
        blocks[key] = rows

    panels: list[Path] = []
    for page_index, start in enumerate(range(0, len(order), max(1, functions_per_image)), 1):
        page_keys = order[start:start + max(1, functions_per_image)]
        rows = [row for key in page_keys for row in blocks[key]]
        probe = Image.new("RGB", (16, 16), "white")
        probe_draw = ImageDraw.Draw(probe)
        max_width = max(
            (probe_draw.textbbox((0, 0), row.get("plain") or " ", font=row["font"])[2] for row in rows),
            default=1000,
        )
        width = max(1008, min(1624, max_width + 44))
        width = patch_size * ((width + patch_size - 1) // patch_size)
        height = 24 + row_height * len(rows)
        height = patch_size * ((height + patch_size - 1) // patch_size)
        image = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(image)
        y = 12
        for row in rows:
            kind = row["kind"]
            font = row["font"]
            if kind == "anchor":
                draw.rectangle((6, y - 1, width - 6, y + 24), fill="#fff2b2")
            elif kind == "dependency":
                draw.rectangle((6, y - 1, width - 6, y + 24), fill="#eaf3ff")
            elif kind == "title":
                draw.rectangle((6, y - 2, width - 6, y + 25), fill="#eef1f5")
                draw.line((6, y + 26, width - 6, y + 26), fill="#52677d", width=2)
            if "tokens" in row:
                x = 12
                prefix = row.get("prefix", "")
                draw.text((x, y), prefix, fill="#5b6573", font=font)
                x += draw.textlength(prefix, font=font)
                for value, color in row["tokens"]:
                    draw.text((x, y), value, fill=color, font=font)
                    x += draw.textlength(value, font=font)
            else:
                draw.text((12, y), row.get("plain", ""), fill="#202020", font=font)
            y += row_height
        path = output / f"codeocr_bfr_panel_{page_index:02d}.png"
        image.save(path, format="PNG", optimize=True)
        panels.append(path)
    return panels


def statement_prompt(issue: str, candidates: list[StatementCandidate], final_size: int, input_mode: str) -> str:
    ids = ", ".join(item.id for item in candidates)
    text = (
        "You are ranking executable statements for statement-level fault localization.\n"
        "Rank only the exact statement IDs supplied below. Do not invent IDs, functions, or line numbers.\n"
        "The target is the smallest statement whose behavior could explain and fix the issue, not merely a caller or symptom.\n"
        "Use forward/backward dependency evidence as local behavioral evidence. Prefer a concrete guard, state update, exception policy, call argument, or return value contradiction over name similarity.\n"
        f"Return exactly {final_size} distinct IDs in descending likelihood as JSON:\n"
        f'{{"ranked_statement_ids":["S001", "S002"], "top1_basis":{{"statement_id":"S001","reason":"..."}}}}\n\n'
        f"ISSUE:\n{issue}\n\n"
        f"AVAILABLE IDS ({len(candidates)}): {ids}\n"
    )
    if input_mode in {"text", "both"}:
        text += "\nCOMPACT STATEMENT EVIDENCE:\n" + text_candidate_lines(candidates)
    if input_mode in {"image", "both"}:
        text += "\nImages contain one compact full-function context per function, highlighted candidate IDs, and a compact candidate index."
    return text


def rank_with_model(
    client: OpenAI,
    model: str,
    prompt: str,
    image_paths: list[Path],
    expected: int,
    allowed: set[str],
) -> tuple[list[str], str, dict]:
    content: list[dict] = [{"type": "text", "text": prompt}]
    for path in image_paths:
        content.append({"type": "image_url", "image_url": {"url": data_url(path), "detail": "high"}})
    # Some vision responses spend their first output tokens explaining the
    # ranking and can be cut off before emitting the required JSON object.  A
    # parse retry is separate from the transport retry in call_text_model:
    # format failures must trigger a fresh model call, not a coarse fallback.
    last_error: Exception | None = None
    retry_content = content
    aggregate_usage: dict[str, int] = {}
    for attempt in range(1, 4):
        raw, usage = call_text_model(
            client, model, retry_content,
            max_completion_tokens=max(1024, expected * 128),
        )
        for key, value in usage.items():
            if isinstance(value, (int, float)):
                aggregate_usage[key] = aggregate_usage.get(key, 0) + int(value)
        try:
            return parse_statement_ids(raw, expected, allowed), raw, aggregate_usage
        except Exception as exc:
            last_error = exc
            if attempt < 3:
                retry_content = content + [{
                    "type": "text",
                    "text": (
                        "FORMAT RETRY: output only one compact JSON object, with no explanation "
                        "before or after it, and exactly the requested statement IDs."
                    ),
                }]
                time.sleep(attempt)
    raise RuntimeError(str(last_error))


def metric_for_rank(ranked: list[str], gold: set[str], cutoff: int) -> int:
    return int(bool(set(ranked[:cutoff]) & gold))


def average_precision(ranked: list[str], gold: set[str]) -> float:
    if not gold:
        return 0.0
    hits = 0
    total = 0.0
    for position, candidate_id in enumerate(ranked, start=1):
        if candidate_id in gold:
            hits += 1
            total += hits / position
    return total / len(gold)


def reciprocal_rank(ranked: list[str], gold: set[str]) -> float:
    for position, candidate_id in enumerate(ranked, start=1):
        if candidate_id in gold:
            return 1.0 / position
    return 0.0


def global_gold_statement_count(bundle: GraphBundle, repository: Path, patch: str) -> int:
    """Count valid BugCerberus-style gold statements across the whole repo.

    This is used only to define the end-to-end denominator.  The final ranking
    still contains IDs from the V8 Top10 gate, so a missed function naturally
    receives zero for the end-to-end hit metrics.
    """
    changed = patch_changed_old_line_events(patch)
    remove_lines = {file_name: line_set(events, "remove") for file_name, events in changed.items()}
    if not any(remove_lines.values()):
        return 0
    source_cache: dict[str, tuple[ast.AST | None, str, list[str], dict[tuple[str, int, int, int], tuple[int, int]]]] = {}
    count = 0
    for graph in bundle.local_graphs:
        if not (0 <= graph.method_index < len(bundle.methods)):
            continue
        method = bundle.methods[graph.method_index]
        lines = remove_lines.get(method.file)
        if not lines:
            continue
        if method.file not in source_cache:
            tree, source, source_lines = parse_source_tree(repository, method.file)
            source_cache[method.file] = (tree, source, source_lines, source_span_lookup(tree) if tree else {})
        _tree, _source, _source_lines, spans = source_cache[method.file]
        seen: set[tuple[int, int, int]] = set()
        for node_id, text_value in graph.statement_text.items():
            kind, node_start, node_end, col = graph.nodes[node_id]
            if not substantive_statement(kind, text_value):
                continue
            start, end = spans.get((kind, node_start, node_end, col), (node_start, node_end))
            if any(start <= line <= end for line in lines):
                key = (graph.method_index, node_id, start)
                if key not in seen:
                    seen.add(key)
                    count += 1
    return count


def evaluate_gold(
    candidates: list[StatementCandidate],
    patch: str,
    global_count: int = 0,
) -> tuple[set[str], dict]:
    changed = patch_changed_old_line_events(patch)
    remove_lines = {file_name: line_set(events, "remove") for file_name, events in changed.items()}
    add_lines = {file_name: line_set(events, "add") for file_name, events in changed.items()}
    gold: set[str] = set()
    for item in candidates:
        if any(item.start <= line <= item.end for line in remove_lines.get(item.file, set())):
            gold.add(item.id)
    return gold, {
        "changed_files": sorted(changed),
        "deleted_or_modified_old_lines": sum(len(values) for values in remove_lines.values()),
        "addition_anchor_lines": sum(len(values) for values in add_lines.values()),
        "addition_only": bool(add_lines) and not any(remove_lines.values()),
        "strict_patch_evaluable": bool(any(remove_lines.values())),
        "strict_evaluable": bool(any(remove_lines.values())) and global_count > 0,
        "gold_statement_ids_in_function_top10": sorted(gold),
        "gold_statement_count": len(gold),
        "global_gold_statement_count": global_count,
    }


def candidate_function_gate(functions: list[dict], bundle: GraphBundle, patch: str) -> bool:
    changed = patch_changed_old_line_events(patch)
    remove_lines = {file_name: line_set(events, "remove") for file_name, events in changed.items()}
    for function in functions:
        index = function.get("method_index")
        if not isinstance(index, int) or not (0 <= index < len(bundle.methods)):
            continue
        method = bundle.methods[index]
        if any(method.file == file_name and any(method.start <= line <= method.end for line in lines)
               for file_name, lines in remove_lines.items()):
            return True
    return False


def main() -> int:
    args = parse_args()
    function_records = {record["instance_id"]: record for record in read_jsonl(args.function_records)}
    stage1_records = {record["instance_id"]: record for record in read_jsonl(args.stage1_records)}
    frame = dataset_frame("SWE-bench/SWE-bench_Lite", "test", args.dataset_cache)
    rows = {str(row["instance_id"]): row for _, row in frame.iterrows()}
    requested = read_instance_ids(args.instance_ids_file)
    instance_ids = [instance_id for instance_id in function_records if instance_id in rows and instance_id in stage1_records]
    if requested is not None:
        instance_ids = [instance_id for instance_id in instance_ids if instance_id in requested]
    if args.limit:
        instance_ids = instance_ids[:args.limit]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    client = None
    if not args.skip_llm:
        api_key = os.getenv("OPENAI_API_KEY")
        api_base = args.api_base_url or os.getenv("OPENAI_API_BASE") or os.getenv("OPENAI_BASE_URL")
        if not api_key or not api_base:
            raise RuntimeError("OPENAI_API_KEY and an OpenAI-compatible API base are required unless --skip-llm is set")
        client = OpenAI(
            api_key=api_key,
            base_url=api_base,
            timeout=180.0,
            max_retries=0,
            http_client=httpx.Client(timeout=180.0, trust_env=False),
        )

    records: list[dict] = []
    for position, instance_id in enumerate(instance_ids, start=1):
        destination = args.output_dir / instance_id
        result_path = destination / "result.json"
        if args.resume and result_path.exists():
            record = json.loads(result_path.read_text(encoding="utf-8"))
            # A model-format failure leaves a fallback final_statement_ids list in
            # the record, but it must be retried when --resume is requested.
            if (
                not record.get("error")
                and not record.get("final_error")
                and (args.skip_llm or record.get("final_statement_ids"))
            ):
                records.append(record)
                # Keep the aggregate JSONL synchronized when a run resumes.
                # Previously resumed result.json files were added only to the
                # in-memory list, so summary.json could report all instances
                # while records.jsonl silently omitted the resumed ones.
                (args.output_dir / "records.jsonl").write_text(
                    "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records),
                    encoding="utf-8",
                )
                print(f"[{position}/{len(instance_ids)}] {instance_id} resumed", flush=True)
                continue
        destination.mkdir(parents=True, exist_ok=True)
        row = rows[instance_id]
        record: dict = {"instance_id": instance_id, "model": args.model, "input_mode": args.input_mode}
        try:
            bundle = load_bundle(args.graph_cache / f"{instance_id}.pkl.gz")
            repository = ensure_checkout(str(row["repo"]), str(row["base_commit"]), args.repo_cache)
            issue = str(row["problem_statement"])
            functions, function_info = resolve_function_candidates(
                function_records[instance_id], stage1_records[instance_id], args.function_top_k,
            )
            all_candidates, candidates = build_statement_candidates(
                bundle, repository, functions, issue, args.coarse_k,
                args.max_per_function,
            )
            global_count = global_gold_statement_count(bundle, repository, str(row["patch"]))
            gold, gold_info = evaluate_gold(all_candidates, str(row["patch"]), global_count)
            # Every candidate in ``all_candidates`` belongs to the V8 function
            # gate, so an exact statement overlap is the cleanest conditional
            # gate test.  The line-range helper remains available for audits,
            # but is intentionally not used as the primary denominator.
            gate_hit = bool(gold)
            coarse_ids = [item.id for item in candidates]
            image_paths = render_panels(
                candidates, bundle, repository, destination / "images", args.image_width, args.max_image_height,
            )
            effective_final_size = min(args.final_size, len(candidates))
            prompt = statement_prompt(issue[:args.issue_chars], candidates, effective_final_size, args.input_mode)
            (destination / "statement_prompt.txt").write_text(prompt, encoding="utf-8")
            final_ids = coarse_ids[:effective_final_size]
            raw_response = None
            usage: dict = {}
            final_error = None
            if not args.skip_llm and client is not None and effective_final_size:
                try:
                    final_ids, raw_response, usage = rank_with_model(
                        client, args.model, prompt, image_paths if args.input_mode in {"image", "both"} else [],
                        effective_final_size, set(coarse_ids),
                    )
                except Exception as exc:
                    final_error = f"{type(exc).__name__}: {exc}"
                    final_ids = coarse_ids[:effective_final_size]
            if raw_response is not None:
                (destination / "statement_response.txt").write_text(raw_response, encoding="utf-8")
            final_top = {f"final_top{k}": metric_for_rank(final_ids, gold, k) for k in (1, 3, 5, 10)}
            coarse_top = {f"coarse_top{k}": metric_for_rank(coarse_ids, gold, k) for k in (1, 3, 5, 10)}
            record.update({
                "function_ids": [item.get("function_id") for item in functions],
                "function_labels": [item.get("label") for item in functions],
                "function_ranks": [item.get("function_rank") for item in functions],
                "function_candidate_info": function_info,
                "function_gate_hit": int(gate_hit),
                "candidate_count": len(candidates),
                "all_gate_statement_count": len(all_candidates),
                "coarse_k": args.coarse_k,
                "effective_final_size": effective_final_size,
                "coarse_statement_ids": coarse_ids,
                "final_statement_ids": final_ids,
                "gold_statement_ids": sorted(gold),
                "candidate_metadata": [item.audit_json() for item in all_candidates],
                "gold_info": gold_info,
                "global_gold_statement_count": global_count,
                "strict_evaluable": int(gold_info["strict_evaluable"]),
                "addition_only": int(gold_info["addition_only"]),
                "mrr": reciprocal_rank(final_ids, gold),
                "map_at_10": average_precision(final_ids[:10], gold),
                **coarse_top,
                **final_top,
                "input_tokens": int(usage.get("prompt_tokens", 0)),
                "output_tokens": int(usage.get("completion_tokens", 0)),
                "total_tokens": int(usage.get("total_tokens", 0)),
                "image_count": len(image_paths),
                "final_error": final_error,
            })
        except Exception as exc:
            record.update({"error": f"{type(exc).__name__}: {exc}"})
        result_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        records.append(record)
        (args.output_dir / "records.jsonl").write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records), encoding="utf-8",
        )
        print(
            f"[{position}/{len(instance_ids)}] {instance_id} functions={len(record.get('function_ids', []))} "
            f"statements={record.get('candidate_count', 0)} final_top1={record.get('final_top1', 0)} "
            f"error={bool(record.get('error') or record.get('final_error'))}", flush=True,
        )

    strict = [record for record in records if record.get("strict_evaluable")]
    conditional = [record for record in strict if record.get("function_gate_hit")]
    additions = [record for record in records if record.get("addition_only")]

    def average(records_: list[dict], key: str) -> float:
        return sum(float(record.get(key, 0.0)) for record in records_) / len(records_) if records_ else 0.0

    summary = {
        "version": "statement-two-stage-v1",
        "model": args.model,
        "input_mode": args.input_mode,
        "function_top_k": args.function_top_k,
        "coarse_k": args.coarse_k,
        "final_size": args.final_size,
        "instances": len(records),
        "errors": sum(bool(record.get("error")) for record in records),
        "final_errors": sum(bool(record.get("final_error")) for record in records),
        "strict_evaluable_instances": len(strict),
        "conditional_function_gate_instances": len(conditional),
        "addition_only_instances": len(additions),
        "function_gate_rate_on_strict": average(strict, "function_gate_hit"),
        "coarse_top1": average(strict, "coarse_top1"),
        "coarse_top3": average(strict, "coarse_top3"),
        "coarse_top5": average(strict, "coarse_top5"),
        "coarse_top10": average(strict, "coarse_top10"),
        "final_top1_end_to_end": average(strict, "final_top1"),
        "final_top3_end_to_end": average(strict, "final_top3"),
        "final_top5_end_to_end": average(strict, "final_top5"),
        "final_top10_end_to_end": average(strict, "final_top10"),
        "final_top1_conditional": average(conditional, "final_top1"),
        "final_top3_conditional": average(conditional, "final_top3"),
        "final_top5_conditional": average(conditional, "final_top5"),
        "final_top10_conditional": average(conditional, "final_top10"),
        "mrr_end_to_end": average(strict, "mrr"),
        "map_at_10_end_to_end": average(strict, "map_at_10"),
        "average_candidates": average(records, "candidate_count"),
        "average_total_tokens": average(records, "total_tokens"),
        "average_input_tokens": average(records, "input_tokens"),
        "average_output_tokens": average(records, "output_tokens"),
        "notes": [
            "Primary labels use deleted/modified old-side lines; addition-only instances are diagnostic only.",
            "Function gate and statement ranker are reported separately.",
            "A V8 run with output_size=10 is required for a genuine function Top10 experiment.",
        ],
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
