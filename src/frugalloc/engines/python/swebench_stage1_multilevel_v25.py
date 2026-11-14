#!/usr/bin/env python3
"""V25: evidence-complete file, function, and statement localization.

Each level first constructs an unordered multi-source candidate pool. The
model receives real evidence and a relation image, emits role factors rather
than a ranking, and participates in the only final ranking at that level.
File probabilities are soft priors: function discovery remains repository
wide, so an early file mistake cannot remove a function from consideration.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import math
import os
import re
import time
import traceback
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd
import httpx
from openai import OpenAI
from PIL import Image, ImageDraw, ImageFont

from swebench_file_retrieval_v24 import (
    MultiSourceFileResult,
    build_multisource_file_retrieval,
    complete_file_graph,
    relation_family,
    relation_stratified_edges,
)
from swebench_multilevel_retrieval_v25 import (
    MethodRetrievalResult,
    StatementCandidate,
    StatementRetrievalResult,
    build_method_retrieval,
    build_statement_retrieval,
    method_relation_graph,
)
from swebench_program_graph_v11 import GraphBundle, load_bundle
from swebench_stage1_interproc_v13a import InterproceduralAnalyzer
from swebench_stage1_program_graph_v11 import gold_labels, normalize
from swebench_stage1_statement_v16 import (
    build_statement_features,
)
from swebench_static_stage1 import (
    dataset_frame,
    extract_issue_signals,
    patch_changed_old_lines,
)


VERSION = "swebench-stage1-multilevel-v25"
MODEL = "qwen3.7-plus"
FILE_POOL_SIZE = 20
METHOD_POOL_SIZE = 64
STATEMENT_POOL_SIZE = 100
JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


@dataclass
class RoleFactor:
    primary: float = 0.5
    secondary: float = 0.5
    support: float = 0.5
    negative: float = 0.0
    confidence: float = 0.0


@dataclass
class LevelFactors:
    candidates: dict[str, RoleFactor]
    preferences: list[tuple[str, str, float]]


@dataclass
class RankedLevel:
    order: list[str]
    scores: dict[str, float]
    probabilities: dict[str, float]
    factors: LevelFactors


def clamp(value: object, low: float = 0.0, high: float = 1.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return low
    return min(high, max(low, number))


def stable_key(instance_id: str, value: str) -> str:
    return hashlib.sha1(f"{instance_id}|{value}".encode()).hexdigest()


def opaque_ids(
    instance_id: str,
    values: Iterable[str],
    prefix: str,
) -> tuple[dict[str, str], dict[str, str]]:
    ordered = sorted(values, key=lambda value: stable_key(instance_id, value))
    by_id = {
        f"{prefix}{position:02d}": value
        for position, value in enumerate(ordered, start=1)
    }
    return by_id, {value: identifier for identifier, value in by_id.items()}


def compact(value: str, limit: int) -> str:
    return re.sub(r"\s+", " ", value or "").strip()[:limit]


def compact_issue(value: str, limit: int) -> str:
    """Preserve the title and diagnostic tail of noisy issue reports."""
    value = re.sub(r"<!--[\s\S]*?-->", " ", value or "")
    normalized = re.sub(r"\s+", " ", value).strip()
    if len(normalized) <= limit:
        return normalized

    lines = [
        re.sub(r"\s+", " ", line).strip()
        for line in value.replace("\r", "\n").split("\n")
        if line.strip()
    ]
    diagnostic = " ".join(
        line for line in lines
        if re.search(
            r"(?:Traceback|\b(?:TypeError|ValueError|RuntimeError|Exception|"
            r"Error|Warning)\b|\.py[:\"', ]+\d+|\bassert\b|"
            r"expected|actual|should|does not|fails?|wrong)",
            line,
            re.IGNORECASE,
        )
    )
    head_size = max(300, limit // 3)
    diagnostic_size = min(limit // 3, len(diagnostic))
    tail_size = limit - head_size - diagnostic_size - 40
    pieces = [normalized[:head_size]]
    if diagnostic_size:
        pieces.append(diagnostic[:diagnostic_size])
    if tail_size > 0:
        pieces.append(normalized[-tail_size:])
    return " ... [middle omitted] ... ".join(pieces)[:limit]


def quantize(value: float) -> int:
    return min(4, max(0, round(clamp(value) * 4)))


def first_json(text: str) -> dict:
    match = JSON_RE.search(text)
    if not match:
        raise ValueError("No JSON object in model response")
    return json.loads(match.group(0))


def parse_level_factors(
    payload: dict,
    field: str,
    valid_ids: set[str],
) -> LevelFactors:
    valid_rows = [
        row
        for row in payload.get(field, ())
        if isinstance(row, list) and len(row) >= 6
    ]
    factor_scale = 5.0 if any(
        any(
            isinstance(value, (int, float)) and float(value) > 4.0
            for value in row[1:5]
        )
        for row in valid_rows
    ) else 4.0
    factors: dict[str, RoleFactor] = {}
    for row in valid_rows:
        identifier = str(row[0]).upper()
        if identifier not in valid_ids:
            continue
        factors[identifier] = RoleFactor(
            primary=clamp(row[1], 0, factor_scale) / factor_scale,
            secondary=clamp(row[2], 0, factor_scale) / factor_scale,
            support=clamp(row[3], 0, factor_scale) / factor_scale,
            negative=clamp(row[4], 0, factor_scale) / factor_scale,
            confidence=clamp(row[5]),
        )
    minimum = (
        min(5, len(valid_ids))
        if field == "statements"
        else max(1, math.ceil(0.75 * len(valid_ids)))
    )
    if len(factors) < minimum:
        raise ValueError(
            f"Only {len(factors)}/{len(valid_ids)} factors parsed"
        )
    for identifier in valid_ids:
        if field == "statements":
            factors.setdefault(
                identifier,
                RoleFactor(
                    primary=0.05,
                    secondary=0.05,
                    support=0.10,
                    negative=0.25,
                    confidence=0.20,
                ),
            )
        else:
            factors.setdefault(identifier, RoleFactor())
    preferences: list[tuple[str, str, float]] = []
    for row in payload.get("preferences", ()):
        if not isinstance(row, list) or len(row) < 3:
            continue
        winner, loser = str(row[0]).upper(), str(row[1]).upper()
        if winner in valid_ids and loser in valid_ids and winner != loser:
            preferences.append((winner, loser, clamp(row[2])))
    return LevelFactors(factors, preferences)


def neutral_factors(valid_ids: set[str]) -> LevelFactors:
    return LevelFactors(
        {identifier: RoleFactor() for identifier in valid_ids},
        [],
    )


def image_data_url(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def usage_dict(value: object) -> dict:
    if value is None:
        return {}
    return value.model_dump(exclude_none=True)


def call_level_model(
    client: OpenAI,
    model: str,
    prompt: str,
    image_path: Path | None,
    field: str,
    valid_ids: set[str],
    attempts: int = 3,
) -> tuple[LevelFactors, dict, str]:
    content = [{"type": "text", "text": prompt}]
    if image_path is not None:
        content.append({
            "type": "image_url",
            "image_url": {"url": image_data_url(image_path)},
        })
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            stream = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Return one compact JSON object only. Candidate "
                            "IDs are opaque and are not ranks."
                        ),
                    },
                    {"role": "user", "content": content},
                ],
                temperature=0,
                max_completion_tokens=4096,
                extra_body={
                    "enable_thinking": False,
                    "thinking_budget": 0,
                },
                stream=True,
                stream_options={"include_usage": True},
            )
            parts: list[str] = []
            usage: dict = {}
            for chunk in stream:
                if chunk.choices:
                    delta = chunk.choices[0].delta.content
                    if isinstance(delta, str):
                        parts.append(delta)
                if getattr(chunk, "usage", None):
                    usage = usage_dict(chunk.usage)
            raw = "".join(parts)
            if not raw.strip():
                raise RuntimeError("Model returned no text")
            return (
                parse_level_factors(first_json(raw), field, valid_ids),
                usage,
                raw,
            )
        except Exception as exc:
            last_error = exc
            if attempt < attempts:
                time.sleep(4 * attempt)
    raise RuntimeError(str(last_error))


def load_or_call(
    client: OpenAI | None,
    model: str,
    prompt: str,
    image_path: Path | None,
    field: str,
    valid_ids: set[str],
    output_dir: Path,
    stem: str,
    offline_only: bool,
    resume: bool,
) -> tuple[LevelFactors, dict]:
    response_path = output_dir / f"{stem}_response.txt"
    usage_path = output_dir / f"{stem}_usage.json"
    if resume and response_path.exists():
        raw = response_path.read_text(encoding="utf-8")
        factors = parse_level_factors(first_json(raw), field, valid_ids)
        usage = (
            json.loads(usage_path.read_text(encoding="utf-8"))
            if usage_path.exists()
            else {}
        )
        return factors, usage
    if offline_only:
        return neutral_factors(valid_ids), {}
    if client is None:
        raise RuntimeError("A model client is required")
    factors, usage, raw = call_level_model(
        client, model, prompt, image_path, field, valid_ids
    )
    response_path.write_text(raw, encoding="utf-8")
    usage_path.write_text(json.dumps(usage, indent=2), encoding="utf-8")
    return factors, usage


def parse_route_payload(
    payload: dict,
    valid_ids: set[str],
) -> list[tuple[str, str]]:
    routes: list[tuple[str, str]] = []
    for row in payload.get("expand", ()):
        if not isinstance(row, list) or len(row) < 2:
            continue
        identifier = str(row[0]).upper()
        relation = re.sub(r"[^a-z_]", "", str(row[1]).lower())
        if identifier in valid_ids and relation:
            routes.append((identifier, relation))
    return routes[:6]


def call_file_router(
    client: OpenAI,
    model: str,
    prompt: str,
    image_path: Path,
    valid_ids: set[str],
    attempts: int = 3,
) -> tuple[list[tuple[str, str]], dict, str]:
    content = [
        {"type": "text", "text": prompt},
        {
            "type": "image_url",
            "image_url": {"url": image_data_url(image_path)},
        },
    ]
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            stream = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": content}],
                temperature=0,
                max_completion_tokens=384,
                extra_body={
                    "enable_thinking": False,
                    "thinking_budget": 0,
                },
                stream=True,
                stream_options={"include_usage": True},
            )
            parts: list[str] = []
            usage: dict = {}
            for chunk in stream:
                if chunk.choices:
                    delta = chunk.choices[0].delta.content
                    if isinstance(delta, str):
                        parts.append(delta)
                if getattr(chunk, "usage", None):
                    usage = usage_dict(chunk.usage)
            raw = "".join(parts)
            if not raw.strip():
                raise RuntimeError("File router returned no text")
            routes = parse_route_payload(first_json(raw), valid_ids)
            return routes, usage, raw
        except Exception as exc:
            last_error = exc
            if attempt < attempts:
                time.sleep(4 * attempt)
    raise RuntimeError(str(last_error))


def load_or_call_file_router(
    client: OpenAI | None,
    model: str,
    prompt: str,
    image_path: Path,
    valid_ids: set[str],
    output_dir: Path,
    offline_only: bool,
    resume: bool,
) -> tuple[list[tuple[str, str]], dict]:
    response_path = output_dir / "file_route_response.txt"
    usage_path = output_dir / "file_route_usage.json"
    if resume and response_path.exists():
        raw = response_path.read_text(encoding="utf-8")
        usage = (
            json.loads(usage_path.read_text(encoding="utf-8"))
            if usage_path.exists()
            else {}
        )
        return parse_route_payload(first_json(raw), valid_ids), usage
    if offline_only:
        return [], {}
    if client is None:
        raise RuntimeError("A model client is required")
    routes, usage, raw = call_file_router(
        client, model, prompt, image_path, valid_ids
    )
    response_path.write_text(raw, encoding="utf-8")
    usage_path.write_text(json.dumps(usage, indent=2), encoding="utf-8")
    return routes, usage


def file_route_prompt(
    problem: str,
    cards: str,
    identifiers: list[str],
) -> str:
    return f"""Choose a small number of graph expansions for file localization.

Issue:
{compact_issue(problem, 1800)}

Current unordered evidence cards:
{cards}

Do not rank files. Select at most four candidate IDs and relation types whose
unseen neighbors may contain the root cause. Prefer independent causal
branches rather than repeatedly following one path. Relation direction is:
calls_into caller->callee; called_from callee->caller; inherits child->parent;
inherited_by parent->child; overrides child->parent; overridden_by
parent->child; imports importer->imported; imported_by imported->importer.
The program also checks same-family two-hop peers for inheritance and
overrides. The program, not you, will enumerate neighbors.

Return compact JSON only:
{{"expand":[["F01","data_producer"],["F02","calls_into"]]}}
Allowed IDs: {",".join(identifiers)}
"""


def expand_file_pool(
    bundle: GraphBundle,
    preliminary: list[str],
    baseline: list[str],
    id_to_file: dict[str, str],
    routes: list[tuple[str, str]],
    static_scores: dict[str, float],
    final_size: int,
) -> tuple[list[str], list[dict]]:
    graph = complete_file_graph(bundle)
    selected = list(preliminary)
    seen = set(selected)
    proposed: list[tuple[float, str, str, str, int]] = []
    for route_index, (identifier, requested) in enumerate(routes):
        source = id_to_file[identifier]
        family = relation_family(requested)
        first_hops: list[tuple[str, str, float]] = []
        for target, relation, weight in relation_stratified_edges(
            graph.get(source, ())
        ):
            if relation_family(relation) != family:
                continue
            first_hops.append((target, relation, weight))
            if target not in seen:
                score = weight * (
                    0.35 + 0.65 * static_scores.get(target, 0.0)
                )
                proposed.append(
                    (score, target, source, relation, route_index)
                )
        if family not in {
            relation_family("inherits"),
            relation_family("overrides"),
        }:
            continue
        for bridge, relation, first_weight in first_hops:
            for target, second_relation, second_weight in relation_stratified_edges(
                graph.get(bridge, ())
            ):
                if target == source or target in seen:
                    continue
                if relation_family(second_relation) != family:
                    continue
                score = math.sqrt(first_weight * second_weight) * (
                    0.38 + 0.62 * static_scores.get(target, 0.0)
                )
                proposed.append((
                    score,
                    target,
                    source,
                    f"{relation}>{second_relation}",
                    route_index,
                ))
    expansion_log: list[dict] = []

    ordered: list[tuple[float, str, str, str, int]] = []
    for route_index in range(len(routes)):
        route_values = sorted(
            (item for item in proposed if item[4] == route_index),
            key=lambda item: (-item[0], item[1], item[2]),
        )
        if route_values:
            ordered.append(route_values[0])
    ordered.extend(sorted(
        proposed,
        key=lambda item: (-item[0], item[1], item[2]),
    ))
    for score, target, source, relation, _ in ordered:
        if len(selected) >= final_size:
            break
        if target in seen:
            continue
        selected.append(target)
        seen.add(target)
        expansion_log.append({
            "source": source,
            "relation": relation,
            "target": target,
            "score": score,
        })
    for file_name in baseline:
        if len(selected) >= final_size:
            break
        if file_name not in seen:
            selected.append(file_name)
            seen.add(file_name)
    return selected, expansion_log


def preference_scores(
    valid_ids: set[str],
    preferences: list[tuple[str, str, float]],
) -> dict[str, float]:
    raw = {identifier: 0.0 for identifier in valid_ids}
    for winner, loser, strength in preferences:
        raw[winner] += strength
        raw[loser] -= strength
    values = list(raw)
    return dict(zip(values, normalize([raw[value] for value in values])))


def model_scores(
    factors: LevelFactors,
    level: str,
) -> dict[str, float]:
    values: dict[str, float] = {}
    for identifier, factor in factors.candidates.items():
        if level == "file":
            # primary=root cause, secondary=symptom, support=bridge.
            value = (
                0.62 * factor.primary
                + 0.08 * factor.secondary
                + 0.18 * factor.support
                + 0.12 * factor.confidence
                - 0.30 * factor.negative
            )
        elif level == "method":
            # primary=responsibility, secondary=behavior, support=data/control.
            value = (
                0.50 * factor.primary
                + 0.20 * factor.secondary
                + 0.20 * factor.support
                + 0.10 * factor.confidence
                - 0.28 * factor.negative
            )
        else:
            # primary=fault expression, secondary=causal, support=context.
            value = (
                0.48 * factor.primary
                + 0.30 * factor.secondary
                + 0.12 * factor.support
                + 0.10 * factor.confidence
                - 0.28 * factor.negative
            )
        values[identifier] = value
    names = list(values)
    return dict(zip(names, normalize([values[name] for name in names])))


def rank_joint(
    keys: list[str],
    static_scores: dict[str, float],
    factors: LevelFactors,
    adjacency: dict[str, list[tuple[str, str, float]]],
    level: str,
) -> RankedLevel:
    static_values = normalize([static_scores.get(key, 0.0) for key in keys])
    static = dict(zip(keys, static_values))
    model = model_scores(factors, level)
    pairwise = preference_scores(set(keys), factors.preferences)
    base = {
        key: (
            0.425 * static[key]
            + 0.425 * model[key]
            + 0.15 * pairwise[key]
        )
        for key in keys
    }
    current = dict(base)
    if level != "file":
        for _ in range(2):
            support = {key: 0.0 for key in keys}
            for source in keys:
                edges = [
                    (target, weight)
                    for target, _, weight in adjacency.get(source, ())
                    if target in support
                ]
                total = sum(weight for _, weight in edges) or 1.0
                for target, weight in edges:
                    support[target] += current[source] * weight / total
            normalized = normalize([support[key] for key in keys])
            graph_support = dict(zip(keys, normalized))
            current = {
                key: 0.88 * base[key] + 0.12 * graph_support[key]
                for key in keys
            }
    order = sorted(keys, key=lambda key: (-current[key], key))
    peak = max(current.values(), default=0.0)
    exponentials = {
        key: math.exp((value - peak) / 0.20)
        for key, value in current.items()
    }
    total = sum(exponentials.values()) or 1.0
    probabilities = {
        key: value / total for key, value in exponentials.items()
    }
    return RankedLevel(order, current, probabilities, factors)


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        Path("C:/Windows/Fonts/consolab.ttf" if bold else "C:/Windows/Fonts/consola.ttf"),
        Path("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"),
    ]
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def render_relation_evidence(
    title: str,
    rows: list[tuple[str, str, str, str]],
    edges: list[tuple[str, str, str]],
    output: Path,
) -> None:
    width = 2800
    margin = 28
    row_height = 76
    visible = rows[:20]
    identifiers = [row[0] for row in rows]
    cell = max(9, min(22, 1250 // max(1, len(identifiers))))
    matrix_size = cell * len(identifiers)
    height = max(
        100 + row_height * len(visible) + 44,
        190 + matrix_size,
    )
    canvas = Image.new("RGB", (width, height), "#f5f7fa")
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 18), title, font=_font(28, True), fill="#14213d")
    draw.text(
        (margin, 58),
        "ID | entity | evidence | graph links",
        font=_font(17, True),
        fill="#49647e",
    )
    edge_by_source: dict[str, list[str]] = defaultdict(list)
    for source, target, relation in edges:
        edge_by_source[source].append(f"{relation}>{target}")
    for position, (identifier, label, evidence, extra) in enumerate(visible):
        y = 94 + position * row_height
        fill = "#ffffff" if position % 2 == 0 else "#edf4fa"
        draw.rectangle((margin, y, width - margin, y + row_height - 4), fill=fill)
        draw.text((margin + 10, y + 8), identifier, font=_font(18, True), fill="#0b6e99")
        draw.text((margin + 88, y + 8), compact(label, 94), font=_font(17, True), fill="#1f2937")
        draw.text((margin + 88, y + 35), compact(evidence, 68), font=_font(15), fill="#334e68")
        links = ";".join(edge_by_source.get(identifier, ())[:4]) or extra
        draw.text((870, y + 35), compact(links, 58), font=_font(14), fill="#6b4f1d")

    matrix_x = 1460
    matrix_y = 150
    draw.text(
        (matrix_x, 20),
        "All-candidate relation matrix",
        font=_font(24, True),
        fill="#14213d",
    )
    relation_colors = {
        "call": "#2f6fed",
        "data": "#1f9d55",
        "ddg": "#1f9d55",
        "cfg": "#7b61a8",
        "cdg": "#d97706",
        "override": "#b23a48",
        "inherit": "#b23a48",
        "exception": "#d64545",
        "import": "#607d8b",
        "same_class": "#8a6d3b",
    }

    def relation_color(relation: str) -> str:
        lower = relation.lower()
        for prefix, color in relation_colors.items():
            if prefix in lower:
                return color
        return "#5c677d"

    positions = {identifier: index for index, identifier in enumerate(identifiers)}
    for index, identifier in enumerate(identifiers):
        y = matrix_y + index * cell
        draw.text(
            (matrix_x - 46, y),
            identifier,
            font=_font(max(8, cell - 2), True),
            fill="#334e68",
        )
        if index % max(1, math.ceil(50 / max(1, cell))) == 0:
            x = matrix_x + index * cell
            draw.text(
                (x, matrix_y - 24),
                identifier,
                font=_font(max(8, cell - 2), True),
                fill="#334e68",
            )
    draw.rectangle(
        (matrix_x, matrix_y, matrix_x + matrix_size, matrix_y + matrix_size),
        outline="#9aa9ba",
        width=2,
    )
    for source, target, relation in edges:
        if source not in positions or target not in positions:
            continue
        x = matrix_x + positions[target] * cell
        y = matrix_y + positions[source] * cell
        draw.rectangle(
            (x + 1, y + 1, x + cell - 1, y + cell - 1),
            fill=relation_color(relation),
        )
    legend_y = matrix_y + matrix_size + 20
    legend_x = matrix_x
    for label, color in relation_colors.items():
        draw.rectangle((legend_x, legend_y, legend_x + 18, legend_y + 18), fill=color)
        draw.text(
            (legend_x + 24, legend_y),
            label,
            font=_font(13),
            fill="#334e68",
        )
        legend_x += 130
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, optimize=True)


def file_cards_and_visual(
    instance_id: str,
    bundle: GraphBundle,
    retrieval: MultiSourceFileResult,
    output: Path,
    route_only: bool = False,
) -> tuple[str, dict[str, str]]:
    by_id, by_value = opaque_ids(instance_id, retrieval.pool, "F")
    lines: list[str] = []
    visual_rows: list[tuple[str, str, str, str]] = []
    for identifier, file_name in by_id.items():
        evidence = retrieval.evidence[file_name]
        origins = []
        if evidence.anchor_reasons:
            if any(
                reason.startswith(("configured-module:", "qualified:", "module:"))
                for reason in evidence.anchor_reasons
            ):
                origins.append("implementation-anchor")
            if any(
                not reason.startswith(("configured-module:", "qualified:", "module:"))
                for reason in evidence.anchor_reasons
            ):
                origins.append("symptom-anchor")
        if evidence.implementation_lines:
            origins.append("implementation-definition")
        if evidence.behavior_terms:
            origins.append("behavior")
        if evidence.structural_paths:
            origins.append("structure")
        if evidence.child_methods:
            origins.append("child-backfill")
        path = compact(evidence.structural_paths[0], 150) if evidence.structural_paths else "-"
        child_values = [
            *(f"module-{value}" for value in evidence.implementation_lines),
            *evidence.child_methods,
        ][:3]
        child = (
            " || ".join(compact(value, 180) for value in child_values)
            if child_values else "-"
        )
        line = (
            f"{identifier}|file={file_name}|src={','.join(origins) or '-'}"
            f"|terms={','.join(evidence.behavior_terms[:6]) or '-'}"
            f"|path={path}"
        )
        if not route_only:
            line += f"|child={child}"
        lines.append(line)
        visual_rows.append((
            identifier,
            file_name,
            f"sources={','.join(origins)} terms={','.join(evidence.behavior_terms)}",
            "",
        ))
    pool = set(retrieval.pool)
    edges = []
    for source, values in complete_file_graph(bundle).items():
        if source not in pool:
            continue
        for target, relation, _ in values:
            if target in pool:
                edges.append((by_value[source], by_value[target], relation))
    render_relation_evidence(
        "File evidence and cross-file causal relations",
        visual_rows,
        edges,
        output,
    )
    return "\n".join(lines), by_id


def file_prompt(problem: str, cards: str, identifiers: list[str]) -> str:
    return f"""Infer file-level fault responsibility from an unordered pool.

Issue:
{compact_issue(problem, 2200)}

Evidence cards:
{cards}

The image is a structural auxiliary view of the same candidates. A
symptom-anchor names an observed location and is not proof of root cause. An
implementation-anchor is an exact configured module or qualified code entity
and is positive implementation evidence, though still not conclusive. Explicit
child evidence marks code that contains an Issue identifier or option literally.
Paths were discovered through calls, imports, field data flow, inheritance,
overrides, and exception propagation. Judge each file as a root-cause
implementation, symptom location, or structural bridge.

Return compact JSON only:
{{"files":[["F01",root0to4,symptom0to4,bridge0to4,
contradiction0to4,confidence0to1]],"preferences":[["F01","F02",0to1]]}}
Use at least 75% of these IDs: {",".join(identifiers)}
"""


def method_cards_and_visual(
    instance_id: str,
    bundle: GraphBundle,
    retrieval: MethodRetrievalResult,
    output: Path,
) -> tuple[str, dict[str, int]]:
    by_id_raw, by_index = opaque_ids(
        instance_id, [str(index) for index in retrieval.pool], "M"
    )
    by_id = {identifier: int(value) for identifier, value in by_id_raw.items()}
    index_to_id = {int(value): identifier for value, identifier in by_index.items()}
    lines: list[str] = []
    visual_rows: list[tuple[str, str, str, str]] = []
    for identifier, index in by_id.items():
        method = bundle.methods[index]
        evidence = retrieval.evidence[index]
        lines.append(
            f"{identifier}|method={method.label}|src={','.join(evidence.origins) or '-'}"
            f"|file_probability={evidence.file_probability:.4f}"
            f"|terms={','.join(evidence.behavior_terms[:6]) or '-'}"
            f"|path={compact(evidence.graph_paths[0], 140) if evidence.graph_paths else '-'}"
            f"|relations={','.join(evidence.relations[:6]) or '-'}"
            f"|code={compact(evidence.statements[0], 180) if evidence.statements else '-'}"
        )
        visual_rows.append((
            identifier,
            method.label,
            f"src={','.join(evidence.origins)} fp={evidence.file_probability:.3f}",
            "",
        ))
    edges = []
    graph = method_relation_graph(bundle, set(retrieval.pool))
    for source, values in graph.items():
        for target, relation, _ in values:
            if source in index_to_id and target in index_to_id:
                edges.append((index_to_id[source], index_to_id[target], relation))
    render_relation_evidence(
        "Function evidence and interprocedural relations",
        visual_rows,
        edges,
        output,
    )
    return "\n".join(lines), by_id


def method_prompt(problem: str, cards: str, identifiers: list[str]) -> str:
    return f"""Infer function-level fault responsibility from an unordered pool.

Issue:
{compact_issue(problem, 2200)}

Evidence cards:
{cards}

Candidates were discovered repository-wide from behavior, statement,
interprocedural graph, and file-prior channels. File probability is only a
soft prior; do not reject a strong function merely because its file is low.
The image shows call, data, override, and class relations among candidates.

Return compact JSON only:
{{"methods":[["M01",responsibility0to4,behavior0to4,
data_control_support0to4,wrapper_or_contradiction0to4,confidence0to1]],
"preferences":[["M01","M02",0to1]]}}
Use at least 75% of these IDs: {",".join(identifiers)}
"""


def statement_cards_and_visual(
    instance_id: str,
    bundle: GraphBundle,
    retrieval: StatementRetrievalResult,
    output: Path,
) -> tuple[str, dict[str, StatementCandidate]]:
    by_id, _ = opaque_ids(
        instance_id, [candidate.key for candidate in retrieval.pool], "S"
    )
    candidates = {candidate.key: candidate for candidate in retrieval.pool}
    id_to_candidate = {
        identifier: candidates[key] for identifier, key in by_id.items()
    }
    key_to_id = {candidate.key: identifier for identifier, candidate in id_to_candidate.items()}
    lines: list[str] = []
    visual_rows: list[tuple[str, str, str, str]] = []
    for identifier, candidate in id_to_candidate.items():
        evidence = retrieval.evidence[candidate.key]
        method = bundle.methods[candidate.method_index]
        relation_types = list(dict.fromkeys(
            value.split(":", 1)[0] for value in evidence.relations
        ))
        lines.append(
            f"{identifier}|m={method.label}|line={candidate.start}-{candidate.end}"
            f"|kind={candidate.kind}|mp={evidence.method_probability:.4f}"
            f"|terms={','.join(evidence.terms[:6]) or '-'}"
            f"|symbols=d:{','.join(evidence.definitions[:3]) or '-'};"
            f"u:{','.join(evidence.uses[:3]) or '-'}"
            f"|rel={','.join(relation_types[:4]) or '-'}"
            f"|code={compact(candidate.text, 150)}"
        )
        visual_rows.append((
            identifier,
            f"{candidate.file}:{candidate.start} {candidate.kind}",
            candidate.text,
            "",
        ))
    edges = []
    for source, values in retrieval.adjacency.items():
        if source not in key_to_id:
            continue
        for target, relation, _ in values:
            if target in key_to_id:
                edges.append((key_to_id[source], key_to_id[target], relation))
    render_relation_evidence(
        "Statement code evidence and CFG/CDG/DDG relations",
        visual_rows,
        edges,
        output,
    )
    return "\n".join(lines), id_to_candidate


def statement_prompt(problem: str, cards: str, identifiers: list[str]) -> str:
    return f"""Infer statement-level fault responsibility from an unordered pool.

Issue:
{compact_issue(problem, 2200)}

Evidence cards:
{cards}

The image contains the code statements and their CFG, CDG, and DDG
connections. Prefer the statement that creates the wrong value, exception,
branch decision, or missing state change over a line that merely observes or
forwards the symptom.

Select and score only the 10-25 strongest candidates. Omit low-evidence
candidates to keep the response compact.

Return compact JSON only:
{{"statements":[["S01",fault_expression0to4,causal_support0to4,
context_support0to4,contradiction0to4,confidence0to1]],
"preferences":[["S01","S02",0to1]]}}
Allowed IDs: {",".join(identifiers)}
"""


def usage_totals(usages: list[dict]) -> dict:
    result = {
        "input_tokens": 0,
        "output_tokens": 0,
        "reasoning_tokens": 0,
        "total_tokens": 0,
    }
    for usage in usages:
        result["input_tokens"] += int(
            usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0
        )
        result["output_tokens"] += int(
            usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0
        )
        details = usage.get("completion_tokens_details", {}) or {}
        result["reasoning_tokens"] += int(
            details.get("reasoning_tokens", 0) or 0
        )
        result["total_tokens"] += int(usage.get("total_tokens", 0) or 0)
    return result


def hit_at(order: list[str], gold: set[str], cutoff: int) -> int:
    return int(bool(set(order[:cutoff]) & gold))


def statement_is_gold(
    candidate: StatementCandidate,
    changed: dict[str, set[int]],
) -> bool:
    lines = changed.get(candidate.file, set())
    return any(candidate.start <= line <= candidate.end for line in lines)


def write_level_csv(
    path: Path,
    rows: list[dict],
) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def process_instance(
    row: pd.Series,
    graph_cache: Path,
    repository_cache: Path,
    output_dir: Path,
    client: OpenAI | None,
    model: str,
    offline_only: bool,
    resume: bool,
    file_only: bool = False,
) -> dict:
    result_path = output_dir / "result.json"
    if resume and result_path.exists():
        return json.loads(result_path.read_text(encoding="utf-8"))
    output_dir.mkdir(parents=True, exist_ok=True)
    instance_id = str(row["instance_id"])
    problem = str(row["problem_statement"])
    bundle = load_bundle(graph_cache / f"{instance_id}.pkl.gz")
    statement_features = build_statement_features(
        bundle, InterproceduralAnalyzer(bundle, problem)
    )
    changed_lines = patch_changed_old_lines(str(row["patch"]))
    gold_methods = gold_labels(bundle, str(row["patch"]))
    gold_files = set(changed_lines)
    repository = repository_cache / str(row["repo"]).replace("/", "__")

    file_retrieval = build_multisource_file_retrieval(
        bundle,
        problem,
        statement_features,
        FILE_POOL_SIZE,
        repository=repository,
        commit=str(row["base_commit"]),
    )
    baseline_file_pool = list(file_retrieval.pool)
    preliminary_file_pool = baseline_file_pool[:16]
    file_retrieval.pool = preliminary_file_pool
    route_image = output_dir / "file_route_relations.png"
    route_cards, route_ids = file_cards_and_visual(
        instance_id,
        bundle,
        file_retrieval,
        route_image,
        route_only=True,
    )
    route_model_prompt = file_route_prompt(
        problem, route_cards, list(route_ids)
    )
    (output_dir / "file_route_cards.txt").write_text(
        route_cards, encoding="utf-8"
    )
    (output_dir / "file_route_prompt.txt").write_text(
        route_model_prompt, encoding="utf-8"
    )
    routes, route_usage = load_or_call_file_router(
        client,
        model,
        route_model_prompt,
        route_image,
        set(route_ids),
        output_dir,
        offline_only,
        resume,
    )
    file_retrieval.pool, expansion_log = expand_file_pool(
        bundle,
        preliminary_file_pool,
        baseline_file_pool,
        route_ids,
        routes,
        file_retrieval.static_scores,
        FILE_POOL_SIZE,
    )
    (output_dir / "file_expansions.json").write_text(
        json.dumps({
            "requested_routes": routes,
            "expansions": expansion_log,
        }, indent=2),
        encoding="utf-8",
    )
    (output_dir / "file_retrieval.json").write_text(
        json.dumps(file_retrieval.serializable(), indent=2),
        encoding="utf-8",
    )
    file_image = output_dir / "file_relations.png"
    file_cards, file_ids = file_cards_and_visual(
        instance_id, bundle, file_retrieval, file_image
    )
    file_model_prompt = file_prompt(problem, file_cards, list(file_ids))
    (output_dir / "file_cards.txt").write_text(file_cards, encoding="utf-8")
    (output_dir / "file_prompt.txt").write_text(file_model_prompt, encoding="utf-8")
    file_factors, file_usage = load_or_call(
        client,
        model,
        file_model_prompt,
        file_image,
        "files",
        set(file_ids),
        output_dir,
        "file",
        offline_only,
        resume,
    )
    file_to_id = {value: identifier for identifier, value in file_ids.items()}
    file_adjacency = {
        file_to_id[source]: [
            (file_to_id[target], relation, weight)
            for target, relation, weight in values
            if target in file_to_id
        ]
        for source, values in complete_file_graph(bundle).items()
        if source in file_to_id
    }
    file_ranked = rank_joint(
        list(file_ids),
        {
            file_to_id[name]: file_retrieval.static_scores[name]
            for name in file_retrieval.pool
        },
        file_factors,
        file_adjacency,
        "file",
    )
    file_order = [file_ids[identifier] for identifier in file_ranked.order]
    file_probabilities = {
        file_ids[identifier]: value
        for identifier, value in file_ranked.probabilities.items()
    }

    file_rows = [
        {
            "rank": rank,
            "file": file_name,
            "score": file_ranked.scores[file_to_id[file_name]],
            "probability": file_probabilities[file_name],
            "is_gold": int(file_name in gold_files),
        }
        for rank, file_name in enumerate(file_order, start=1)
    ]
    write_level_csv(output_dir / "files.csv", file_rows)
    if file_only:
        usage = usage_totals([route_usage, file_usage])
        result = {
            "version": f"{VERSION}-file-only",
            "instance_id": instance_id,
            "offline_only": offline_only,
            "file_pool_size": len(file_retrieval.pool),
            "gold_files": sorted(gold_files),
            "file_order": file_order,
            "file_metrics": {
                f"top{k}": hit_at(file_order, gold_files, k)
                for k in (1, 3, 5, 10, 20)
            },
            **usage,
        }
        result_path.write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        return result

    method_retrieval = build_method_retrieval(
        bundle,
        problem,
        statement_features,
        file_probabilities,
        METHOD_POOL_SIZE,
    )
    (output_dir / "method_retrieval.json").write_text(
        json.dumps(method_retrieval.serializable(bundle), indent=2),
        encoding="utf-8",
    )
    method_image = output_dir / "method_relations.png"
    method_cards, method_ids = method_cards_and_visual(
        instance_id, bundle, method_retrieval, method_image
    )
    method_model_prompt = method_prompt(
        problem, method_cards, list(method_ids)
    )
    (output_dir / "method_cards.txt").write_text(method_cards, encoding="utf-8")
    (output_dir / "method_prompt.txt").write_text(method_model_prompt, encoding="utf-8")
    method_factors, method_usage = load_or_call(
        client,
        model,
        method_model_prompt,
        method_image,
        "methods",
        set(method_ids),
        output_dir,
        "method",
        offline_only,
        resume,
    )
    index_to_id = {
        index: identifier for identifier, index in method_ids.items()
    }
    method_adjacency_raw = method_relation_graph(
        bundle, set(method_retrieval.pool)
    )
    method_adjacency = {
        index_to_id[source]: [
            (index_to_id[target], relation, weight)
            for target, relation, weight in values
            if target in index_to_id
        ]
        for source, values in method_adjacency_raw.items()
        if source in index_to_id
    }
    method_ranked = rank_joint(
        list(method_ids),
        {
            index_to_id[index]: method_retrieval.static_scores[index]
            for index in method_retrieval.pool
        },
        method_factors,
        method_adjacency,
        "method",
    )
    ranked_pool = [method_ids[identifier] for identifier in method_ranked.order]
    remaining = [
        index for index in range(len(bundle.methods)) if index not in set(ranked_pool)
    ]
    remaining.sort(
        key=lambda index: (
            -method_retrieval.static_scores[index],
            bundle.methods[index].file,
            bundle.methods[index].start,
        )
    )
    method_order = [*ranked_pool, *remaining]
    pool_probability = {
        method_ids[identifier]: value
        for identifier, value in method_ranked.probabilities.items()
    }
    residual = 0.01 / max(1, len(remaining))
    method_probabilities = {
        index: pool_probability.get(index, residual)
        for index in range(len(bundle.methods))
    }

    statement_retrieval = build_statement_retrieval(
        bundle,
        problem,
        method_order,
        method_probabilities,
        STATEMENT_POOL_SIZE,
    )
    (output_dir / "statement_retrieval.json").write_text(
        json.dumps(statement_retrieval.serializable(), indent=2),
        encoding="utf-8",
    )
    statement_usage: dict = {}
    statement_order: list[StatementCandidate] = []
    statement_scores: dict[str, float] = {}
    if statement_retrieval.pool:
        statement_image = output_dir / "statement_relations.png"
        statement_cards, statement_ids = statement_cards_and_visual(
            instance_id, bundle, statement_retrieval, statement_image
        )
        statement_model_prompt = statement_prompt(
            problem, statement_cards, list(statement_ids)
        )
        (output_dir / "statement_cards.txt").write_text(
            statement_cards, encoding="utf-8"
        )
        (output_dir / "statement_prompt.txt").write_text(
            statement_model_prompt, encoding="utf-8"
        )
        statement_factors, statement_usage = load_or_call(
            client,
            model,
            statement_model_prompt,
            statement_image,
            "statements",
            set(statement_ids),
            output_dir,
            "statement",
            offline_only,
            resume,
        )
        statement_key_to_id = {
            candidate.key: identifier
            for identifier, candidate in statement_ids.items()
        }
        statement_adjacency = {
            statement_key_to_id[source]: [
                (statement_key_to_id[target], relation, weight)
                for target, relation, weight in values
                if target in statement_key_to_id
            ]
            for source, values in statement_retrieval.adjacency.items()
            if source in statement_key_to_id
        }
        statement_ranked = rank_joint(
            list(statement_ids),
            {
                statement_key_to_id[key]: value
                for key, value in statement_retrieval.static_scores.items()
            },
            statement_factors,
            statement_adjacency,
            "statement",
        )
        statement_order = [
            statement_ids[identifier] for identifier in statement_ranked.order
        ]
        statement_scores = {
            statement_ids[identifier].key: value
            for identifier, value in statement_ranked.scores.items()
        }

    method_rows = [
        {
            "rank": rank,
            "method": bundle.methods[index].label,
            "file": bundle.methods[index].file,
            "start": bundle.methods[index].start,
            "end": bundle.methods[index].end,
            "score": (
                method_ranked.scores[index_to_id[index]]
                if index in index_to_id
                else method_retrieval.static_scores[index]
            ),
            "is_gold": int(bundle.methods[index].label in gold_methods),
        }
        for rank, index in enumerate(method_order[:100], start=1)
    ]
    statement_rows = [
        {
            "rank": rank,
            "file": candidate.file,
            "method": bundle.methods[candidate.method_index].label,
            "start": candidate.start,
            "end": candidate.end,
            "kind": candidate.kind,
            "code": candidate.text,
            "score": statement_scores.get(candidate.key, 0.0),
            "is_gold": int(statement_is_gold(candidate, changed_lines)),
        }
        for rank, candidate in enumerate(statement_order, start=1)
    ]
    write_level_csv(output_dir / "methods.csv", method_rows)
    write_level_csv(output_dir / "statements.csv", statement_rows)

    method_labels = [bundle.methods[index].label for index in method_order]
    gold_statement_keys = {
        candidate.key
        for candidate in statement_retrieval.pool
        if statement_is_gold(candidate, changed_lines)
    }
    usage = usage_totals([
        route_usage,
        file_usage,
        method_usage,
        statement_usage,
    ])
    result = {
        "version": VERSION,
        "instance_id": instance_id,
        "offline_only": offline_only,
        "file_pool_size": len(file_retrieval.pool),
        "method_pool_size": len(method_retrieval.pool),
        "statement_pool_size": len(statement_retrieval.pool),
        "gold_files": sorted(gold_files),
        "gold_methods": sorted(gold_methods),
        "file_order": file_order,
        "method_order": method_labels[:100],
        "statement_order": [
            {
                "file": candidate.file,
                "method": bundle.methods[candidate.method_index].label,
                "start": candidate.start,
                "end": candidate.end,
            }
            for candidate in statement_order
        ],
        "file_metrics": {
            f"top{k}": hit_at(file_order, gold_files, k)
            for k in (1, 3, 5, 10, 20)
        },
        "method_metrics": {
            f"top{k}": hit_at(method_labels, gold_methods, k)
            for k in (1, 3, 5, 10, 20, 50, 100)
        },
        "statement_metrics": {
            f"top{k}": int(
                any(
                    statement_is_gold(candidate, changed_lines)
                    for candidate in statement_order[:k]
                )
            )
            for k in (1, 3, 5, 10, 20)
        },
        "statement_gold_in_pool": len(gold_statement_keys),
        **usage,
    }
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def summarize(records: list[dict]) -> dict:
    summary = {
        "version": VERSION,
        "instances": len(records),
        "file": {
            f"top{k}": sum(record["file_metrics"][f"top{k}"] for record in records)
            for k in (1, 3, 5, 10, 20)
        },
        "average_tokens": {
            name: sum(record[name] for record in records) / max(1, len(records))
            for name in (
                "input_tokens",
                "output_tokens",
                "reasoning_tokens",
                "total_tokens",
            )
        },
    }
    if records and all("method_metrics" in record for record in records):
        summary["method"] = {
            f"top{k}": sum(
                record["method_metrics"][f"top{k}"] for record in records
            )
            for k in (1, 3, 5, 10, 20, 50, 100)
        }
        summary["statement"] = {
            f"top{k}": sum(
                record["statement_metrics"][f"top{k}"] for record in records
            )
            for k in (1, 3, 5, 10, 20)
        }
    return summary


def write_summary(records: list[dict], output_dir: Path) -> None:
    (output_dir / "summary.json").write_text(
        json.dumps(summarize(records), indent=2), encoding="utf-8"
    )
    with (output_dir / "records.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="SWE-bench/SWE-bench_Lite")
    parser.add_argument("--split", default="test")
    parser.add_argument(
        "--dataset-cache", type=Path, default=Path(".cache/frugalloc/datasets")
    )
    parser.add_argument(
        "--graph-cache", type=Path, default=Path(".cache/frugalloc/graphs")
    )
    parser.add_argument(
        "--repository-cache", type=Path, default=Path(".cache/frugalloc/repos")
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--instances-file", type=Path)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--api-base-url")
    parser.add_argument("--offline-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--file-only", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    api_key = os.getenv("OPENAI_API_KEY")
    api_base = (
        args.api_base_url
        or os.getenv("OPENAI_API_BASE")
        or os.getenv("OPENAI_BASE_URL")
    )
    if not args.offline_only and (not api_key or not api_base):
        raise RuntimeError("OPENAI_API_KEY and API base URL are required")
    client = (
        None
        if args.offline_only
        else OpenAI(
            api_key=api_key,
            base_url=api_base,
            timeout=240.0,
            max_retries=0,
            http_client=httpx.Client(
                timeout=240.0,
                trust_env=False,
            ),
        )
    )
    frame = dataset_frame(args.dataset, args.split, args.dataset_cache)
    if args.instances_file:
        wanted = [
            value.strip().lstrip("\ufeff")
            for value in args.instances_file.read_text(
                encoding="utf-8"
            ).splitlines()
            if value.strip()
        ]
        positions = {value: position for position, value in enumerate(wanted)}
        frame = frame[frame["instance_id"].isin(positions)].copy()
        frame["_position"] = frame["instance_id"].map(positions)
        frame = frame.sort_values("_position")
    if args.limit:
        frame = frame.head(args.limit)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    failures: list[dict] = []
    for position, (_, row) in enumerate(frame.iterrows(), start=1):
        instance_id = str(row["instance_id"])
        print(f"[{position}/{len(frame)}] {instance_id}", flush=True)
        try:
            record = process_instance(
                row,
                args.graph_cache,
                args.repository_cache,
                args.output_dir / instance_id,
                client,
                args.model,
                args.offline_only,
                args.resume,
                args.file_only,
            )
            records.append(record)
            write_summary(records, args.output_dir)
            levels = f"  F20={record['file_metrics']['top20']}"
            if "method_metrics" in record:
                levels += (
                    f" M20={record['method_metrics']['top20']}"
                    f" S20={record['statement_metrics']['top20']}"
                )
            print(
                f"{levels} tokens={record['total_tokens']}",
                flush=True,
            )
        except Exception as exc:
            failure = {
                "instance_id": instance_id,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
            failures.append(failure)
            directory = args.output_dir / instance_id
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "error.txt").write_text(
                failure["traceback"], encoding="utf-8"
            )
            print(f"  FAILED: {failure['error']}", flush=True)
    write_summary(records, args.output_dir)
    (args.output_dir / "failures.json").write_text(
        json.dumps(failures, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "completed": len(records),
        "failures": len(failures),
        "summary": summarize(records),
    }, indent=2))
    return 0 if records else 1


if __name__ == "__main__":
    raise SystemExit(main())
