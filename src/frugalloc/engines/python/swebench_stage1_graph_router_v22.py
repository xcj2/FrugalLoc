#!/usr/bin/env python3
"""V22: low-token model routing inside the V16 static graph pipeline.

V16 builds the file, statement, and repository-graph evidence. The model sees
only compact role cards and selects graph traversal actions. Traversal and
final ranking are deterministic and remain grounded in the static graph.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
import traceback
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from openai import OpenAI

from swebench_program_graph_v11 import GraphBundle, load_bundle
from swebench_stage1_file_relation_v9 import split_name
from swebench_stage1_hierarchical_v15 import (
    RANK_CUTOFFS,
    V13R_REFERENCE,
    build_hierarchy_features,
    hit_metrics,
)
from swebench_stage1_integrated_llm_v20 import compact_issue, usage_metrics
from swebench_stage1_interproc_v13a import InterproceduralAnalyzer
from swebench_stage1_program_graph_v11 import gold_labels
from swebench_stage1_recall_v13r import (
    build_features,
    exact_issue_scores,
    method_symbol_index,
    recall_order,
)
from swebench_stage1_statement_v16 import (
    CONFIGS,
    StatementFeatures,
    build_statement_features,
    rank_statement_methods,
)
from swebench_static_stage1 import dataset_frame, split_identifier


VERSION = "swebench-stage1-graph-router-v22"
MODEL = "qwen3.7-plus"
LOCKED_V16 = next(config for config in CONFIGS if config.name == "v16_promote08")
RELATIONS = (
    "callers",
    "callees",
    "data_producers",
    "data_consumers",
    "overrides",
    "same_class",
)
RELATION_WEIGHT = {
    "callers": 0.88,
    "callees": 1.00,
    "data_producers": 1.00,
    "data_consumers": 0.92,
    "overrides": 0.82,
    "same_class": 0.20,
}


@dataclass(frozen=True)
class RouterConfig:
    name: str
    weight: float


ROUTER_CONFIGS = (
    RouterConfig("v22_route_w003", 0.03),
    RouterConfig("v22_route_w006", 0.06),
    RouterConfig("v22_route_w010", 0.10),
)


@dataclass(frozen=True)
class RouteStep:
    anchor_id: str
    relation: str
    hops: int
    confidence: float


@dataclass(frozen=True)
class RouteDecision:
    failure_mode: str
    steps: tuple[RouteStep, ...]
    confidence: float


def unique_method_order(bundle: GraphBundle, order: list[int]) -> list[int]:
    seen: set[str] = set()
    unique: list[int] = []
    duplicates: list[int] = []
    for index in order:
        label = bundle.methods[index].label
        if label in seen:
            duplicates.append(index)
        else:
            seen.add(label)
            unique.append(index)
    return [*unique, *duplicates]


def build_method_adjacency(
    bundle: GraphBundle,
) -> dict[str, list[set[int]]]:
    method_count = len(bundle.methods)
    adjacency = {
        relation: [set() for _ in range(method_count)]
        for relation in RELATIONS
    }
    graph = bundle.repository_graph

    for source, target in graph.edges.get("calls", ()):
        if source < method_count and target < method_count:
            adjacency["callees"][source].add(target)
            adjacency["callers"][target].add(source)
    for source, target in graph.edges.get("overrides", ()):
        if source < method_count and target < method_count:
            adjacency["overrides"][source].add(target)
            adjacency["overrides"][target].add(source)

    readers: dict[int, set[int]] = defaultdict(set)
    writers: dict[int, set[int]] = defaultdict(set)
    for source, target in graph.edges.get("reads_field", ()):
        if source < method_count:
            readers[target].add(source)
    for source, target in graph.edges.get("writes_field", ()):
        if source < method_count:
            writers[target].add(source)
    for field_node in readers.keys() | writers.keys():
        for reader in readers[field_node]:
            adjacency["data_producers"][reader].update(writers[field_node])
        for writer in writers[field_node]:
            adjacency["data_consumers"][writer].update(readers[field_node])

    for _, targets in _group_containment_edges(
        graph.edges.get("class_contains_method", ()), method_count
    ).items():
        if len(targets) > 40:
            continue
        for source in targets:
            adjacency["same_class"][source].update(
                target for target in targets if target != source
            )
    return adjacency


def _group_containment_edges(
    edges: list[tuple[int, int]] | tuple[tuple[int, int], ...],
    method_count: int,
) -> dict[int, set[int]]:
    groups: dict[int, set[int]] = defaultdict(set)
    for container, method in edges:
        if method < method_count:
            groups[container].add(method)
    return groups


def infer_role(label: str) -> str:
    tokens = set(split_identifier(label))
    lowered = label.lower()
    rules = (
        ("parser", {"parse", "decode", "load", "read", "deserialize"}),
        ("validator", {"validate", "check", "assert", "verify", "ensure"}),
        ("transformer", {"convert", "transform", "normalize", "build", "make"}),
        ("selector", {"select", "filter", "find", "get", "lookup", "resolve"}),
        ("state_writer", {"set", "save", "update", "add", "remove", "delete"}),
        ("formatter", {"format", "render", "display", "serialize", "dump"}),
        ("executor", {"run", "execute", "apply", "process", "handle"}),
        ("predicate", {"is", "has", "can", "should", "compare", "match"}),
    )
    for role, vocabulary in rules:
        if tokens & vocabulary or any(word in lowered for word in vocabulary):
            return role
    return "other"


def select_anchor_indices(
    bundle: GraphBundle,
    static_order: list[int],
    file_order: list[str],
    adjacency: dict[str, list[set[int]]],
    limit: int = 10,
) -> list[int]:
    selected: list[int] = []
    selected_set: set[int] = set()

    def add(index: int) -> None:
        if index not in selected_set and len(selected) < limit:
            selected.append(index)
            selected_set.add(index)

    for index in static_order[:5]:
        add(index)
    for file_name in file_order[:10]:
        match = next(
            (
                index for index in static_order[:60]
                if bundle.methods[index].file == file_name
            ),
            None,
        )
        if match is not None:
            add(match)
    roles: set[str] = {infer_role(bundle.methods[index].label) for index in selected}
    for index in static_order[:60]:
        role = infer_role(bundle.methods[index].label)
        connected = any(adjacency[name][index] for name in RELATIONS)
        if role not in roles or connected:
            add(index)
            roles.add(role)
        if len(selected) >= limit:
            break
    for index in static_order:
        add(index)
        if len(selected) >= limit:
            break
    return selected


def _local_graph_map(bundle: GraphBundle) -> dict[int, object]:
    return {graph.method_index: graph for graph in bundle.local_graphs}


def _top_variables(graph: object | None, attribute: str) -> str:
    if graph is None:
        return "-"
    values: Counter[str] = Counter()
    for names in getattr(graph, attribute).values():
        for name in names:
            short = name.rsplit(".", 1)[-1]
            if len(short) >= 2 and short not in {"self", "cls"}:
                values[short] += 1
    return ",".join(value for value, _ in values.most_common(3)) or "-"


def _compact_statement(value: str, limit: int = 60) -> str:
    value = re.sub(r"\s+", " ", value).strip()
    return value[:limit].rstrip()


def quantize(value: float) -> str:
    if value >= 0.72:
        return "H"
    if value >= 0.34:
        return "M"
    return "L"


def build_role_cards(
    bundle: GraphBundle,
    indices: list[int],
    features: StatementFeatures,
    adjacency: dict[str, list[set[int]]],
) -> tuple[str, dict[str, int]]:
    local_graphs = _local_graph_map(bundle)
    ordered = sorted(indices, key=lambda index: bundle.methods[index].label)
    card_map = {
        f"M{position:02d}": index
        for position, index in enumerate(ordered, start=1)
    }
    lines: list[str] = []
    for card_id, index in card_map.items():
        method = bundle.methods[index]
        graph = local_graphs.get(index)
        compact_label = re.sub(r"\([^()]*\)$", "()", method.label)
        links = ",".join(
            relation
            for relation in RELATIONS
            if adjacency[relation][index]
        ) or "-"
        lines.append(
            f"{card_id}|{compact_label[:125]}|r={infer_role(method.label)}"
            f"|d={_top_variables(graph, 'definitions')}"
            f"|u={_top_variables(graph, 'uses')}"
            f"|s={_compact_statement(features.best_statement[index]) or '-'}"
            f"|e={quantize(features.direct[index])}"
            f"{quantize(features.graph_path_score[index])}"
            f"|g={links}"
        )
    return "\n".join(lines), card_map


def build_router_prompt(problem: str, cards: str) -> str:
    return f"""Route a static repository-graph search for method-level bug localization.

Issue:
{compact_issue(problem, max_chars=1000)}

Candidate role cards (IDs are opaque and are not ranks):
{cards}

Choose at most 3 useful graph traversals. Start from cards that represent the
reported symptom or its likely producer, then choose the relation most likely
to reach the faulty implementation. Use only listed card IDs and relation
names. Do not rank methods and do not request source code.
"""


def router_tool(card_ids: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": "route_repository_graph",
            "description": (
                "Select a compact set of grounded graph traversals. "
                "Each step starts at one supplied role-card ID."
            ),
            "parameters": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "failure_mode": {
                        "type": "string",
                        "enum": [
                            "exception", "wrong_value", "missing_state",
                            "wrong_branch", "type_shape", "other",
                        ],
                    },
                    "steps": {
                        "type": "array",
                        "maxItems": 3,
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "anchor_id": {
                                    "type": "string",
                                    "enum": card_ids,
                                },
                                "relation": {
                                    "type": "string",
                                    "enum": list(RELATIONS),
                                },
                                "hops": {
                                    "type": "integer",
                                    "enum": [1, 2],
                                },
                                "confidence": {
                                    "type": "number",
                                    "minimum": 0,
                                    "maximum": 1,
                                },
                            },
                            "required": [
                                "anchor_id", "relation", "hops", "confidence",
                            ],
                        },
                    },
                    "confidence": {
                        "type": "number",
                        "minimum": 0,
                        "maximum": 1,
                    },
                },
                "required": ["failure_mode", "steps", "confidence"],
            },
        },
    }


def parse_route(payload: dict, card_ids: set[str]) -> RouteDecision:
    allowed_modes = {
        "exception", "wrong_value", "missing_state",
        "wrong_branch", "type_shape", "other",
    }
    mode = str(payload.get("failure_mode", "other"))
    if mode not in allowed_modes:
        mode = "other"
    steps: list[RouteStep] = []
    seen: set[tuple[str, str, int]] = set()
    for item in payload.get("steps", [])[:3]:
        if not isinstance(item, dict):
            continue
        anchor = str(item.get("anchor_id", ""))
        relation = str(item.get("relation", ""))
        hops = int(item.get("hops", 1))
        confidence = min(1.0, max(0.0, float(item.get("confidence", 0.5))))
        key = (anchor, relation, hops)
        if (
            anchor not in card_ids
            or relation not in RELATIONS
            or hops not in {1, 2}
            or key in seen
        ):
            continue
        seen.add(key)
        steps.append(RouteStep(anchor, relation, hops, confidence))
    return RouteDecision(
        failure_mode=mode,
        steps=tuple(steps),
        confidence=min(1.0, max(0.0, float(payload.get("confidence", 0.5)))),
    )


def _first_json_object(text: str) -> dict:
    decoder = json.JSONDecoder()
    for position, character in enumerate(text):
        if character != "{":
            continue
        try:
            payload, _ = decoder.raw_decode(text[position:])
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            return payload
    raise ValueError("Model returned no complete JSON object")


def call_router_json(
    client: OpenAI,
    model: str,
    prompt: str,
    card_ids: list[str],
) -> tuple[RouteDecision, dict, str]:
    compact_schema = (
        '{"failure_mode":"exception|wrong_value|missing_state|wrong_branch|'
        'type_shape|other","steps":[{"anchor_id":"M??","relation":"callers|'
        'callees|data_producers|data_consumers|overrides|same_class",'
        '"hops":1,"confidence":0.0}],"confidence":0.0}'
    )
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "Return exactly one compact JSON object as the first "
                    "output. No analysis, markdown, or prose."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"{prompt}\nAllowed IDs: {','.join(card_ids)}\n"
                    f"Exact shape: {compact_schema}"
                ),
            },
        ],
        temperature=0,
        max_completion_tokens=192,
    )
    text = response.choices[0].message.content or ""
    decision = parse_route(_first_json_object(text), set(card_ids))
    if not decision.steps:
        raise ValueError("JSON response contained no valid routing steps")
    usage = response.usage.model_dump() if response.usage else {}
    return decision, usage, text


def call_router(
    client: OpenAI,
    model: str,
    prompt: str,
    card_ids: list[str],
    attempts: int = 2,
) -> tuple[RouteDecision, dict, str]:
    tool = router_tool(card_ids)
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Use the required routing function immediately. "
                            "Do not emit analysis or prose."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                tools=[tool],
                parallel_tool_calls=False,
                temperature=0,
                max_completion_tokens=192,
                extra_body={"enable_thinking": False, "thinking_budget": 0},
            )
            message = response.choices[0].message
            if not message.tool_calls:
                raise ValueError("Model returned no routing tool call")
            arguments = message.tool_calls[0].function.arguments
            payload = json.loads(arguments)
            decision = parse_route(payload, set(card_ids))
            if not decision.steps:
                raise ValueError("Routing tool call contained no valid steps")
            usage = response.usage.model_dump() if response.usage else {}
            return decision, usage, arguments
        except Exception as exc:
            last_error = exc
            message = str(exc)
            if (
                "capability_not_supported" in message
                or "does not support" in message.lower()
                or "不支持" in message
            ):
                return call_router_json(client, model, prompt, card_ids)
            if attempt < attempts:
                time.sleep(3 * attempt)
    raise RuntimeError(str(last_error))


def route_support_scores(
    bundle: GraphBundle,
    decision: RouteDecision,
    card_map: dict[str, int],
    adjacency: dict[str, list[set[int]]],
    features: StatementFeatures,
    static_order: list[int],
) -> tuple[list[float], list[dict]]:
    support = [0.0] * len(bundle.methods)
    anchor_indices = {
        card_map[step.anchor_id] for step in decision.steps
    }
    static_rank = {
        index: rank for rank, index in enumerate(static_order, start=1)
    }
    traces: list[dict] = []
    for step in decision.steps:
        anchor = card_map[step.anchor_id]
        step_confidence = math.sqrt(step.confidence * decision.confidence)
        frontier = {anchor}
        visited = {anchor}
        reached: list[int] = []
        for hop in range(1, step.hops + 1):
            next_frontier: set[int] = set()
            for source in frontier:
                next_frontier.update(adjacency[step.relation][source])
            next_frontier -= visited
            ranked_frontier = sorted(
                next_frontier,
                key=lambda index: (
                    -features.method_score[index],
                    static_rank[index],
                    bundle.methods[index].label,
                ),
            )[:16]
            frontier = set(ranked_frontier)
            visited.update(frontier)
            for target in ranked_frontier:
                if target in anchor_indices:
                    continue
                grounding = (
                    0.25
                    + 0.45 * features.method_score[target]
                    + 0.30 * features.local_score[target]
                )
                value = (
                    step_confidence
                    * RELATION_WEIGHT[step.relation]
                    * (0.76 ** (hop - 1))
                    * grounding
                )
                support[target] = 1.0 - (1.0 - support[target]) * (1.0 - value)
                reached.append(target)
        traces.append({
            "anchor_id": step.anchor_id,
            "anchor_method": bundle.methods[anchor].label,
            "relation": step.relation,
            "hops": step.hops,
            "confidence": step.confidence,
            "reached_methods": [
                bundle.methods[index].label for index in dict.fromkeys(reached)
            ],
            "reached_v16_ranks": [
                static_rank[index] for index in dict.fromkeys(reached)
            ],
        })
    return support, traces


def routed_order(
    bundle: GraphBundle,
    static_order: list[int],
    static_scores: list[float],
    support: list[float],
    config: RouterConfig,
) -> tuple[list[int], list[float]]:
    static_rank = {
        index: rank for rank, index in enumerate(static_order, start=1)
    }
    route_order = sorted(
        (index for index, value in enumerate(support) if value > 0),
        key=lambda index: (
            -support[index],
            static_rank[index],
            bundle.methods[index].label,
        ),
    )
    route_rank = {
        index: rank for rank, index in enumerate(route_order, start=1)
    }
    scores = [
        static_scores[index]
        + (
            config.weight * support[index] / (10.0 + route_rank[index])
            if index in route_rank else 0.0
        )
        for index in range(len(bundle.methods))
    ]
    order = sorted(
        range(len(bundle.methods)),
        key=lambda index: (
            -scores[index],
            static_rank[index],
            bundle.methods[index].label,
        ),
    )
    return unique_method_order(bundle, order), scores


def process_row(
    row: pd.Series,
    graph_cache: Path,
    client: OpenAI,
    model: str,
    instance_dir: Path,
    route_cache_dir: Path | None,
    resume: bool,
) -> dict:
    result_path = instance_dir / "result.json"
    if resume and result_path.exists():
        return json.loads(result_path.read_text(encoding="utf-8"))
    instance_dir.mkdir(parents=True, exist_ok=True)

    instance_id = str(row["instance_id"])
    problem = str(row["problem_statement"])
    bundle = load_bundle(graph_cache / f"{instance_id}.pkl.gz")
    gold = gold_labels(bundle, str(row["patch"]))
    analyzer = InterproceduralAnalyzer(bundle, problem)
    exact = exact_issue_scores(analyzer)
    symbols, frequency = method_symbol_index(analyzer)
    reference_features = build_features(
        analyzer, V13R_REFERENCE, exact, symbols, frequency
    )
    reference_order, _ = recall_order(
        bundle, reference_features, V13R_REFERENCE
    )
    hierarchy = build_hierarchy_features(
        bundle, analyzer, exact, reference_features.causal
    )
    features = build_statement_features(bundle, analyzer)
    static_order, static_scores = rank_statement_methods(
        bundle,
        hierarchy.file_order,
        reference_order,
        features,
        LOCKED_V16,
    )

    adjacency = build_method_adjacency(bundle)
    anchors = select_anchor_indices(
        bundle, static_order, hierarchy.file_order, adjacency
    )
    cards, card_map = build_role_cards(bundle, anchors, features, adjacency)
    prompt = build_router_prompt(problem, cards)
    (instance_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
    (instance_dir / "cards.txt").write_text(cards, encoding="utf-8")

    route_path = instance_dir / "route.json"
    usage_path = instance_dir / "usage.json"
    raw_path = instance_dir / "tool_arguments.json"
    if route_cache_dir is not None:
        cache = route_cache_dir / instance_id
        cached_route = cache / "route.json"
        cached_usage = cache / "usage.json"
        cached_raw = cache / "tool_arguments.json"
        decision = parse_route(
            json.loads(cached_route.read_text(encoding="utf-8")),
            set(card_map),
        )
        usage = json.loads(cached_usage.read_text(encoding="utf-8"))
        raw_arguments = (
            cached_raw.read_text(encoding="utf-8")
            if cached_raw.exists() else cached_route.read_text(encoding="utf-8")
        )
        route_path.write_text(
            cached_route.read_text(encoding="utf-8"), encoding="utf-8"
        )
        usage_path.write_text(
            json.dumps(usage, indent=2), encoding="utf-8"
        )
        raw_path.write_text(raw_arguments, encoding="utf-8")
    elif resume and route_path.exists() and usage_path.exists():
        decision = parse_route(
            json.loads(route_path.read_text(encoding="utf-8")),
            set(card_map),
        )
        usage = json.loads(usage_path.read_text(encoding="utf-8"))
        raw_arguments = raw_path.read_text(encoding="utf-8")
    else:
        decision, usage, raw_arguments = call_router(
            client, model, prompt, list(card_map)
        )
        route_payload = {
            "failure_mode": decision.failure_mode,
            "steps": [
                {
                    "anchor_id": step.anchor_id,
                    "relation": step.relation,
                    "hops": step.hops,
                    "confidence": step.confidence,
                }
                for step in decision.steps
            ],
            "confidence": decision.confidence,
        }
        route_path.write_text(
            json.dumps(route_payload, indent=2), encoding="utf-8"
        )
        usage_path.write_text(json.dumps(usage, indent=2), encoding="utf-8")
        raw_path.write_text(raw_arguments, encoding="utf-8")

    support, traces = route_support_scores(
        bundle, decision, card_map, adjacency, features, static_order
    )
    static_positions = {
        index: rank for rank, index in enumerate(static_order, start=1)
    }
    configs: dict[str, dict] = {
        "v16_reference": {
            **hit_metrics(static_order, bundle, gold),
            "candidate_methods": [
                bundle.methods[index].label for index in static_order[:100]
            ],
        }
    }
    for config in ROUTER_CONFIGS:
        order, scores = routed_order(
            bundle, static_order, static_scores, support, config
        )
        configs[config.name] = {
            **hit_metrics(order, bundle, gold),
            "candidate_methods": [
                bundle.methods[index].label for index in order[:100]
            ],
            "candidate_scores": [scores[index] for index in order[:100]],
        }
    result = {
        "version": VERSION,
        "instance_id": instance_id,
        "split": split_name(instance_id),
        "gold_methods": sorted(gold),
        "configs": configs,
        "route": {
            "failure_mode": decision.failure_mode,
            "confidence": decision.confidence,
            "steps": [
                {
                    "anchor_id": step.anchor_id,
                    "anchor_method": bundle.methods[card_map[step.anchor_id]].label,
                    "relation": step.relation,
                    "hops": step.hops,
                    "confidence": step.confidence,
                }
                for step in decision.steps
            ],
        },
        "route_traces": traces,
        "route_top_methods": [
            {
                "method": bundle.methods[index].label,
                "v16_rank": static_positions[index],
                "support": support[index],
            }
            for index in sorted(
                range(len(bundle.methods)),
                key=lambda item: (-support[item], static_positions[item]),
            )[:20]
            if support[index] > 0
        ],
        "gold_route_diagnostics": [
            {
                "method": method.label,
                "v16_rank": static_positions[index],
                "route_support": support[index],
            }
            for index, method in enumerate(bundle.methods)
            if method.label in gold
        ],
        "prompt_characters": len(prompt),
        "role_cards": len(card_map),
        **usage_metrics(usage),
    }
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def summarize(records: list[dict]) -> dict:
    names = ("v16_reference", *(config.name for config in ROUTER_CONFIGS))
    methods = {
        name: {
            "instances": len(records),
            **{
                f"top{k}": sum(
                    int(record["configs"][name][f"top{k}"])
                    for record in records
                )
                for k in RANK_CUTOFFS
            },
        }
        for name in names
    }
    paired: dict[str, dict] = {}
    for config in ROUTER_CONFIGS:
        paired[config.name] = {}
        for k in RANK_CUTOFFS:
            paired[config.name][f"top{k}_gains"] = sum(
                not record["configs"]["v16_reference"][f"top{k}"]
                and record["configs"][config.name][f"top{k}"]
                for record in records
            )
            paired[config.name][f"top{k}_losses"] = sum(
                record["configs"]["v16_reference"][f"top{k}"]
                and not record["configs"][config.name][f"top{k}"]
                for record in records
            )
    token_fields = (
        "input_tokens", "output_tokens", "total_tokens", "reasoning_tokens"
    )
    tokens = {
        f"average_{field}": (
            sum(record[field] for record in records) / max(1, len(records))
        )
        for field in token_fields
    }
    tokens.update({
        f"total_{field}": sum(record[field] for record in records)
        for field in token_fields
    })
    return {
        "version": VERSION,
        "model": MODEL,
        "integration": "one structured graph-routing call inside V16",
        "instances": len(records),
        "methods": methods,
        "paired": paired,
        "tokens": tokens,
        "average_role_cards": (
            sum(record["role_cards"] for record in records)
            / max(1, len(records))
        ),
    }


def write_outputs(records: list[dict], output_dir: Path) -> None:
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
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--instances-file", type=Path)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--api-base-url")
    parser.add_argument("--route-cache-dir", type=Path)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    api_key = os.getenv("OPENAI_API_KEY")
    api_base = (
        args.api_base_url
        or os.getenv("OPENAI_API_BASE")
        or os.getenv("OPENAI_BASE_URL")
    )
    if not args.route_cache_dir and (not api_key or not api_base):
        raise RuntimeError("OPENAI_API_KEY and API base URL are required")
    client = (
        OpenAI(
            api_key=api_key, base_url=api_base, timeout=150.0, max_retries=0
        )
        if not args.route_cache_dir else None
    )

    frame = dataset_frame(args.dataset, args.split, args.dataset_cache)
    if args.instances_file:
        wanted = [
            line.strip().lstrip("\ufeff")
            for line in args.instances_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        positions = {instance_id: position for position, instance_id in enumerate(wanted)}
        frame = frame[frame["instance_id"].isin(positions)].copy()
        frame["_position"] = frame["instance_id"].map(positions)
        frame = frame.sort_values("_position")
    if args.limit > 0:
        frame = frame.head(args.limit)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    failures: list[dict] = []
    for position, (_, row) in enumerate(frame.iterrows(), start=1):
        instance_id = str(row["instance_id"])
        print(f"[{position}/{len(frame)}] {instance_id}", flush=True)
        try:
            record = process_row(
                row,
                args.graph_cache,
                client,
                args.model,
                args.output_dir / instance_id,
                args.route_cache_dir,
                args.resume,
            )
            records.append(record)
            write_outputs(records, args.output_dir)
            best = max(
                record["configs"][config.name]["top20"]
                for config in ROUTER_CONFIGS
            )
            print(
                f"  cards={record['role_cards']} "
                f"steps={len(record['route']['steps'])} "
                f"tokens={record['total_tokens']} "
                f"T20={record['configs']['v16_reference']['top20']}/{best}",
                flush=True,
            )
        except Exception as exc:
            failures.append({
                "instance_id": instance_id,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            })
            failure_dir = args.output_dir / instance_id
            failure_dir.mkdir(parents=True, exist_ok=True)
            (failure_dir / "error.txt").write_text(
                failures[-1]["traceback"], encoding="utf-8"
            )
            print(f"  FAILED: {type(exc).__name__}: {exc}", flush=True)
    write_outputs(records, args.output_dir)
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
