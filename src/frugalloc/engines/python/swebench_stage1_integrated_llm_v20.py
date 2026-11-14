#!/usr/bin/env python3
"""V20: integrate a low-token semantic query into the V16 static pipeline.

The model sees only the issue and emits a small semantic evidence packet.
That packet participates in repository recall, file ranking, statement
grounding, and graph propagation. It never sees or reranks a finished V16 list.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import traceback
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
from swebench_stage1_interproc_v13a import InterproceduralAnalyzer
from swebench_stage1_program_graph_v11 import gold_labels, normalize
from swebench_stage1_recall_v13r import (
    build_features,
    exact_issue_scores,
    method_symbol_index,
    recall_order,
)
from swebench_stage1_statement_v16 import (
    CONFIGS,
    GENERIC_QUERY,
    IssueProfile,
    StatementFeatures,
    aggregate_method_statements,
    issue_profile,
    method_disambiguation_scores,
    method_identity_scores,
    rank_statement_methods,
    repository_path_scores,
    within_file_call_scores,
    within_file_normalize,
    method_files,
    process_instance as process_v16,
)
from swebench_static_stage1 import (
    dataset_frame,
    extract_behavior_text,
    split_identifier,
)


VERSION = "swebench-stage1-integrated-llm-v20"
MODEL = "qwen3.7-plus"
LOCKED_V16 = next(config for config in CONFIGS if config.name == "v16_promote08")
JSON_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)
EVIDENCE_RE = re.compile(r"(?im)^EVIDENCE\s+(.+)$")
FALLBACK_STOP = GENERIC_QUERY | {
    "actual", "analysis", "analyze", "answer", "candidate", "cause", "caused",
    "causing", "choose", "code", "compact", "constraints", "context", "could",
    "describe", "description", "determine", "evidence", "expected", "extract",
    "first", "fix", "format", "goal", "hypothetical", "implementation", "infer",
    "involved", "issue", "likely", "line", "max", "mode", "model", "need",
    "possible", "probably",
    "process", "query", "request", "repository", "return", "select", "semantic",
    "should", "static", "symbols", "concepts", "roles", "symptom", "term",
    "terms", "these", "thinking", "this", "vocabulary", "would",
}
CODE_STOP = FALLBACK_STOP | {
    "and", "are", "for", "from", "into", "not", "the", "with", "as", "is", "or",
}


@dataclass(frozen=True)
class SemanticEvidence:
    mode: str
    symbols: tuple[str, ...]
    concepts: tuple[str, ...]
    roles: tuple[str, ...]
    parse_mode: str


@dataclass(frozen=True)
class IntegrationConfig:
    name: str
    strong_symbols: bool
    concept_weight: float
    role_weight: float
    symbol_weight: float


INTEGRATIONS = (
    IntegrationConfig("v20_soft", False, 0.45, 0.55, 0.90),
    IntegrationConfig("v20_balanced", True, 0.45, 0.55, 1.15),
)


def compact_issue(problem: str, max_chars: int = 1800) -> str:
    text = extract_behavior_text(problem).strip()
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text[:max_chars].rstrip()


def build_prompt(problem: str) -> str:
    return f"""Extract a compact semantic query for static method-level bug localization.

Issue:
{compact_issue(problem)}

Infer implementation vocabulary that may appear in the faulty source even when
the issue uses different words. Do not explain the bug and do not propose a fix.
Use at most 5 code-like symbols, 6 concepts, and 4 responsibility roles.

Your FIRST line must be exactly one compact line:
EVIDENCE mode=<exception|wrong_return|missing_state|predicate|type_shape|other>; symbols=<comma list>; concepts=<comma list>; roles=<comma list>
"""


def _field_values(value: object, limit: int) -> tuple[str, ...]:
    if isinstance(value, str):
        raw = re.split(r"[,|]", value)
    elif isinstance(value, list):
        raw = [str(item) for item in value]
    else:
        raw = []
    values: list[str] = []
    for item in raw:
        item = item.strip().strip("`'\"")
        if (
            item
            and item.lower() not in {"none", "null", "n/a"}
            and not (item.startswith("<") and item.endswith(">"))
            and item != "..."
        ):
            values.append(item)
    return tuple(dict.fromkeys(values))[:limit]


def parse_evidence(text: str, problem: str) -> SemanticEvidence:
    payload: dict[str, object] = {}
    for match in reversed(JSON_RE.findall(text)):
        try:
            candidate = json.loads(match)
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict):
            payload = candidate
            break
    if not payload:
        match = EVIDENCE_RE.search(text)
        if match:
            payload = {}
            for field in match.group(1).split(";"):
                key, separator, value = field.partition("=")
                if separator:
                    payload[key.strip().lower()] = value.strip()
    mode = str(payload.get("mode", "other")).strip().lower()
    allowed_modes = {
        "exception", "wrong_return", "missing_state", "predicate",
        "type_shape", "other",
    }
    if mode not in allowed_modes:
        mode = "other"
    symbols = _field_values(payload.get("symbols"), 5)
    concepts = _field_values(payload.get("concepts"), 6)
    roles = _field_values(payload.get("roles"), 4)
    if symbols or concepts or roles:
        return SemanticEvidence(mode, symbols, concepts, roles, "structured")

    issue_tokens = set(split_identifier(problem))
    code_fragments: list[tuple[str, set[str], int]] = []
    for position, fragment in enumerate(re.findall(r"`([^`\r\n]+)`", text)):
        if "<" in fragment or ">" in fragment:
            continue
        cleaned = fragment.strip().strip(".,;:()[]{}")
        tokens = {
            token
            for token in split_identifier(cleaned)
            if len(token) >= 2
            and (token not in CODE_STOP or token in {"values"})
        }
        if cleaned and tokens:
            code_fragments.append((cleaned, tokens, position))
    code_fragments.sort(key=lambda item: (
        -len(item[1] - issue_tokens),
        len(item[1] & issue_tokens),
        -item[2],
    ))
    symbols: list[str] = []
    code_tokens: set[str] = set()
    for fragment, tokens, _ in code_fragments:
        if fragment in symbols:
            continue
        symbols.append(fragment)
        code_tokens.update(tokens)
        if len(symbols) >= 5:
            break
    all_tokens = split_identifier(text)
    frequency: dict[str, int] = {}
    first_position: dict[str, int] = {}
    for position, token in enumerate(all_tokens):
        if len(token) < 3 or token in FALLBACK_STOP:
            continue
        frequency[token] = frequency.get(token, 0) + 1
        first_position.setdefault(token, position)
    ranked = sorted(
        frequency,
        key=lambda token: (
            -(4 if token in code_tokens else 0),
            -(2 if token not in issue_tokens else 0),
            -frequency[token],
            -first_position[token],
        ),
    )
    concepts = [
        token
        for token in ranked
        if token not in code_tokens
        and token not in issue_tokens
    ][:6]
    if not code_tokens and not concepts:
        raise ValueError("Model response produced no usable semantic evidence")
    mode = "other"
    for candidate in (
        "exception", "wrong_return", "missing_state", "predicate", "type_shape"
    ):
        if candidate in text.lower():
            mode = candidate
            break
    return SemanticEvidence(
        mode,
        tuple(symbols),
        tuple(concepts),
        (),
        "semantic_text",
    )


def thinking_control(model: str) -> dict:
    """Use DeepSeek's documented switch while preserving the legacy setting."""
    if str(model).lower().startswith("deepseek"):
        return {"thinking": {"type": "disabled"}}
    return {"enable_thinking": False, "thinking_budget": 0}


def call_model(
    client: OpenAI,
    model: str,
    prompt: str,
    attempts: int = 3,
) -> tuple[str, dict]:
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Return the requested EVIDENCE line first. "
                            "Do not put analysis before it."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0,
                max_completion_tokens=384,
                extra_body=thinking_control(model),
            )
            usage = response.usage.model_dump() if response.usage else {}
            return response.choices[0].message.content or "", usage
        except Exception as exc:
            last_error = exc
            if attempt < attempts:
                time.sleep(4 * attempt)
    raise RuntimeError(str(last_error))


def evidence_token_sets(
    evidence: SemanticEvidence,
) -> tuple[set[str], set[str], set[str]]:
    symbols = {
        token
        for value in evidence.symbols
        for token in split_identifier(value)
        if token not in GENERIC_QUERY
    }
    concepts = {
        token
        for value in evidence.concepts
        for token in split_identifier(value)
        if token not in GENERIC_QUERY
    }
    roles = {
        token
        for value in evidence.roles
        for token in split_identifier(value)
        if token not in GENERIC_QUERY
    }
    return symbols, concepts, roles


def enrich_analyzer(
    analyzer: InterproceduralAnalyzer,
    evidence: SemanticEvidence,
    config: IntegrationConfig,
) -> tuple[set[str], set[str], set[str]]:
    symbols, concepts, roles = evidence_token_sets(evidence)
    analyzer.issue_tokens.update(symbols | concepts | roles)
    if config.strong_symbols:
        analyzer.strong_tokens.update(symbols)
        analyzer.method_symbols.update(symbols)
    return symbols, concepts, roles


def enriched_profile(
    analyzer: InterproceduralAnalyzer,
    evidence: SemanticEvidence,
    config: IntegrationConfig,
    token_sets: tuple[set[str], set[str], set[str]],
) -> IssueProfile:
    base = issue_profile(analyzer)
    symbols, concepts, roles = token_sets
    weights = dict(base.token_weights)
    for token in concepts:
        weights[token] = max(weights.get(token, 0.0), config.concept_weight)
    for token in roles:
        weights[token] = max(weights.get(token, 0.0), config.role_weight)
    for token in symbols:
        weights[token] = max(weights.get(token, 0.0), config.symbol_weight)
    modes = set(base.modes)
    mapped_mode = {
        "exception": "exception",
        "wrong_return": "return",
        "missing_state": "state",
        "predicate": "predicate",
    }.get(evidence.mode)
    if mapped_mode:
        modes.add(mapped_mode)
    return IssueProfile(
        token_weights=weights,
        strong_tokens=base.strong_tokens | (symbols if config.strong_symbols else set()),
        method_tokens=base.method_tokens | (symbols if config.strong_symbols else set()),
        exception_tokens=base.exception_tokens,
        literal_tokens=base.literal_tokens,
        literal_fragments=base.literal_fragments,
        normalized_literal_fragments=base.normalized_literal_fragments,
        modes=modes,
    )


def build_integrated_statement_features(
    bundle: GraphBundle,
    analyzer: InterproceduralAnalyzer,
    profile: IssueProfile,
) -> StatementFeatures:
    direct, sliced, density, best_statement, best_path = (
        aggregate_method_statements(bundle, analyzer, profile)
    )
    call = within_file_call_scores(bundle, analyzer, [
        0.62 * direct[idx] + 0.38 * sliced[idx]
        for idx in range(len(bundle.methods))
    ])
    disambiguation = method_disambiguation_scores(
        bundle, profile, direct, call
    )
    identity = method_identity_scores(bundle, profile)
    graph_path = repository_path_scores(bundle, analyzer, identity, direct)
    method_score = normalize([
        0.28 * direct[idx]
        + 0.22 * sliced[idx]
        + 0.08 * density[idx]
        + 0.10 * call[idx]
        + 0.08 * disambiguation[idx]
        + 0.14 * identity[idx]
        + 0.10 * graph_path[idx]
        for idx in range(len(bundle.methods))
    ])
    return StatementFeatures(
        direct=direct,
        slice_score=sliced,
        path_density=density,
        call_score=call,
        disambiguation=disambiguation,
        identity_score=identity,
        graph_path_score=graph_path,
        method_score=method_score,
        local_score=within_file_normalize(method_files(bundle), method_score),
        best_statement=best_statement,
        best_path=best_path,
    )


def integrated_order(
    bundle: GraphBundle,
    problem: str,
    evidence: SemanticEvidence,
    config: IntegrationConfig,
) -> tuple[list[int], list[float]]:
    analyzer = InterproceduralAnalyzer(bundle, problem)
    token_sets = enrich_analyzer(analyzer, evidence, config)
    exact = exact_issue_scores(analyzer)
    symbols, frequency = method_symbol_index(analyzer)
    reference_features = build_features(
        analyzer, V13R_REFERENCE, exact, symbols, frequency
    )
    reference_order, _ = recall_order(bundle, reference_features, V13R_REFERENCE)
    hierarchy = build_hierarchy_features(
        bundle, analyzer, exact, reference_features.causal
    )
    profile = enriched_profile(analyzer, evidence, config, token_sets)
    statement = build_integrated_statement_features(bundle, analyzer, profile)
    return rank_statement_methods(
        bundle, hierarchy.file_order, reference_order, statement, LOCKED_V16
    )


def usage_metrics(usage: dict) -> dict[str, int]:
    completion = usage.get("completion_tokens_details") or {}
    return {
        "input_tokens": int(usage.get("prompt_tokens") or 0),
        "output_tokens": int(usage.get("completion_tokens") or 0),
        "total_tokens": int(usage.get("total_tokens") or 0),
        "reasoning_tokens": int(completion.get("reasoning_tokens") or 0),
    }


def process_row(
    row: pd.Series,
    graph_cache: Path,
    client: OpenAI,
    model: str,
    instance_dir: Path,
    resume: bool,
) -> dict:
    result_path = instance_dir / "result.json"
    if resume and result_path.exists():
        return json.loads(result_path.read_text(encoding="utf-8"))

    instance_id = str(row["instance_id"])
    problem = str(row["problem_statement"])
    bundle = load_bundle(graph_cache / f"{instance_id}.pkl.gz")
    gold = gold_labels(bundle, str(row["patch"]))
    baseline = process_v16(
        row, graph_cache, configs=(LOCKED_V16,), metrics_only=False
    )["configs"][LOCKED_V16.name]

    prompt = build_prompt(problem)
    instance_dir.mkdir(parents=True, exist_ok=True)
    (instance_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
    raw_path = instance_dir / "raw.txt"
    usage_path = instance_dir / "usage.json"
    if resume and raw_path.exists() and usage_path.exists():
        raw = raw_path.read_text(encoding="utf-8")
        usage = json.loads(usage_path.read_text(encoding="utf-8"))
    else:
        raw, usage = call_model(client, model, prompt)
        raw_path.write_text(raw, encoding="utf-8")
        usage_path.write_text(json.dumps(usage, indent=2), encoding="utf-8")
    evidence = parse_evidence(raw, problem)

    configs: dict[str, dict] = {
        "v16_reference": {
            **{f"top{k}": int(baseline[f"top{k}"]) for k in RANK_CUTOFFS},
            "candidate_methods": baseline["candidate_methods"],
        }
    }
    for config in INTEGRATIONS:
        order, scores = integrated_order(bundle, problem, evidence, config)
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
        "evidence": {
            "mode": evidence.mode,
            "symbols": list(evidence.symbols),
            "concepts": list(evidence.concepts),
            "roles": list(evidence.roles),
            "parse_mode": evidence.parse_mode,
        },
        "gold_methods": sorted(gold),
        "configs": configs,
        "prompt_characters": len(prompt),
        **usage_metrics(usage),
    }
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def summarize(records: list[dict]) -> dict:
    names = ("v16_reference", *(config.name for config in INTEGRATIONS))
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
    for config in INTEGRATIONS:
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
    parse_modes: dict[str, int] = {}
    for record in records:
        mode = record["evidence"]["parse_mode"]
        parse_modes[mode] = parse_modes.get(mode, 0) + 1
    return {
        "version": VERSION,
        "model": MODEL,
        "integration_point": "before repository recall",
        "instances": len(records),
        "methods": methods,
        "paired": paired,
        "parse_modes": parse_modes,
        "tokens": tokens,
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
    parser.add_argument(
        "--subset", choices=["all", "validation", "heldout"], default="validation"
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--api-base-url")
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
    if not api_key or not api_base:
        raise RuntimeError("OPENAI_API_KEY and API base URL are required")
    client = OpenAI(api_key=api_key, base_url=api_base, timeout=120.0, max_retries=0)

    frame = dataset_frame(args.dataset, args.split, args.dataset_cache)
    if args.instances_file:
        wanted = {
            line.strip().lstrip("\ufeff")
            for line in args.instances_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        frame = frame[frame["instance_id"].isin(wanted)]
    if args.subset != "all":
        frame = frame[
            frame["instance_id"].map(
                lambda value: split_name(str(value)) == args.subset
            )
        ]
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
                args.resume,
            )
            records.append(record)
            write_outputs(records, args.output_dir)
            print(
                f"  mode={record['evidence']['parse_mode']} "
                f"input={record['input_tokens']} output={record['output_tokens']} "
                f"T20="
                f"{record['configs']['v16_reference']['top20']}/"
                f"{record['configs']['v20_soft']['top20']}/"
                f"{record['configs']['v20_balanced']['top20']}",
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
