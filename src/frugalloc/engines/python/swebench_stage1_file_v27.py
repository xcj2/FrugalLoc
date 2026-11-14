#!/usr/bin/env python3
"""V27 file localization with rank-based evidence fusion.

The design uses three fixed principles: independent evidence retrieval,
monotonic graph expansion, and disagreement-triggered model reasoning.  It
avoids score calibration across heterogeneous static channels by combining
rankings with reciprocal-rank fusion (RRF).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
import traceback
from collections import defaultdict
from pathlib import Path

import httpx
from openai import OpenAI

from swebench_file_retrieval_v24 import (
    MultiSourceFileResult,
    build_multisource_file_retrieval,
    complete_file_graph,
    relation_family,
)
from swebench_program_graph_v11 import load_bundle
from swebench_stage1_interproc_v13a import InterproceduralAnalyzer
from swebench_stage1_multilevel_v25 import (
    MODEL,
    LevelFactors,
    compact,
    compact_issue,
    file_cards_and_visual,
    first_json,
    hit_at,
    load_or_call,
    opaque_ids,
    usage_dict,
    usage_totals,
)
from swebench_stage1_statement_v16 import build_statement_features
from swebench_static_stage1 import dataset_frame, patch_changed_old_lines


VERSION = "swebench-stage1-file-v27"
FILE_OUTPUT_BUDGET = 20
RRF_K = 60
STATIC_CHANNELS = ("implementation", "statement", "relation", "error")


def positive_rankings(
    channels: dict[str, dict[str, float]],
    names: tuple[str, ...] = STATIC_CHANNELS,
) -> dict[str, list[str]]:
    """Create deterministic rankings without comparing channel magnitudes."""
    return {
        channel: sorted(
            (name for name, value in channels[channel].items() if value > 0.0),
            key=lambda name: (-channels[channel][name], name),
        )
        for channel in names
    }


def reciprocal_rank_fusion(
    rankings: list[list[str]],
    k: int = RRF_K,
) -> tuple[list[str], dict[str, float]]:
    """Fuse rankings using the standard unweighted RRF rule."""
    scores: dict[str, float] = defaultdict(float)
    best_rank: dict[str, int] = {}
    for ranking in rankings:
        for rank, name in enumerate(ranking, start=1):
            scores[name] += 1.0 / (k + rank)
            best_rank[name] = min(best_rank.get(name, rank), rank)
    order = sorted(
        scores,
        key=lambda name: (-scores[name], best_rank[name], name),
    )
    return order, dict(scores)


def relation_representative_expansion(
    retrieval: MultiSourceFileResult,
    graph: dict[str, list[tuple[str, str, float]]],
    baseline: list[str],
) -> tuple[list[str], list[dict]]:
    """Add one supported first-hop representative per relation family.

    Expansion is monotonic: no baseline candidate can be displaced.  A graph
    neighbor must also have positive evidence from an independent retriever,
    preventing graph degree alone from creating a candidate.
    """
    baseline_set = set(baseline)
    supported = {
        name
        for channel in STATIC_CHANNELS
        for name, value in retrieval.channels[channel].items()
        if value > 0.0
    }
    static_order, _ = reciprocal_rank_fusion(
        list(positive_rankings(retrieval.channels).values())
    )
    static_rank = {name: rank for rank, name in enumerate(static_order, start=1)}
    by_family: dict[str, list[tuple[float, int, str, str, str]]] = defaultdict(list)
    for source in baseline:
        for target, relation, weight in graph.get(source, ()):
            if target in baseline_set or target not in supported:
                continue
            family = relation_family(relation)
            by_family[family].append((
                float(weight),
                static_rank.get(target, 10**9),
                target,
                source,
                relation,
            ))

    selected = list(baseline)
    seen = set(baseline)
    log: list[dict] = []
    for family in sorted(by_family):
        candidates = sorted(
            by_family[family],
            key=lambda item: (-item[0], item[1], item[2], item[3]),
        )
        choice = next((item for item in candidates if item[2] not in seen), None)
        if choice is None:
            continue
        weight, rank, target, source, relation = choice
        selected.append(target)
        seen.add(target)
        log.append({
            "family": family,
            "source": source,
            "relation": relation,
            "target": target,
            "edge_weight": weight,
            "static_rank": rank,
        })
    return selected, log


def responsibility_prompt(problem: str, cards: str, identifiers: list[str]) -> str:
    return f"""Assess patch responsibility for an unordered file candidate set.

Issue:
{compact_issue(problem, 2200)}

Candidate evidence:
{cards}

For every candidate, judge only whether the smallest correct patch is likely
to modify that file. A file that reports the symptom, exposes an API, formats
an error, or merely calls the faulty implementation is not the root-cause file
unless its own behavior must change. Structural links are supporting evidence,
not proof by themselves.

Return compact JSON only:
{{"files":[["F01",responsibility0to4,0,0,0,confidence0to1]]}}
Score every ID exactly once: {','.join(identifiers)}
"""


def factor_ranking(factors: LevelFactors, identifiers: list[str]) -> list[str]:
    """Turn the model's single responsibility judgement into a rank list."""
    return sorted(
        identifiers,
        key=lambda identifier: (
            -factors.candidates[identifier].primary,
            -factors.candidates[identifier].confidence,
            identifier,
        ),
    )


def confirmation_cards(
    finalist_ids: list[str],
    file_ids: dict[str, str],
    retrieval: MultiSourceFileResult,
) -> str:
    rows: list[str] = []
    for identifier in finalist_ids:
        file_name = file_ids[identifier]
        evidence = retrieval.evidence[file_name]
        snippets = [
            *(f"module-{value}" for value in evidence.implementation_lines[:2]),
            *evidence.child_methods[:3],
        ]
        rows.append(
            f"{identifier}|file={file_name}"
            f"|anchors={','.join(evidence.anchor_reasons) or '-'}"
            f"|path={compact(evidence.structural_paths[0], 180) if evidence.structural_paths else '-'}"
            f"|code={' || '.join(compact(value, 220) for value in snippets) or '-'}"
        )
    return "\n".join(rows)


def confirmation_prompt(problem: str, cards: str, identifiers: list[str]) -> str:
    return f"""Resolve a disagreement between two independent file rankings.

Issue:
{compact_issue(problem, 1800)}

Finalists:
{cards}

Choose the file whose own implementation most likely requires the smallest
correct patch. Return compact JSON only: {{"winner":"F01"}}
The winner must be one of: {','.join(identifiers)}
"""


def load_or_call_winner(
    client: OpenAI | None,
    model: str,
    prompt: str,
    valid_ids: set[str],
    output_dir: Path,
    offline_only: bool,
    resume: bool,
) -> tuple[str | None, dict, str | None]:
    """Load or request a single confirmation winner with graceful fallback."""
    response_path = output_dir / "file_confirmation_response.txt"
    usage_path = output_dir / "file_confirmation_usage.json"
    if resume and response_path.exists():
        raw = response_path.read_text(encoding="utf-8")
        winner = str(first_json(raw).get("winner", "")).upper()
        usage = (
            json.loads(usage_path.read_text(encoding="utf-8"))
            if usage_path.exists() else {}
        )
        return (winner if winner in valid_ids else None), usage, None
    if offline_only or client is None:
        return None, {}, "confirmation unavailable"

    last_error: Exception | None = None
    for attempt in range(1, 4):
        try:
            stream = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": "Return one compact JSON object only.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0,
                max_completion_tokens=256,
                extra_body={"enable_thinking": False, "thinking_budget": 0},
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
            winner = str(first_json(raw).get("winner", "")).upper()
            if winner not in valid_ids:
                raise ValueError(f"Invalid confirmation winner: {winner!r}")
            response_path.write_text(raw, encoding="utf-8")
            usage_path.write_text(json.dumps(usage, indent=2), encoding="utf-8")
            return winner, usage, None
        except Exception as exc:
            last_error = exc
            if attempt < 3:
                time.sleep(4 * attempt)
    return None, {}, f"{type(last_error).__name__}: {last_error}"


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def process_instance(
    row,
    graph_cache: Path,
    repository_cache: Path,
    output_dir: Path,
    client: OpenAI | None,
    model: str,
    offline_only: bool,
    resume: bool,
) -> dict:
    result_path = output_dir / "result.json"
    if resume and result_path.exists():
        return json.loads(result_path.read_text(encoding="utf-8"))
    output_dir.mkdir(parents=True, exist_ok=True)
    instance_id = str(row["instance_id"])
    problem = str(row["problem_statement"])
    bundle = load_bundle(graph_cache / f"{instance_id}.pkl.gz")
    statement = build_statement_features(
        bundle, InterproceduralAnalyzer(bundle, problem)
    )
    repository = repository_cache / str(row["repo"]).replace("/", "__")
    retrieval = build_multisource_file_retrieval(
        bundle,
        problem,
        statement,
        FILE_OUTPUT_BUDGET,
        repository=repository,
        commit=str(row["base_commit"]),
    )

    channel_rankings = positive_rankings(retrieval.channels)
    static_order, static_scores = reciprocal_rank_fusion(
        list(channel_rankings.values())
    )
    baseline = static_order[:FILE_OUTPUT_BUDGET]
    pool, expansion_log = relation_representative_expansion(
        retrieval, complete_file_graph(bundle), baseline
    )
    retrieval.pool = pool
    (output_dir / "retrieval_trace.json").write_text(json.dumps({
        "static_channels": channel_rankings,
        "static_rrf_order": static_order,
        "static_rrf_scores": static_scores,
        "baseline_top20": baseline,
        "relation_expansions": expansion_log,
        "model_pool": pool,
    }, indent=2), encoding="utf-8")
    (output_dir / "file_retrieval.json").write_text(
        json.dumps(retrieval.serializable(), indent=2), encoding="utf-8"
    )

    image_path = output_dir / "file_relations.png"
    cards, file_ids = file_cards_and_visual(
        instance_id, bundle, retrieval, image_path
    )
    prompt = responsibility_prompt(problem, cards, list(file_ids))
    (output_dir / "file_prompt.txt").write_text(prompt, encoding="utf-8")
    model_error: str | None = None
    try:
        factors, model_usage = load_or_call(
            client, model, prompt, image_path, "files", set(file_ids),
            output_dir, "file", offline_only, resume,
        )
        model_order_ids = factor_ranking(factors, list(file_ids))
        model_order = [file_ids[identifier] for identifier in model_order_ids]
    except Exception as exc:
        model_usage = {}
        model_error = f"{type(exc).__name__}: {exc}"
        model_order = [name for name in static_order if name in set(pool)]
    fused_order, fused_scores = reciprocal_rank_fusion([
        [name for name in static_order if name in set(pool)],
        model_order,
    ])

    confirmation_usage: dict = {}
    confirmed = False
    final_order = fused_order
    confirmation_error: str | None = None
    if (
        model_error is None
        and static_order and model_order
        and static_order[0] != model_order[0]
    ):
        confirmed = True
        finalists = fused_order[:3]
        file_to_id = {name: identifier for identifier, name in file_ids.items()}
        finalist_ids = [file_to_id[name] for name in finalists]
        focused_cards = confirmation_cards(finalist_ids, file_ids, retrieval)
        focused_prompt = confirmation_prompt(problem, focused_cards, finalist_ids)
        (output_dir / "file_confirmation_prompt.txt").write_text(
            focused_prompt, encoding="utf-8"
        )
        winner, confirmation_usage, confirmation_error = load_or_call_winner(
            client, model, focused_prompt, set(finalist_ids), output_dir,
            offline_only, resume,
        )
        if winner is not None:
            winner_file = file_ids[winner]
            final_order = [
                winner_file,
                *(name for name in fused_order if name != winner_file),
            ]

    gold_files = set(patch_changed_old_lines(str(row["patch"])))
    write_csv(output_dir / "files.csv", [
        {
            "rank": rank,
            "file": file_name,
            "static_rank": static_order.index(file_name) + 1,
            "model_rank": model_order.index(file_name) + 1,
            "fused_score": fused_scores[file_name],
            "is_gold": int(file_name in gold_files),
        }
        for rank, file_name in enumerate(final_order, start=1)
    ])
    usage = usage_totals([model_usage, confirmation_usage])
    result = {
        "version": VERSION,
        "instance_id": instance_id,
        "gold_files": sorted(gold_files),
        "static_file_order": static_order,
        "model_file_order": model_order,
        "fused_file_order": fused_order,
        "file_order": final_order,
        "model_pool_size": len(pool),
        "confirmation_triggered": confirmed,
        "model_error": model_error,
        "confirmation_error": confirmation_error,
        "static_file_metrics": {
            f"top{k}": hit_at(static_order, gold_files, k)
            for k in (1, 3, 5, 10, 20)
        },
        "fused_file_metrics": {
            f"top{k}": hit_at(fused_order, gold_files, k)
            for k in (1, 3, 5, 10, 20)
        },
        "file_metrics": {
            f"top{k}": hit_at(final_order, gold_files, k)
            for k in (1, 3, 5, 10, 20)
        },
        **usage,
    }
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def summary(records: list[dict]) -> dict:
    model_successes = [record for record in records if not record["model_error"]]
    return {
        "version": VERSION,
        "instances": len(records),
        "static_file": {
            f"top{k}": sum(r["static_file_metrics"][f"top{k}"] for r in records)
            for k in (1, 3, 5, 10, 20)
        },
        "fused_file": {
            f"top{k}": sum(r["fused_file_metrics"][f"top{k}"] for r in records)
            for k in (1, 3, 5, 10, 20)
        },
        "confirmed_file": {
            f"top{k}": sum(r["file_metrics"][f"top{k}"] for r in records)
            for k in (1, 3, 5, 10, 20)
        },
        "confirmation_count": sum(r["confirmation_triggered"] for r in records),
        "model_fallback_count": sum(bool(r["model_error"]) for r in records),
        "average_tokens": {
            key: sum(r[key] for r in records) / max(1, len(records))
            for key in ("input_tokens", "output_tokens", "reasoning_tokens", "total_tokens")
        },
        "average_tokens_when_model_succeeded": {
            key: sum(r[key] for r in model_successes) / max(1, len(model_successes))
            for key in ("input_tokens", "output_tokens", "reasoning_tokens", "total_tokens")
        },
        "average_pool_size": sum(r["model_pool_size"] for r in records) / max(1, len(records)),
    }


def write_summary(records: list[dict], output_dir: Path) -> None:
    (output_dir / "summary.json").write_text(
        json.dumps(summary(records), indent=2), encoding="utf-8"
    )
    with (output_dir / "records.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="SWE-bench/SWE-bench_Lite")
    parser.add_argument("--split", default="test")
    parser.add_argument("--dataset-cache", type=Path, default=Path(".cache/frugalloc/datasets"))
    parser.add_argument("--graph-cache", type=Path, default=Path(".cache/frugalloc/graphs"))
    parser.add_argument("--repository-cache", type=Path, default=Path(".cache/frugalloc/repos"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--instances-file", type=Path, required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--api-base-url")
    parser.add_argument("--offline-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    api_key = os.getenv("OPENAI_API_KEY")
    api_base = args.api_base_url or os.getenv("OPENAI_API_BASE") or os.getenv("OPENAI_BASE_URL")
    if not args.offline_only and (not api_key or not api_base):
        raise RuntimeError("OPENAI_API_KEY and API base URL are required")
    client = None if args.offline_only else OpenAI(
        api_key=api_key,
        base_url=api_base,
        timeout=240.0,
        max_retries=0,
        http_client=httpx.Client(timeout=240.0, trust_env=False),
    )
    frame = dataset_frame(args.dataset, args.split, args.dataset_cache)
    wanted = [
        value.strip().lstrip("\ufeff")
        for value in args.instances_file.read_text(encoding="utf-8").splitlines()
        if value.strip()
    ]
    positions = {value: position for position, value in enumerate(wanted)}
    frame = frame[frame["instance_id"].isin(positions)].copy()
    frame["_position"] = frame["instance_id"].map(positions)
    frame = frame.sort_values("_position")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    failures: list[dict] = []
    for position, (_, row) in enumerate(frame.iterrows(), start=1):
        instance_id = str(row["instance_id"])
        print(f"[{position}/{len(frame)}] {instance_id}", flush=True)
        try:
            record = process_instance(
                row, args.graph_cache, args.repository_cache,
                args.output_dir / instance_id, client, args.model,
                args.offline_only, args.resume,
            )
            records.append(record)
            write_summary(records, args.output_dir)
            print(
                f"  static={record['static_file_metrics']['top1']}"
                f" fused={record['fused_file_metrics']['top1']}"
                f" final={record['file_metrics']['top1']}"
                f" F20={record['file_metrics']['top20']}"
                f" pool={record['model_pool_size']}"
                f" confirm={record['confirmation_triggered']}"
                f" tokens={record['total_tokens']}",
                flush=True,
            )
        except Exception as exc:
            failure = {
                "instance_id": instance_id,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
            failures.append(failure)
            print(f"  FAILED: {failure['error']}", flush=True)
    write_summary(records, args.output_dir)
    (args.output_dir / "failures.json").write_text(
        json.dumps(failures, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary(records), indent=2), flush=True)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
