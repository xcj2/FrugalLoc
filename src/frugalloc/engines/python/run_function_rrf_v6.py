"""Run V5 structural retrieval plus one Issue-only semantic query on all cases.

The semantic query and the V5 type-aware responsibility graph produce two
ranked views of the same function candidates.  Candidate inclusion is a union;
the final order is equal-channel reciprocal-rank fusion (RRF), not a semantic-
first concatenation.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
from collections import Counter
from pathlib import Path

import httpx
from openai import OpenAI

from probe_llm_behavior_seeds_v1 import MODEL, ast_documents, identifier_terms, prompt
from swebench_multilevel_retrieval_v25 import _bm25
from swebench_program_graph_v11 import load_bundle
from swebench_stage1_function_responsibility_v4 import _file_top_indices
from swebench_stage1_integrated_llm_v20 import call_model, evidence_token_sets, parse_evidence
from swebench_stage1_program_graph_v11 import gold_labels
from swebench_static_stage1 import dataset_frame, ensure_checkout
from swebench_type_responsibility_graph_v5 import build_function_typegraph_v5


RRF_OFFSET = 60
CUTOFFS = (1, 3, 5, 10, 20, 40, 50, 60, 80)
CODE_IDENTIFIER_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_.]*")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--file-records", type=Path, default=Path("runs/file/records.jsonl"))
    parser.add_argument("--graph-cache", type=Path, default=Path(".cache/frugalloc/graphs"))
    parser.add_argument("--repo-cache", type=Path, default=Path(".cache/frugalloc/repos"))
    parser.add_argument("--dataset-cache", type=Path, default=Path(".cache/frugalloc/datasets"))
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--instance-id", action="append", help="Run only selected SWE-bench instance IDs.")
    parser.add_argument("--missing-argument-anchors", action="store_true")
    parser.add_argument("--semantic-topk", type=int, default=40)
    parser.add_argument("--pool-size", type=int, default=80)
    parser.add_argument("--rrf-offset", type=int, default=RRF_OFFSET)
    parser.add_argument(
        "--v5-rank-mode",
        choices=("sampling-order", "responsibility-first"),
        default="sampling-order",
    )
    parser.add_argument("--reuse-output-dir", type=Path, action="append")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def read_rows(path: Path) -> dict[str, dict]:
    return {row["instance_id"]: row for row in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


def rrf_score(index: int, v5_rank: dict[int, int], semantic_rank: dict[int, int], offset: int = RRF_OFFSET) -> float:
    return (
        (1.0 / (offset + v5_rank[index]) if index in v5_rank else 0.0)
        + (1.0 / (offset + semantic_rank[index]) if index in semantic_rank else 0.0)
    )


def rare_symbol_matches(evidence, docs: dict[int, Counter[str]], bundle) -> tuple[set[str], dict[int, int], dict[int, int]]:
    """Find exact Issue symbols that are uncommon in the candidate code.

    The LLM is allowed to name exact identifiers, but ordinary BM25 can bury a
    rare identifier beneath several broad concepts.  We therefore preserve a
    small exact-symbol lane, gated by corpus document frequency.  Generic
    identifiers such as ``query`` or ``filter`` fail this rarity gate.
    """
    proposed: set[str] = set()
    for value in evidence.symbols:
        value = value.strip().strip("`'\"")
        if CODE_IDENTIFIER_RE.fullmatch(value):
            proposed.update(term for term in identifier_terms(value) if len(term) >= 4)

    max_document_frequency = max(3, math.ceil(len(docs) * 0.03))
    document_frequency = {
        term: sum(term in document for document in docs.values())
        for term in proposed
    }
    accepted = {
        term for term, frequency in document_frequency.items()
        if 0 < frequency <= max_document_frequency
    }
    body_matches: dict[int, int] = {}
    identity_matches: dict[int, int] = {}
    for index, document in docs.items():
        body_count = len(accepted & set(document))
        if body_count:
            body_matches[index] = body_count
        identity = set(identifier_terms(bundle.methods[index].qualname))
        identity.update(identifier_terms(bundle.methods[index].signature))
        identity_count = len(accepted & identity)
        if identity_count:
            identity_matches[index] = identity_count
    return accepted, body_matches, identity_matches


def main() -> int:
    args = parse_args()
    api_key = os.getenv("OPENAI_API_KEY")
    api_base = os.getenv("OPENAI_API_BASE") or os.getenv("OPENAI_BASE_URL")
    if not api_key or not api_base:
        raise RuntimeError("OPENAI_API_KEY and an OpenAI-compatible API base are required")
    client = OpenAI(
        api_key=api_key,
        base_url=api_base,
        timeout=180.0,
        max_retries=0,
        http_client=httpx.Client(timeout=180.0, trust_env=False),
    )
    files = read_rows(args.file_records)
    frame = dataset_frame("SWE-bench/SWE-bench_Lite", "test", args.dataset_cache)
    frame = frame[frame["instance_id"].isin(files)].copy()
    if args.instance_id:
        wanted = set(args.instance_id)
        frame = frame[frame["instance_id"].isin(wanted)].copy()
    if args.limit:
        frame = frame.head(args.limit)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []

    for position, (_, row) in enumerate(frame.iterrows(), start=1):
        instance_id = str(row["instance_id"])
        destination = args.output_dir / instance_id
        result_path = destination / "result.json"
        if args.resume and result_path.exists():
            rows.append(json.loads(result_path.read_text(encoding="utf-8")))
            continue

        reusable = next(
            (
                root / instance_id
                for root in (args.reuse_output_dir or [])
                if (root / instance_id / "result.json").exists()
                and (root / instance_id / "seed_response.txt").exists()
            ),
            None,
        )
        if reusable:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(reusable, destination)

        bundle = load_bundle(args.graph_cache / f"{instance_id}.pkl.gz")
        repository = ensure_checkout(str(row["repo"]), str(row["base_commit"]), args.repo_cache)
        priors = {name: 1.0 / (rank + 2.0) for rank, name in enumerate(files[instance_id]["file_order"])}
        v5 = build_function_typegraph_v5(
            bundle, str(row["problem_statement"]), None, priors, repository,
            pool_size=args.pool_size,
            candidate_rank_mode=args.v5_rank_mode,
            include_missing_argument_anchors=args.missing_argument_anchors,
        )
        v5_rank = {index: rank for rank, index in enumerate(v5.pool, start=1)}

        usage: dict = {}
        raw = ""
        error: str | None = None
        if reusable:
            raw = (destination / "seed_response.txt").read_text(encoding="utf-8")
            reused = json.loads((destination / "result.json").read_text(encoding="utf-8"))
            usage = {
                "prompt_tokens": reused.get("input_tokens", 0),
                "completion_tokens": reused.get("output_tokens", 0),
                "total_tokens": reused.get("total_tokens", 0),
            }
        else:
            destination.mkdir(parents=True, exist_ok=True)
            request = prompt(str(row["problem_statement"]))
            (destination / "seed_prompt.txt").write_text(request, encoding="utf-8")
            try:
                raw, usage = call_model(client, args.model, request)
            except Exception as exc:  # Record failures and continue the full run.
                error = f"{type(exc).__name__}: {exc}"
            (destination / "seed_response.txt").write_text(raw, encoding="utf-8")

        try:
            evidence = parse_evidence(raw, str(row["problem_statement"])) if raw else None
            query = set().union(*evidence_token_sets(evidence)) if evidence else set()
        except Exception as exc:
            evidence, query = None, set()
            error = error or f"{type(exc).__name__}: {exc}"

        allowed = _file_top_indices(bundle, priors, 10)
        docs = ast_documents(bundle, repository, allowed)
        scores, _ = _bm25(docs, sorted(query)) if query else ({}, {})
        exact_symbols, symbol_matches, identity_matches = (
            rare_symbol_matches(evidence, docs, bundle) if evidence else (set(), {}, {})
        )
        semantic = [
            index
            for index in sorted(
                allowed,
                key=lambda index: (-scores.get(index, 0.0), bundle.methods[index].file, bundle.methods[index].start),
            )
            if scores.get(index, 0.0) > 0 or index in symbol_matches
        ]
        semantic_rank = {index: rank for rank, index in enumerate(semantic, start=1)}
        candidates = list(semantic[:args.semantic_topk])
        # Exact identifiers are a recall lane, not a third ranking channel.
        # Adding identity matches here preserves the original two-channel RRF
        # order while ensuring that a rare Issue symbol is not cut at Top-K.
        exact_identity_candidates = sorted(
            identity_matches,
            key=lambda index: (
                -identity_matches[index],
                semantic_rank.get(index, 999_999),
                bundle.methods[index].file,
                bundle.methods[index].start,
            ),
        )
        for index in exact_identity_candidates:
            if index not in candidates:
                candidates.append(index)
        for index in v5.pool:
            if index not in candidates:
                candidates.append(index)
            if len(candidates) >= args.pool_size:
                break
        ranked = sorted(
            candidates,
            key=lambda index: (
                -rrf_score(index, v5_rank, semantic_rank, args.rrf_offset),
                v5_rank.get(index, 999_999),
                semantic_rank.get(index, 999_999),
                bundle.methods[index].file,
                bundle.methods[index].start,
            ),
        )
        labels = [bundle.methods[index].label for index in ranked]
        gold = gold_labels(bundle, str(row["patch"]), repository)
        ranks = [labels.index(label) + 1 for label in gold if label in labels]
        record = {
            "instance_id": instance_id,
            "gold_methods": sorted(gold),
            "best_rank": min(ranks) if ranks else None,
            "candidate_hit80": int(bool(ranks)),
            "v5_pool_size": len(v5.pool),
            "semantic_pool_size": len(semantic[:args.semantic_topk]),
            "rare_exact_symbols": sorted(exact_symbols),
            "candidate_pool_size": len(ranked),
            "ranked_candidates": [
                {
                    "method_index": index,
                    "label": bundle.methods[index].label,
                    "file": bundle.methods[index].file,
                    "qualname": bundle.methods[index].qualname,
                    "signature": bundle.methods[index].signature,
                    "start": bundle.methods[index].start,
                    "end": bundle.methods[index].end,
                    "v5_rank": v5_rank.get(index),
                    "semantic_rank": semantic_rank.get(index),
                    "exact_symbol_matches": symbol_matches.get(index, 0),
                    "identity_symbol_matches": identity_matches.get(index, 0),
                    "exact_symbol_candidate": int(index in exact_identity_candidates),
                    "rrf_score": rrf_score(index, v5_rank, semantic_rank, args.rrf_offset),
                }
                for index in ranked
            ],
            "model_error": error,
            "input_tokens": int(usage.get("prompt_tokens", 0)),
            "output_tokens": int(usage.get("completion_tokens", 0)),
            "total_tokens": int(usage.get("total_tokens", 0)),
            **{f"top{cutoff}": int(any(rank <= cutoff for rank in ranks)) for cutoff in CUTOFFS},
        }
        result_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        rows.append(record)
        (args.output_dir / "records.jsonl").write_text(
            "".join(json.dumps(value) + "\n" for value in rows), encoding="utf-8"
        )
        print(
            f"[{position}/{len(frame)}] {instance_id} best={record['best_rank']} "
            f"semantic={record['semantic_pool_size']} tokens={record['total_tokens']} error={bool(error)}",
            flush=True,
        )

    evaluable = [row for row in rows if row.get("gold_methods")]
    summary = {
        "version": "v7-v5-semantic-rrf-exact-symbol-recall",
        "instances": len(rows),
        "semantic_topk": args.semantic_topk,
        "pool_size": args.pool_size,
        "rrf_offset": args.rrf_offset,
        "v5_rank_mode": args.v5_rank_mode,
        "missing_argument_anchors": args.missing_argument_anchors,
        "candidate_hit80": sum(row["candidate_hit80"] for row in rows),
        "evaluable_instances": len(evaluable),
        "model_errors": sum(bool(row["model_error"]) for row in rows),
        "average_total_tokens": sum(row["total_tokens"] for row in rows) / len(rows) if rows else 0.0,
        **{f"top{cutoff}": sum(row[f"top{cutoff}"] for row in rows) for cutoff in CUTOFFS},
        **{
            f"accuracy_top{cutoff}": (
                sum(row[f"top{cutoff}"] for row in evaluable) / len(evaluable)
                if evaluable else 0.0
            )
            for cutoff in CUTOFFS
        },
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
