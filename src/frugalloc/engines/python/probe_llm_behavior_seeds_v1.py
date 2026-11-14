"""Diagnostic probe: one Issue-only LLM semantic seed plus the V5 type graph.

The script intentionally selects previously missed V5 instances.  It is a
mechanism check, not a reportable accuracy experiment: the selection uses
known outcomes only to stress-test whether semantic seeds can recover them.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import shutil
from collections import Counter
from pathlib import Path

import httpx
from openai import OpenAI

from swebench_multilevel_retrieval_v25 import _bm25
from swebench_program_graph_v11 import load_bundle
from swebench_stage1_function_responsibility_v4 import _file_top_indices
from swebench_stage1_integrated_llm_v20 import call_model, evidence_token_sets, parse_evidence
from swebench_stage1_program_graph_v11 import gold_labels
from swebench_static_stage1 import dataset_frame, ensure_checkout, split_identifier
from swebench_type_responsibility_graph_v5 import build_function_typegraph_v5


MODEL = "qwen3.7-plus"
STOP = {"the", "and", "for", "with", "from", "this", "that", "none", "true", "false", "self", "cls", "args", "kwargs"}
NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def identifier_terms(value: str) -> list[str]:
    """Keep both split and compact forms of code identifiers.

    ``IsNull`` and ``__isnull`` must share an ``isnull`` term while still
    exposing the useful ``is``/``null`` subtokens for broader retrieval.
    """
    terms: list[str] = []
    for raw in NAME_RE.findall(value):
        parts = [token for token in split_identifier(raw) if token not in STOP]
        terms.extend(parts)
        if len(parts) > 1:
            compact = "".join(parts)
            if len(compact) > 2:
                terms.append(compact)
    return terms


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--graph-cache", type=Path, default=Path(".cache/frugalloc/graphs"))
    parser.add_argument("--repo-cache", type=Path, default=Path(".cache/frugalloc/repos"))
    parser.add_argument("--dataset-cache", type=Path, default=Path(".cache/frugalloc/datasets"))
    parser.add_argument("--file-records", type=Path, default=Path("runs/file/records.jsonl"))
    parser.add_argument("--v5-records", type=Path, default=Path("runs/function/records.jsonl"))
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--api-base-url")
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument(
        "--selection",
        choices=("hard", "hard-plus-vulnerable", "representative"),
        default="hard",
        help="Hard misses, hard misses plus boundary controls, or a fixed-seed representative sample.",
    )
    parser.add_argument(
        "--reuse-output-dir",
        type=Path,
        action="append",
        help="Reuse completed semantic probes without repeating their model requests.",
    )
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def read_rows(path: Path) -> dict[str, dict]:
    return {row["instance_id"]: row for row in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


def prompt(problem: str) -> str:
    issue = problem[:6000]
    return f"""Extract a compact semantic search specification for static code localization.

Issue:
{issue}

Do not propose a patch. Do not invent repository file names or function names.
Use only concepts justified by the Issue. Infer terms that could occur in the
implementation even if the Issue uses different surface wording.

Your FIRST line must be exactly:
EVIDENCE mode=<exception|wrong_return|missing_state|predicate|type_shape|other>; symbols=<up to 5 comma-separated exact issue identifiers>; concepts=<up to 6 short code-search concepts>; roles=<up to 4 implementation roles>
"""


def _node_tokens(node: ast.AST) -> Counter[str]:
    tokens: Counter[str] = Counter()
    for item in ast.walk(node):
        if isinstance(item, ast.Name):
            tokens.update(identifier_terms(item.id))
        elif isinstance(item, ast.Attribute):
            tokens.update(identifier_terms(item.attr))
        elif isinstance(item, ast.keyword) and item.arg:
            tokens.update(identifier_terms(item.arg))
        elif isinstance(item, ast.Constant) and isinstance(item.value, str) and len(item.value) <= 100:
            tokens.update(identifier_terms(item.value))
        elif isinstance(item, ast.Raise):
            tokens["raise"] += 1
        elif isinstance(item, ast.Try):
            tokens["handle"] += 1
        elif isinstance(item, ast.Return):
            tokens["return"] += 1
    return tokens


def ast_documents(bundle, repository: Path, allowed: set[int]) -> dict[int, Counter[str]]:
    """Function-level AST summaries; source text is never sent to the model."""
    wanted = {(bundle.methods[index].file, bundle.methods[index].start): index for index in allowed}
    docs: dict[int, Counter[str]] = {
        index: Counter(
            identifier_terms(bundle.methods[index].qualname)
            + identifier_terms(bundle.methods[index].signature)
            + identifier_terms(bundle.methods[index].file)
        )
        for index in allowed
    }
    for file_name in sorted({bundle.methods[index].file for index in allowed}):
        try:
            tree = ast.parse((repository / file_name).read_text(encoding="utf-8", errors="replace"), filename=file_name)
        except (OSError, SyntaxError, ValueError):
            continue
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            starts = [node.lineno, *(decorator.lineno for decorator in node.decorator_list)]
            index = next((wanted.get((file_name, start)) for start in starts if (file_name, start) in wanted), None)
            if index is not None:
                docs[index].update(_node_tokens(node))
    return docs


def main() -> int:
    args = parse_args()
    api_key = os.getenv("OPENAI_API_KEY")
    api_base = args.api_base_url or os.getenv("OPENAI_API_BASE") or os.getenv("OPENAI_BASE_URL")
    if not api_key or not api_base:
        raise RuntimeError("OPENAI_API_KEY and API base URL are required")
    client = OpenAI(api_key=api_key, base_url=api_base, timeout=180.0, max_retries=0, http_client=httpx.Client(timeout=180.0, trust_env=False))
    files, v5 = read_rows(args.file_records), read_rows(args.v5_records)
    frame = dataset_frame("SWE-bench/SWE-bench_Lite", "test", args.dataset_cache)
    hard, vulnerable, near_vulnerable, eligible = [], [], [], []
    for _, row in frame.iterrows():
        instance_id = str(row["instance_id"])
        record = v5.get(instance_id)
        if not record or not record["gold_methods"]:
            continue
        gold_files = {label.split("::", 1)[0] for label in record["gold_methods"]}
        if gold_files & set(files[instance_id]["file_order"][:10]):
            eligible.append(row)
            rank = record["best_rank"] or 999_999
            if rank > 80:
                hard.append(row)
            elif 41 <= rank <= 80:
                vulnerable.append(row)
            elif 21 <= rank <= 40:
                near_vulnerable.append(row)
    if args.selection == "hard":
        selected = hard[:args.limit]
    elif args.selection == "representative":
        # Stable hash ordering makes the sample reproducible without looking
        # at outcomes from the semantic lane.
        selected = sorted(
            eligible,
            key=lambda row: hashlib.sha256(str(row["instance_id"]).encode("utf-8")).hexdigest(),
        )[:args.limit]
    else:
        # The controls test whether reserving 40 semantic slots evicts graph
        # candidates near the original Top80 boundary.
        vulnerable.sort(key=lambda row: -(v5[str(row["instance_id"])]["best_rank"] or 0))
        near_vulnerable.sort(key=lambda row: -(v5[str(row["instance_id"])]["best_rank"] or 0))
        selected = (hard + vulnerable + near_vulnerable)[:args.limit]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for position, row in enumerate(selected, start=1):
        instance_id = str(row["instance_id"])
        destination = args.output_dir / instance_id
        result_path = destination / "result.json"
        if args.resume and result_path.exists():
            records.append(json.loads(result_path.read_text(encoding="utf-8")))
            continue
        reusable = next(
            (
                root / instance_id
                for root in (args.reuse_output_dir or [])
                if (root / instance_id / "result.json").exists()
            ),
            None,
        )
        if reusable:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(reusable, destination)
            records.append(json.loads((destination / "result.json").read_text(encoding="utf-8")))
            continue
        bundle = load_bundle(args.graph_cache / f"{instance_id}.pkl.gz")
        repository = ensure_checkout(str(row["repo"]), str(row["base_commit"]), args.repo_cache)
        priors = {name: 1.0 / (rank + 2.0) for rank, name in enumerate(files[instance_id]["file_order"])}
        v5_result = build_function_typegraph_v5(bundle, str(row["problem_statement"]), None, priors, repository, pool_size=80)
        destination.mkdir(parents=True, exist_ok=True)
        request = prompt(str(row["problem_statement"]))
        (destination / "seed_prompt.txt").write_text(request, encoding="utf-8")
        usage, raw, error = {}, "", None
        try:
            raw, usage = call_model(client, args.model, request)
            evidence = parse_evidence(raw, str(row["problem_statement"]))
            query = set().union(*evidence_token_sets(evidence))
        except Exception as exc:
            evidence, query = None, set()
            error = f"{type(exc).__name__}: {exc}"
        (destination / "seed_response.txt").write_text(raw, encoding="utf-8")
        allowed = _file_top_indices(bundle, priors, 10)
        docs = ast_documents(bundle, repository, allowed)
        scores, terms = _bm25(docs, sorted(query)) if query else ({}, {})
        semantic_order = sorted(allowed, key=lambda index: (-scores.get(index, 0.0), bundle.methods[index].file, bundle.methods[index].start))
        semantic_pool = [index for index in semantic_order if scores.get(index, 0.0) > 0][:20]
        # Reserve 20 slots for the semantic lane and retain the strongest V5
        # graph candidates in the remaining 60 slots.
        combined = [*semantic_pool]
        for index in v5_result.pool:
            if index not in combined:
                combined.append(index)
            if len(combined) >= 80:
                break
        gold = gold_labels(bundle, str(row["patch"]))
        labels = [bundle.methods[index].label for index in combined]
        ranks = [labels.index(label) + 1 for label in gold if label in labels]
        semantic_labels = [bundle.methods[index].label for index in semantic_order]
        semantic_ranks = [semantic_labels.index(label) + 1 for label in gold if label in semantic_labels]
        record = {
            "instance_id": instance_id,
            "baseline_v5_best_rank": v5[instance_id]["best_rank"],
            "gold_methods": sorted(gold),
            "semantic_best_rank": min(semantic_ranks) if semantic_ranks else None,
            "combined_best_rank": min(ranks) if ranks else None,
            "combined_hit80": int(bool(ranks)),
            "semantic_pool": semantic_labels[:20],
            "combined_pool": labels,
            "evidence": evidence.__dict__ if evidence else None,
            "semantic_terms": {bundle.methods[index].label: terms.get(index, []) for index in semantic_pool},
            "model_error": error,
            "input_tokens": int(usage.get("prompt_tokens", 0)),
            "output_tokens": int(usage.get("completion_tokens", 0)),
            "total_tokens": int(usage.get("total_tokens", 0)),
        }
        result_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        records.append(record)
        (args.output_dir / "records.jsonl").write_text("".join(json.dumps(value) + "\n" for value in records), encoding="utf-8")
        print(f"[{position}/{len(selected)}] {instance_id} V5={record['baseline_v5_best_rank']} semantic={record['semantic_best_rank']} combined={record['combined_best_rank']} tokens={record['total_tokens']} error={bool(error)}", flush=True)
    summary = {
        "selected_difficult_instances": len(records),
        "baseline_v5_hit80": sum((row["baseline_v5_best_rank"] or 999_999) <= 80 for row in records),
        "semantic_hit20": sum((row["semantic_best_rank"] or 999_999) <= 20 for row in records),
        "combined_hit80": sum(row["combined_hit80"] for row in records),
        "model_errors": sum(bool(row["model_error"]) for row in records),
        "average_tokens": sum(row["total_tokens"] for row in records) / len(records) if records else 0.0,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
