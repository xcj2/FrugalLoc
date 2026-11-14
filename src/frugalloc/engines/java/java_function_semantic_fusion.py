#!/usr/bin/env python3
"""Java adaptation of the current Python function semantic stage.

The stage makes one Issue-only semantic-evidence call per instance, then uses
the returned EVIDENCE packet as the semantic lane for function ranking.  It
does not expose patches or gold labels to the model.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import time
from pathlib import Path

from openai import OpenAI

from java_current_static import (
    COMPACT_WEIGHTS,
    FUNCTION_RRF_OFFSET,
    bm25_scores,
    explicit_symbols,
    map_gold,
    metrics,
    rank_functions,
    split_identifier,
    stable_ranks,
)
from java_function_from_file_rerank import hydrate_methods, relations_from_bundle


VERSION = "java-function-semantic-qwen-current-v1"
EVIDENCE_RE = re.compile(r"(?im)^EVIDENCE\s+(.+)$")
JSON_RE = re.compile(r"\{.*\}", re.S)
GENERIC = {
    "actual", "analysis", "answer", "candidate", "cause", "caused", "code",
    "concept", "concepts", "context", "determine", "evidence", "expected",
    "extract", "first", "fix", "format", "function", "implementation", "infer",
    "issue", "likely", "mode", "model", "need", "possible", "probably", "process",
    "query", "repository", "return", "select", "semantic", "should", "static",
    "symbols", "symptom", "term", "terms", "these", "thinking", "this", "vocabulary",
    "would",
}


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def build_prompt(problem: str) -> str:
    issue = re.sub(r"[ \t]+", " ", problem[:1800]).strip()
    return f"""Extract a compact semantic query for static method-level bug localization.

Issue:
{issue}

Infer implementation vocabulary that may appear in the faulty Java source even
when the issue uses different words. Do not explain the bug and do not propose
a fix. Use at most 5 code-like symbols, 6 concepts, and 4 responsibility roles.

Your FIRST line must be exactly one compact line:
EVIDENCE mode=<exception|wrong_return|missing_state|predicate|type_shape|other>; symbols=<comma list>; concepts=<comma list>; roles=<comma list>
"""


def _values(value: object, limit: int) -> list[str]:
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
            and item != "..."
            and not (item.startswith("<") and item.endswith(">"))
        ):
            values.append(item)
    return list(dict.fromkeys(values))[:limit]


def parse_evidence(raw: str, problem: str) -> dict:
    payload: dict[str, object] = {}
    for match in reversed(JSON_RE.findall(raw)):
        try:
            candidate = json.loads(match)
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict):
            payload = candidate
            break
    if not payload:
        match = EVIDENCE_RE.search(raw)
        if match:
            for field in match.group(1).split(";"):
                key, separator, value = field.partition("=")
                if separator:
                    payload[key.strip().lower()] = value.strip()
    mode = str(payload.get("mode", "other")).strip().lower()
    if mode not in {"exception", "wrong_return", "missing_state", "predicate", "type_shape", "other"}:
        mode = "other"
    symbols = _values(payload.get("symbols"), 5)
    concepts = _values(payload.get("concepts"), 6)
    roles = _values(payload.get("roles"), 4)
    # Keep a deterministic fallback if a compatible endpoint returns only prose.
    if not symbols and not concepts and not roles:
        fallback = [token for token in split_identifier(problem) if token not in GENERIC]
        concepts = list(dict.fromkeys(fallback))[:6]
        parse_mode = "fallback_issue_tokens"
    else:
        parse_mode = "structured"
    return {
        "mode": mode,
        "symbols": symbols,
        "concepts": concepts,
        "roles": roles,
        "parse_mode": parse_mode,
    }


def evidence_query(evidence: dict) -> list[str]:
    values = [*evidence.get("symbols", []), *evidence.get("concepts", []), *evidence.get("roles", [])]
    return [token for value in values for token in split_identifier(str(value)) if token not in GENERIC]


def semantic_rerank(methods: list, issue: str, file_order: list[str], relations: dict, evidence: dict) -> list[dict]:
    """Replace the raw-issue semantic lane while retaining Java static structure."""
    base = rank_functions(methods, issue, file_order, relations)
    if not base:
        return []
    by_index = {int(item["method_index"]): item for item in base}
    selected = [method for method in methods if int(method.method_index) in by_index]
    query = evidence_query(evidence)
    if not query:
        query = split_identifier(issue)
    documents = [
        split_identifier(" ".join((
            method.file,
            method.qualname,
            method.signature,
            method.source,
            " ".join(method.calls),
            " ".join(method.identifiers),
            " ".join(method.field_reads),
            " ".join(method.field_writes),
            " ".join(statement.text for statement in method.statements),
        )))
        for method in selected
    ]
    semantic_scores = bm25_scores(query, documents)
    semantic_ranks = stable_ranks(semantic_scores, [method.label for method in selected])
    evidence_symbols = {
        token
        for value in evidence.get("symbols", [])
        for token in split_identifier(str(value))
        if token not in GENERIC
    }
    for method, score, semantic_rank in zip(selected, semantic_scores, semantic_ranks):
        item = by_index[int(method.method_index)]
        method_terms = set(split_identifier(" ".join((method.name, method.qualname, method.signature, *method.identifiers))))
        exact = sum(1 for token in evidence_symbols if token in method_terms)
        item["semantic_score"] = float(score)
        item["semantic_rank"] = int(semantic_rank)
        item["exact_symbol_matches"] = int(exact)
        item["identity_symbol_matches"] = int(exact)
        item["rrf_score"] = (
            1.0 / (FUNCTION_RRF_OFFSET + int(item["v5_rank"]))
            + 1.0 / (FUNCTION_RRF_OFFSET + int(semantic_rank))
        )
        item["hierarchical_rrf_score"] = item["rrf_score"]
        item["fusion_score"] = (
            item["rrf_score"]
            + COMPACT_WEIGHTS["exact_symbol"] * min(3, exact)
            + COMPACT_WEIGHTS["behavior"] * float(item.get("behavior_score_norm", 0.0))
            + COMPACT_WEIGHTS["file_prior"] * float(item.get("file_prior_norm", 0.0))
        )
    global_order = sorted(
        base,
        key=lambda item: (
            -float(item["fusion_score"]),
            int(item["v5_rank"]),
            int(item["semantic_rank"]),
            str(item["file"]),
            int(item["start"]),
            str(item["label"]),
        ),
    )
    global_rank = {int(item["method_index"]): rank for rank, item in enumerate(global_order, 1)}
    by_file: dict[str, list[dict]] = {}
    for item in base:
        by_file.setdefault(str(item["file"]), []).append(item)
    ranked_files = sorted(
        by_file,
        key=lambda name: (-max(float(item.get("file_prior_norm", 0.0)) for item in by_file[name]), name),
    )
    file_rank = {name: rank for rank, name in enumerate(ranked_files, 1)}
    local_rank: dict[int, int] = {}
    for items in by_file.values():
        local = sorted(items, key=lambda item: (-float(item["fusion_score"]), global_rank[int(item["method_index"])], str(item["label"])))
        local_rank.update({int(item["method_index"]): rank for rank, item in enumerate(local, 1)})
    ordered = sorted(
        base,
        key=lambda item: (
            global_rank[int(item["method_index"])] ** 2
            * file_rank[str(item["file"])]
            * local_rank[int(item["method_index"])],
            global_rank[int(item["method_index"])],
            str(item["label"]),
        ),
    )
    for rank, item in enumerate(ordered, 1):
        item["coarse_rank"] = rank
        item["hierarchical_file_rank"] = file_rank[str(item["file"])]
        item["hierarchical_local_rank"] = local_rank[int(item["method_index"])]
    return ordered


def call_model(client: OpenAI, model: str, prompt: str) -> tuple[str, dict]:
    last_error: Exception | None = None
    for attempt in range(1, 4):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "Return the requested EVIDENCE line first. Do not put analysis before it."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0,
                max_completion_tokens=384,
                extra_body={"enable_thinking": False, "thinking_budget": 0},
            )
            usage = response.usage.model_dump() if response.usage else {}
            return response.choices[0].message.content or "", usage
        except Exception as exc:
            last_error = exc
            if attempt < 3:
                time.sleep(2 ** attempt)
    raise RuntimeError(f"model call failed after retries: {last_error}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--file-rerank-records", type=Path, required=True)
    parser.add_argument("--analysis-root", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--api-base-url", required=True)
    parser.add_argument("--model", default="qwen3.8-flash")
    parser.add_argument("--instance-id", action="append")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set")
    dataset = {row["instance_id"]: row for row in read_jsonl(args.dataset)}
    file_rows = {row["instance_id"]: row for row in read_jsonl(args.file_rerank_records)}
    selected = [key for key in dataset if key in file_rows]
    if args.instance_id:
        selected = [key for key in selected if key in set(args.instance_id)]
    if args.limit:
        selected = selected[:args.limit]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records_path = args.output_dir / "records.jsonl"
    completed: dict[str, dict] = {}
    if args.resume and records_path.exists():
        completed = {row["instance_id"]: row for row in read_jsonl(records_path)}
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"], base_url=args.api_base_url, timeout=180.0, max_retries=0)

    for position, instance_id in enumerate(selected, 1):
        if instance_id in completed and not completed[instance_id].get("model_error"):
            print(f"[{position}/{len(selected)}] resume {instance_id}", flush=True)
            continue
        row = dataset[instance_id]
        file_row = file_rows[instance_id]
        destination = args.output_dir / instance_id
        destination.mkdir(parents=True, exist_ok=True)
        usage: dict = {}
        raw = ""
        model_error = None
        evidence: dict = {"mode": "other", "symbols": [], "concepts": [], "roles": [], "parse_mode": "none"}
        try:
            with gzip.open(args.analysis_root / instance_id / "graph_bundle.json.gz", "rt", encoding="utf-8") as handle:
                bundle = json.load(handle)
            repository = args.repo_root / "_c" / str(row["base_commit"])
            methods = hydrate_methods(bundle, repository)
            relations = relations_from_bundle(bundle)
            file_order = list(file_row.get("file_order") or file_row.get("model_order") or [])
            if not file_order:
                file_order = list(file_row.get("file_top10") or [])
            prompt = build_prompt(str(row["problem_statement"]))
            (destination / "seed_prompt.txt").write_text(prompt, encoding="utf-8")
            client_raw, usage = call_model(client, args.model, prompt)
            raw = client_raw
            (destination / "seed_response.txt").write_text(raw, encoding="utf-8")
            evidence = parse_evidence(raw, str(row["problem_statement"]))
            write_json(destination / "seed_evidence.json", evidence)
            ranked = semantic_rerank(methods, str(row["problem_statement"]), file_order, relations, evidence)
            gold = map_gold(methods, str(row.get("patch", "")))["gold_methods"]
            labels = [str(item["label"]) for item in ranked]
            result = {
                "version": VERSION,
                "instance_id": instance_id,
                "model": args.model,
                "gold_methods": sorted(gold),
                "file_topk": file_order[:10],
                "file_model_order": file_order,
                "function_space_size": len(ranked),
                "ranking_architecture": "hierarchical-compact-v1-java-adapted",
                "semantic_evidence": evidence,
                "semantic_query_size": len(evidence_query(evidence)),
                "ranked_candidates": ranked,
                "metrics": metrics(labels, gold),
                "file_model_error": file_row.get("model_error"),
                "model_error": None,
                "input_tokens": int(usage.get("prompt_tokens", 0) or 0),
                "output_tokens": int(usage.get("completion_tokens", 0) or 0),
                "total_tokens": int(usage.get("total_tokens", 0) or 0),
            }
        except Exception as exc:
            model_error = f"{type(exc).__name__}: {exc}"
            # Preserve a usable static record if only the seed call/parser failed.
            try:
                with gzip.open(args.analysis_root / instance_id / "graph_bundle.json.gz", "rt", encoding="utf-8") as handle:
                    bundle = json.load(handle)
                repository = args.repo_root / "_c" / str(row["base_commit"])
                methods = hydrate_methods(bundle, repository)
                relations = relations_from_bundle(bundle)
                file_order = list(file_row.get("file_order") or file_row.get("model_order") or file_row.get("file_top10") or [])
                ranked = rank_functions(methods, str(row["problem_statement"]), file_order, relations)
                gold = map_gold(methods, str(row.get("patch", "")))["gold_methods"]
            except Exception:
                ranked, gold, file_order = [], [], []
            result = {
                "version": VERSION,
                "instance_id": instance_id,
                "model": args.model,
                "gold_methods": sorted(gold),
                "file_topk": file_order[:10],
                "file_model_order": file_order,
                "function_space_size": len(ranked),
                "ranking_architecture": "hierarchical-compact-v1-java-adapted-fallback",
                "semantic_evidence": evidence,
                "semantic_query_size": len(evidence_query(evidence)),
                "ranked_candidates": ranked,
                "metrics": metrics([str(item["label"]) for item in ranked], gold),
                "file_model_error": file_row.get("model_error"),
                "model_error": model_error,
                "input_tokens": int(usage.get("prompt_tokens", 0) or 0),
                "output_tokens": int(usage.get("completion_tokens", 0) or 0),
                "total_tokens": int(usage.get("total_tokens", 0) or 0),
            }
            (destination / "seed_response.txt").write_text(raw, encoding="utf-8")
            write_json(destination / "seed_evidence.json", evidence)
        write_json(destination / "result.json", result)
        completed[instance_id] = result
        ordered = [completed[key] for key in selected if key in completed]
        records_path.write_text("".join(json.dumps(value, ensure_ascii=False) + "\n" for value in ordered), encoding="utf-8")
        evaluable = [value for value in ordered if value.get("gold_methods")]
        summary = {
            "version": VERSION,
            "requested_instances": len(selected),
            "completed": len(ordered),
            "evaluable": len(evaluable),
            "model_errors": sum(bool(value.get("model_error")) for value in ordered),
            "api_calls": sum(not bool(value.get("model_error")) for value in ordered),
            "input_tokens": sum(value.get("input_tokens", 0) for value in ordered),
            "output_tokens": sum(value.get("output_tokens", 0) for value in ordered),
            "total_tokens": sum(value.get("total_tokens", 0) for value in ordered),
        }
        for cutoff in (1, 3, 5, 10, 20, 30):
            count = sum(int(value.get("metrics", {}).get(f"top{cutoff}", 0)) for value in evaluable)
            summary[f"top{cutoff}"] = count
            summary[f"accuracy_top{cutoff}"] = count / len(evaluable) if evaluable else 0.0
        write_json(args.output_dir / "summary.json", summary)
        print(
            f"[{position}/{len(selected)}] {instance_id} functions={len(result.get('ranked_candidates', []))} "
            f"T1={result['metrics']['top1']} T10={result['metrics']['top10']} "
            f"tokens={result['total_tokens']} error={bool(result.get('model_error'))}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
