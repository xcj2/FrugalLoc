#!/usr/bin/env python3
"""Java function Top-30 -> model Top-10 reranker for the current pipeline."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path

from openai import OpenAI


VERSION = "java-function-qwen-current-v1"
CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
THROW_RE = re.compile(r"\bthrow\s+new\s+([A-Za-z_][A-Za-z0-9_]*)")
STOP_CALLS = {"if", "for", "while", "switch", "catch", "return", "throw", "new", "super", "this"}


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def graph_relations(bundle: dict) -> dict[str, dict[int, set[int]]]:
    edges = bundle.get("repository_graph", {}).get("edges", {})
    result: dict[str, dict[int, set[int]]] = {"calls": defaultdict(set), "called_by": defaultdict(set), "overrides": defaultdict(set)}
    for pair in edges.get("calls", []):
        if len(pair) == 2:
            source, target = map(int, pair)
            result["calls"][source].add(target)
            result["called_by"][target].add(source)
    for pair in edges.get("overrides", []):
        if len(pair) == 2:
            result["overrides"][int(pair[0])].add(int(pair[1]))
    return result


def card_text(item: dict, candidate_id: str, source: str, graph: dict, relations: dict[str, dict[int, set[int]]], panel_ids: dict[int, str], rank: int) -> str:
    index = int(item["method_index"])
    nodes = graph.get("nodes", [])
    text_map = graph.get("statement_text", {})
    defs = graph.get("definitions", {})
    uses = graph.get("uses", {})
    kinds = {str(node[0]) for node in nodes}
    ast_roles = []
    if any("if" in kind or "switch" in kind or "conditional" in kind for kind in kinds):
        ast_roles.append("branch")
    if "throw_statement" in kinds:
        ast_roles.append("raises")
    if "return_statement" in kinds:
        ast_roles.append("returns")
    if any("assignment" in kind or "update" in kind for kind in kinds):
        ast_roles.append("writes-local")
    if relations["calls"].get(index):
        ast_roles.append("calls")
    if not ast_roles:
        ast_roles.append("other")
    reads = list(dict.fromkeys(value for values in uses.values() for value in values))[:4]
    writes = list(dict.fromkeys(value for values in defs.values() for value in values))[:4]
    calls = [name for name in dict.fromkeys(CALL_RE.findall(source)) if name.lower() not in STOP_CALLS][:4]
    throws = list(dict.fromkeys(THROW_RE.findall(source)))[:3]
    behavior_parts: list[str] = []
    for node_id, node in enumerate(nodes):
        kind = str(node[0])
        text = str(text_map.get(str(node_id), "")).replace("\n", " ").strip()
        if not text:
            continue
        if kind in {"if_statement", "switch_statement", "switch_expression", "throw_statement", "return_statement", "assignment_expression"}:
            prefix = "guard" if "if" in kind or "switch" in kind else "exit" if "return" in kind or "throw" in kind else "effect"
            behavior_parts.append(f"{prefix}:{text[:150]}")
        if len(behavior_parts) >= 3:
            break
    calls_to = [panel_ids[target] for target in sorted(relations["calls"].get(index, ())) if target in panel_ids][:4]
    called_by = [panel_ids[target] for target in sorted(relations["called_by"].get(index, ())) if target in panel_ids][:4]
    signature = str(item.get("signature") or item.get("qualname") or "")
    lines = int(item.get("end", 0)) - int(item.get("start", 0)) + 1
    return (
        f"{candidate_id}|fn={item.get('label')}|sig={signature[:180]}|"
        f"loc={item.get('start')}-{item.get('end')}|lines={lines}|role=other|"
        f"ast={','.join(ast_roles)}|exceptions={','.join(throws) or '-'}|"
        f"local_calls={','.join(calls) or '-'}|read={','.join(reads) or '-'}|"
        f"write={','.join(writes) or '-'}|calls>{','.join(calls_to) or '-'}|"
        f"caller>{','.join(called_by) or '-'}|override>{','.join(panel_ids[t] for t in sorted(relations['overrides'].get(index, ())) if t in panel_ids) or '-'}|"
        f"candidate_rank={rank}|behavior={' ; '.join(behavior_parts) or '-'}"
    )


def build_prompt(issue: str, cards: list[str], candidate_ids: list[str]) -> str:
    return f"""Rank candidates for FUNCTION-LEVEL fault localization.

Issue:
{issue}

These are the exact shortlisted Java functions. Rank only these candidate IDs.
The goal is to identify the smallest local repair site, not merely the function
named in the issue or traceback.

Apply this counterfactual test: if only this function were edited, could the
reported behavior be fixed? Prefer the function whose guard, state change,
exception policy, fallback, or return value controls the failure. Distinguish
it from a caller, wrapper, formatter, or helper whose own contract is correct.
`candidate_rank` is only a soft prior; concrete Issue-aligned behavior and
call/data evidence can override it. Reason internally and do not output an
analysis trace.

Return ONLY JSON with exactly {min(10, len(candidate_ids))} distinct IDs in descending likelihood:
{{"ranked_candidate_ids":["C01", "C02", ...]}}

TOP-{len(candidate_ids)} FUNCTION CARDS:
{chr(10).join(cards)}
"""


def parse_ids(raw: str, valid: set[str]) -> list[str]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.I | re.S)
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.S)
        if not match:
            raise ValueError("no JSON object in model response")
        payload = json.loads(match.group(0))
    values = payload.get("ranked_candidate_ids", []) if isinstance(payload, dict) else []
    result: list[str] = []
    for value in values:
        value = str(value).upper()
        if value in valid and value not in result:
            result.append(value)
    if len(result) < min(5, len(valid)):
        raise ValueError(f"only {len(result)} valid candidate IDs returned")
    return result


def usage_dict(value: object) -> dict:
    if value is None:
        return {}
    if hasattr(value, "model_dump"):
        return value.model_dump()
    return value if isinstance(value, dict) else {}


def call_model(client: OpenAI, model: str, prompt: str, valid: set[str]) -> tuple[list[str], dict, str]:
    last_error: Exception | None = None
    for attempt in range(1, 4):
        raw = ""
        try:
            stream = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "Return concise valid JSON only. Use only supplied function-level evidence."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0,
                max_completion_tokens=768,
                response_format={"type": "json_object"},
                extra_body={"enable_thinking": False, "thinking_budget": 0},
                stream=True,
                stream_options={"include_usage": True},
            )
            parts: list[str] = []
            usage: dict = {}
            for chunk in stream:
                if chunk.choices and isinstance(chunk.choices[0].delta.content, str):
                    parts.append(chunk.choices[0].delta.content)
                if getattr(chunk, "usage", None):
                    usage = usage_dict(chunk.usage)
            raw = "".join(parts)
            return parse_ids(raw, valid), usage, raw
        except Exception as exc:
            last_error = exc
            if attempt < 3:
                time.sleep(2 ** attempt)
    raise RuntimeError(f"model call failed after retries: {last_error}")


def hit(order: list[str], labels: dict[str, str], gold: set[str], cutoff: int) -> int:
    return int(any(labels.get(identifier) in gold for identifier in order[:cutoff]))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--function-records", type=Path, required=True)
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
    stage = {row["instance_id"]: row for row in read_jsonl(args.function_records)}
    selected = [key for key in dataset if key in stage]
    if args.instance_id:
        wanted = set(args.instance_id)
        selected = [key for key in selected if key in wanted]
    if args.limit:
        selected = selected[:args.limit]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    completed: dict[str, dict] = {}
    records_path = args.output_dir / "records.jsonl"
    if args.resume and records_path.exists():
        completed = {row["instance_id"]: row for row in read_jsonl(records_path)}
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"], base_url=args.api_base_url, timeout=180.0, max_retries=0)

    for position, instance_id in enumerate(selected, 1):
        if instance_id in completed and not completed[instance_id].get("model_error"):
            print(f"[{position}/{len(selected)}] resume {instance_id}", flush=True)
            continue
        row = dataset[instance_id]
        stage_row = stage[instance_id]
        candidate_items = list(stage_row.get("ranked_candidates", []))[:30]
        with gzip.open(args.analysis_root / instance_id / "graph_bundle.json.gz", "rt", encoding="utf-8") as handle:
            bundle = json.load(handle)
        repo = args.repo_root / "_c" / str(row["base_commit"])
        source_cache: dict[str, str] = {}
        panel_ids = {int(item["method_index"]): f"C{rank:02d}" for rank, item in enumerate(candidate_items, 1)}
        relations = graph_relations(bundle)
        cards: list[str] = []
        for rank, item in enumerate(candidate_items, 1):
            file_name = str(item["file"])
            if file_name not in source_cache:
                path = repo / Path(file_name)
                source_cache[file_name] = path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""
            index = int(item["method_index"])
            graph = bundle["local_graphs"][index]
            cards.append(card_text(item, panel_ids[index], source_cache[file_name], graph, relations, panel_ids, rank))
        prompt = build_prompt(str(row["problem_statement"]), cards, list(panel_ids.values()))
        destination = args.output_dir / instance_id
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "function_ranking_prompt.txt").write_text(prompt, encoding="utf-8")
        ids: list[str] = []
        usage: dict = {}
        raw = ""
        model_error = None
        try:
            ids, usage, raw = call_model(client, args.model, prompt, set(panel_ids.values()))
        except Exception as exc:
            model_error = f"{type(exc).__name__}: {exc}"
        (destination / "function_ranking_response.txt").write_text(raw, encoding="utf-8")
        labels = {identifier: str(item["label"]) for index, item in enumerate(candidate_items, 1) for identifier in [f"C{index:02d}"]}
        final_ids = ids + [identifier for identifier in panel_ids.values() if identifier not in ids]
        gold = set(stage_row.get("gold_methods") or [])
        result = {
            "version": VERSION,
            "instance_id": instance_id,
            "model": args.model,
            "gold_methods": sorted(gold),
            "candidate_count": len(candidate_items),
            "model_output_count": len(ids),
            "model_order_ids": ids,
            "final_order_ids": final_ids,
            "final_order_labels": [labels[identifier] for identifier in final_ids],
            "model_error": model_error,
            "prompt_chars": len(prompt),
            "input_tokens": int(usage.get("prompt_tokens", 0)),
            "output_tokens": int(usage.get("completion_tokens", 0)),
            "total_tokens": int(usage.get("total_tokens", 0)),
            "metrics": {f"top{k}": hit(final_ids, labels, gold, k) for k in (1, 3, 5, 10)},
        }
        write_json(destination / "result.json", result)
        completed[instance_id] = result
        ordered = [completed[key] for key in selected if key in completed]
        (args.output_dir / "records.jsonl").write_text("".join(json.dumps(value, ensure_ascii=False) + "\n" for value in ordered), encoding="utf-8")
        evaluable = [value for value in ordered if value["gold_methods"]]
        summary = {
            "version": VERSION,
            "requested_instances": len(selected),
            "completed": len(ordered),
            "evaluable": len(evaluable),
            "model_errors": sum(bool(value.get("model_error")) for value in ordered),
            "api_calls": sum(not bool(value.get("model_error")) for value in ordered),
            "input_tokens": sum(value["input_tokens"] for value in ordered),
            "output_tokens": sum(value["output_tokens"] for value in ordered),
            "total_tokens": sum(value["total_tokens"] for value in ordered),
        }
        for cutoff in (1, 3, 5, 10):
            summary[f"top{cutoff}"] = sum(value["metrics"][f"top{cutoff}"] for value in evaluable)
            summary[f"accuracy_top{cutoff}"] = summary[f"top{cutoff}"] / len(evaluable) if evaluable else 0.0
        write_json(args.output_dir / "summary.json", summary)
        print(
            f"[{position}/{len(selected)}] {instance_id} model_n={len(ids)} "
            f"T1={result['metrics']['top1']} T10={result['metrics']['top10']} "
            f"tokens={result['total_tokens']} error={bool(model_error)}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
