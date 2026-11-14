#!/usr/bin/env python3
"""Java code-image/graph reranker for the current localization pipeline.

The input is the function text stage's Top-10.  Java source-context images and
the candidate relation image are rendered from the language-neutral graph
bundle, then an OpenAI-compatible multimodal model returns a final Top-10.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import mimetypes
import os
import re
import time
from pathlib import Path

from openai import OpenAI

from java_function_from_file_rerank import hydrate_methods, relations_from_bundle
from java_current_static import render_code_images, render_relation_image


VERSION = "java-codegraph-qwen-current-v1"


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def image_data_url(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def important_statements(bundle: dict, method_index: int) -> list[str]:
    graph = bundle["local_graphs"][method_index]
    text_map = graph.get("statement_text", {})
    rows: list[str] = []
    for node_id, node in enumerate(graph.get("nodes", [])):
        kind, start, end, _parent = node
        if str(kind) not in {
            "if_statement", "switch_statement", "switch_expression",
            "throw_statement", "return_statement", "assignment_expression",
        }:
            continue
        text = str(text_map.get(str(node_id), "")).replace("\n", " ").strip()
        if text:
            rows.append(f"{kind}@{start}-{end}: {text[:180]}")
        if len(rows) >= 4:
            break
    return rows


def candidate_edges(
    bundle: dict, items: list[dict], id_by_index: dict[int, str]
) -> list[str]:
    edges = bundle.get("repository_graph", {}).get("edges", {})
    rendered: list[str] = []
    relation_names = (("calls", "calls"), ("overrides", "overrides"), ("field_producers", "data-flow"))
    allowed = set(id_by_index)
    for edge_name, label in relation_names:
        for pair in edges.get(edge_name, []):
            if len(pair) != 2:
                continue
            source, target = int(pair[0]), int(pair[1])
            if source in allowed and target in allowed:
                rendered.append(f"{id_by_index[source]} -{label}-> {id_by_index[target]}")
    return rendered


def build_cards(bundle: dict, items: list[dict]) -> tuple[list[str], list[str]]:
    id_by_index = {int(item["method_index"]): f"F{rank:02d}" for rank, item in enumerate(items, 1)}
    cards: list[str] = []
    for rank, item in enumerate(items, 1):
        method_index = int(item["method_index"])
        statements = important_statements(bundle, method_index)
        statement_text = " ; ".join(statements) if statements else "-"
        cards.append(
            f"F{rank:02d}|preliminary_rank={rank}|label={item.get('label')}|"
            f"file={item.get('file')}|signature={item.get('signature') or item.get('qualname')}|"
            f"lines={item.get('start')}-{item.get('end')}|"
            f"static_rank={item.get('coarse_rank', item.get('v5_rank', '-'))}|"
            f"behavior={statement_text}"
        )
    return cards, candidate_edges(bundle, items, id_by_index)


def build_prompt(issue: str, cards: list[str], edges: list[str]) -> str:
    edge_text = "\n".join(edges) if edges else "(no directed relation was found among these candidates)"
    return f"""Perform the final CODE-IMAGE AND RELATION-GRAPH review for Java fault localization.

Issue:
{issue}

The ten candidates below are exactly the function-text stage Top-10, in its
preliminary order. Candidate IDs F01--F10 match the headers in the attached
source-context images and the nodes in the attached relation image. The
preliminary order is only a hypothesis: use the concrete Java implementation,
line numbers, guards, state changes, exception policy, return values, and
directed relations to correct it when warranted. Do not invent evidence that
is not visible in the cards, images, or relation list.

Return ONLY JSON with exactly 10 distinct candidate IDs in descending
likelihood, plus a short evidence-grounded basis for the first candidate:
{{"ranked_candidate_ids":["F01", "F02", ...],
  "top1_basis":{{"candidate_id":"F01","reason":"one concise sentence citing an image line or relation"}}}}

FUNCTION CARDS:
{chr(10).join(cards)}

DIRECTED RELATIONS (same facts shown in the relation image):
{edge_text}
"""


def parse_response(raw: str, valid: set[str]) -> tuple[list[str], dict]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.I | re.S)
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.S)
        if not match:
            raise ValueError("no JSON object in model response")
        payload = json.loads(match.group(0))
    values = payload.get("ranked_candidate_ids", []) if isinstance(payload, dict) else []
    ranking: list[str] = []
    for value in values:
        candidate_id = str(value).upper()
        if candidate_id in valid and candidate_id not in ranking:
            ranking.append(candidate_id)
    if len(ranking) < min(5, len(valid)):
        raise ValueError(f"only {len(ranking)} valid candidate IDs returned")
    basis = payload.get("top1_basis", {}) if isinstance(payload, dict) else {}
    return ranking, basis if isinstance(basis, dict) else {}


def usage_dict(value: object) -> dict:
    if value is None:
        return {}
    if hasattr(value, "model_dump"):
        return value.model_dump()
    return value if isinstance(value, dict) else {}


def call_model(
    client: OpenAI, model: str, prompt: str, images: list[Path], valid: set[str]
) -> tuple[list[str], dict, str, dict]:
    last_error: Exception | None = None
    for attempt in range(1, 4):
        try:
            content: list[dict] = [{"type": "text", "text": prompt}]
            content.extend(
                {"type": "image_url", "image_url": {"url": image_data_url(path), "detail": "high"}}
                for path in images
            )
            stream = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "Return concise valid JSON only. Ground the ranking in the supplied Java cards and images."},
                    {"role": "user", "content": content},
                ],
                temperature=0,
                max_completion_tokens=1024,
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
            ranking, basis = parse_response(raw, valid)
            return ranking, basis, raw, usage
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
    parser.add_argument("--function-text-records", type=Path, required=True)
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
    text_rows = {row["instance_id"]: row for row in read_jsonl(args.function_text_records)}
    function_rows = {row["instance_id"]: row for row in read_jsonl(args.function_records)}
    selected = [key for key in dataset if key in text_rows and key in function_rows]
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
        text_row = text_rows[instance_id]
        function_row = function_rows[instance_id]
        destination = args.output_dir / instance_id
        destination.mkdir(parents=True, exist_ok=True)
        model_error = None
        raw = ""
        basis: dict = {}
        usage: dict = {}
        ranking_ids: list[str] = []
        try:
            candidates = list(function_row.get("ranked_candidates", []))[:30]
            by_static_id = {f"C{rank:02d}": item for rank, item in enumerate(candidates, 1)}
            preliminary_ids = list(text_row.get("model_order_ids") or text_row.get("final_order_ids", [])[:10])
            preliminary_ids = [value for value in preliminary_ids if value in by_static_id]
            for static_id in by_static_id:
                if len(preliminary_ids) >= 10:
                    break
                if static_id not in preliminary_ids:
                    preliminary_ids.append(static_id)
            preliminary_items = [by_static_id[value] for value in preliminary_ids[:10]]
            if not preliminary_items:
                raise ValueError("function text stage returned no usable candidates")
            with gzip.open(args.analysis_root / instance_id / "graph_bundle.json.gz", "rt", encoding="utf-8") as handle:
                bundle = json.load(handle)
            repository = args.repo_root / "_c" / str(row["base_commit"])
            methods = hydrate_methods(bundle, repository)
            relations = relations_from_bundle(bundle)
            image_dir = destination / "images"
            code_images = render_code_images(methods, preliminary_items, image_dir)
            relation_image = render_relation_image(methods, preliminary_items, relations, image_dir)
            images = [Path(path) for path in code_images] + [Path(relation_image)]
            cards, edges = build_cards(bundle, preliminary_items)
            prompt = build_prompt(str(row["problem_statement"]), cards, edges)
            (destination / "codegraph_prompt.txt").write_text(prompt, encoding="utf-8")
            valid = {f"F{rank:02d}" for rank in range(1, len(preliminary_items) + 1)}
            ranking_ids, basis, raw, usage = call_model(client, args.model, prompt, images, valid)
            final_ids = ranking_ids + [value for value in valid if value not in ranking_ids]
            # The set iteration above is not a stable fallback; replace it with
            # image order so malformed partial responses remain reproducible.
            final_ids = ranking_ids + [f"F{rank:02d}" for rank in range(1, len(preliminary_items) + 1) if f"F{rank:02d}" not in ranking_ids]
            labels = {f"F{rank:02d}": str(item["label"]) for rank, item in enumerate(preliminary_items, 1)}
            gold = set(function_row.get("gold_methods") or [])
            basis = dict(basis)
            if basis.get("candidate_id") in labels:
                basis["label"] = labels[basis["candidate_id"]]
            result = {
                "version": VERSION,
                "instance_id": instance_id,
                "model": args.model,
                "candidate_source": "function-text-top10",
                "candidate_count": len(preliminary_items),
                "preliminary_text_order_ids": preliminary_ids[:10],
                "candidate_ids": [f"F{rank:02d}" for rank in range(1, len(preliminary_items) + 1)],
                "model_order_ids": ranking_ids,
                "final_order_ids": final_ids,
                "final_order_labels": [labels[value] for value in final_ids],
                "gold_methods": sorted(gold),
                "top1_basis": basis,
                "model_error": None,
                "image_paths": [str(path.resolve()) for path in images],
                "prompt_chars": len(prompt),
                "input_tokens": int(usage.get("prompt_tokens", 0)),
                "output_tokens": int(usage.get("completion_tokens", 0)),
                "total_tokens": int(usage.get("total_tokens", 0)),
                "metrics": {f"top{k}": hit(final_ids, labels, gold, k) for k in (1, 3, 5, 10)},
            }
        except Exception as exc:
            result = {
                "version": VERSION,
                "instance_id": instance_id,
                "model": args.model,
                "gold_methods": sorted(set(function_row.get("gold_methods") or [])),
                "model_order_ids": [],
                "final_order_ids": [],
                "model_error": f"{type(exc).__name__}: {exc}",
                "input_tokens": int(usage.get("prompt_tokens", 0)),
                "output_tokens": int(usage.get("completion_tokens", 0)),
                "total_tokens": int(usage.get("total_tokens", 0)),
                "metrics": {f"top{k}": 0 for k in (1, 3, 5, 10)},
            }
        (destination / "codegraph_response.txt").write_text(raw, encoding="utf-8")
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
        for cutoff in (1, 3, 5, 10):
            summary[f"top{cutoff}"] = sum(value["metrics"][f"top{cutoff}"] for value in evaluable)
            summary[f"accuracy_top{cutoff}"] = summary[f"top{cutoff}"] / len(evaluable) if evaluable else 0.0
        write_json(args.output_dir / "summary.json", summary)
        print(
            f"[{position}/{len(selected)}] {instance_id} model_n={len(ranking_ids)} "
            f"T1={result['metrics']['top1']} T10={result['metrics']['top10']} "
            f"tokens={result['total_tokens']} error={bool(model_error)}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
