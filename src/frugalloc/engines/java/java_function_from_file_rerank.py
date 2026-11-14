#!/usr/bin/env python3
"""Build Java function candidates from model-ranked File Top-10.

The prior static run intentionally used static File Top-10.  This adapter
reuses its language-neutral graph bundles and source snapshots, then reranks
functions in the *model* File Top-10 so the next function stages receive the
same hierarchical scope as the current Python pipeline.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path

from java_current_static import (
    JavaCallable,
    JavaStatement,
    average_precision,
    explicit_symbols,
    issue_modes,
    map_gold,
    metrics,
    rank_functions,
    render_code_images,
    render_relation_image,
    split_identifier,
)


CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
PACKAGE_RE = re.compile(r"(?m)^\s*package\s+([A-Za-z_][A-Za-z0-9_.]*)\s*;")
CALL_STOP = {"if", "for", "while", "switch", "catch", "return", "throw", "new", "super", "this"}


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def relations_from_bundle(bundle: dict) -> dict[str, list[set[int]]]:
    count = len(bundle["methods"])
    relations = {name: [set() for _ in range(count)] for name in (
        "calls", "callers", "overrides", "field_producers", "field_consumers"
    )}
    edges = bundle.get("repository_graph", {}).get("edges", {})
    for name in ("calls", "overrides", "field_producers"):
        for pair in edges.get(name, []):
            if len(pair) != 2:
                continue
            source, target = int(pair[0]), int(pair[1])
            if 0 <= source < count and 0 <= target < count:
                relations[name][source].add(target)
                if name == "calls":
                    relations["callers"][target].add(source)
                elif name == "field_producers":
                    relations["field_consumers"][target].add(source)
    return relations


def hydrate_methods(bundle: dict, repository: Path) -> list[JavaCallable]:
    source_cache: dict[str, str] = {}
    methods: list[JavaCallable] = []
    local_graphs = bundle["local_graphs"]
    for index, item in enumerate(bundle["methods"]):
        file_name = str(item["file"])
        if file_name not in source_cache:
            path = repository / Path(file_name)
            source_cache[file_name] = path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""
        source_text = source_cache[file_name]
        source_lines = source_text.splitlines()
        start = int(item.get("start", 1))
        end = int(item.get("end", start))
        source = "\n".join(source_lines[max(0, start - 1): min(len(source_lines), end)])
        label = str(item["label"])
        qualname = str(item.get("qualname") or label.split("::", 1)[-1].split("(", 1)[0])
        class_name, _, method_name = qualname.rpartition(".")
        if not class_name:
            class_name, method_name = qualname, qualname
        package_match = PACKAGE_RE.search(source_text)
        graph = local_graphs[index]
        statements: list[JavaStatement] = []
        statement_text = graph.get("statement_text", {})
        definitions = graph.get("definitions", {})
        uses = graph.get("uses", {})
        for node_id, node in enumerate(graph.get("nodes", [])):
            kind, node_start, node_end, parent = node
            statements.append(JavaStatement(
                node_id=node_id,
                kind=str(kind),
                start=int(node_start),
                end=int(node_end),
                text=str(statement_text.get(str(node_id), "")),
                definitions=tuple(str(value) for value in definitions.get(str(node_id), [])),
                uses=tuple(str(value) for value in uses.get(str(node_id), [])),
                control_parent=int(parent),
            ))
        calls = []
        for call in CALL_RE.findall(source):
            if call.lower() not in CALL_STOP and call != method_name and call not in calls:
                calls.append(call)
        identifiers = tuple(dict.fromkeys(split_identifier(label + " " + source)))
        reads = tuple(dict.fromkeys(value for statement in statements for value in statement.uses))
        writes = tuple(dict.fromkeys(value for statement in statements for value in statement.definitions))
        roles = tuple(sorted({
            "RETURN" if statement.kind == "return_statement" else
            "THROW" if statement.kind == "throw_statement" else
            "CONDITION" if "if" in statement.kind or "switch" in statement.kind else
            "ASSIGN" if "assignment" in statement.kind else ""
            for statement in statements
            if statement.kind in {"return_statement", "throw_statement"}
            or "if" in statement.kind or "switch" in statement.kind or "assignment" in statement.kind
        } - {""}))
        methods.append(JavaCallable(
            method_index=index,
            label=label,
            file=file_name,
            package=package_match.group(1) if package_match else "",
            class_name=class_name,
            qualname=qualname,
            name=method_name,
            signature=str(item.get("signature") or method_name + "()"),
            parameter_types=(),
            return_type="",
            start=start,
            end=end,
            source=source,
            documentation="",
            modifiers=(),
            annotations=(),
            identifiers=identifiers,
            calls=tuple(calls),
            field_reads=reads,
            field_writes=writes,
            throws=tuple(),
            roles=roles,
            statements=statements,
        ))
    return methods


def summarize(records: list[dict], total: int) -> dict:
    evaluable = [row for row in records if row["gold_methods"]]
    summary = {
        "version": "java-function-from-model-file-top10-v1",
        "requested_instances": total,
        "completed": len(records),
        "evaluable": len(evaluable),
        "model_file_errors": sum(bool(row.get("file_model_error")) for row in records),
        "function_space_size_total": sum(int(row["function_space_size"]) for row in records),
    }
    for cutoff in (1, 3, 5, 10, 20, 30):
        count = sum(int(row["metrics"][f"top{cutoff}"]) for row in evaluable)
        summary[f"top{cutoff}"] = count
        summary[f"accuracy_top{cutoff}"] = count / len(evaluable) if evaluable else 0.0
    return summary


def write_outputs(output_dir: Path, selected: list[str], completed: dict[str, dict]) -> None:
    ordered = [completed[key] for key in selected if key in completed]
    (output_dir / "function_records.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in ordered), encoding="utf-8"
    )
    (output_dir / "records.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in ordered), encoding="utf-8"
    )
    write_json(output_dir / "summary.json", summarize(ordered, len(selected)))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--file-rerank-records", type=Path, required=True)
    parser.add_argument("--analysis-root", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--instance-id", action="append")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    dataset = {row["instance_id"]: row for row in read_jsonl(args.dataset)}
    file_rows = {row["instance_id"]: row for row in read_jsonl(args.file_rerank_records)}
    selected = [key for key in dataset if key in file_rows]
    if args.instance_id:
        wanted = set(args.instance_id)
        selected = [key for key in selected if key in wanted]
    if args.limit:
        selected = selected[: args.limit]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    completed: dict[str, dict] = {}
    records_path = args.output_dir / "records.jsonl"
    if args.resume and records_path.exists():
        completed = {row["instance_id"]: row for row in read_jsonl(records_path)}

    for position, instance_id in enumerate(selected, 1):
        if instance_id in completed:
            print(f"[{position}/{len(selected)}] resume {instance_id}", flush=True)
            continue
        row = dataset[instance_id]
        file_row = file_rows[instance_id]
        repository = args.repo_root / "_c" / str(row["base_commit"])
        with gzip.open(args.analysis_root / instance_id / "graph_bundle.json.gz", "rt", encoding="utf-8") as handle:
            bundle = json.load(handle)
        methods = hydrate_methods(bundle, repository)
        relations = relations_from_bundle(bundle)
        file_order = list(file_row.get("file_order") or file_row.get("model_order") or [])
        if not file_order:
            file_order = list(file_row.get("file_top10") or [])
        function_candidates = rank_functions(methods, str(row["problem_statement"]), file_order, relations)
        gold = map_gold(methods, str(row.get("patch", "")))
        labels = [str(item["label"]) for item in function_candidates]
        instance_dir = args.output_dir / instance_id
        instance_dir.mkdir(parents=True, exist_ok=True)
        image_dir = instance_dir / "images"
        code_images = render_code_images(methods, function_candidates, image_dir)
        relation_image = render_relation_image(methods, function_candidates, relations, image_dir)
        record = {
            "version": "java-function-from-model-file-top10-v1",
            "instance_id": instance_id,
            "gold_methods": gold["gold_methods"],
            "file_topk": file_order[:10],
            "file_model_order": file_order,
            "function_space_size": len(function_candidates),
            "ranking_architecture": "hierarchical-compact-v2",
            "fusion_weights": {
                "semantic_score": 0.0, "exact_symbol": 0.014, "identity_symbol": 0.0,
                "behavior": 0.024, "file_prior": 0.044, "relation": 0.0,
                "issue_score": 0.0, "local_statement": 0.0, "semantic_neighbor": 0.0,
            },
            "ranked_candidates": function_candidates,
            "metrics": metrics(labels, gold["gold_methods"]),
            "file_model_error": file_row.get("model_error"),
            "code_image_paths": code_images,
            "relation_image_path": relation_image,
        }
        audit = {
            "instance_id": instance_id,
            "repo": row["repo"],
            "base_commit": row["base_commit"],
            "gold_mapping": gold,
            "file_model": {
                "model_output_count": file_row.get("model_output_count"),
                "top10": file_row.get("file_top10", file_order[:10]),
                "model_error": file_row.get("model_error"),
            },
            "file_top10": file_order[:10],
            "function_space_size": len(function_candidates),
            "function_metrics": record["metrics"],
            "code_image_paths": code_images,
            "relation_image_path": relation_image,
        }
        write_json(instance_dir / "function_static_record.json", record)
        write_json(instance_dir / "result.json", audit)
        completed[instance_id] = record
        write_outputs(args.output_dir, selected, completed)
        print(
            f"[{position}/{len(selected)}] {instance_id} files=10 functions={len(function_candidates)} "
            f"T1={record['metrics']['top1']} T10={record['metrics']['top10']} T30={record['metrics']['top30']}",
            flush=True,
        )
    write_outputs(args.output_dir, selected, completed)
    print(json.dumps(summarize([completed[key] for key in selected if key in completed], len(selected)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
