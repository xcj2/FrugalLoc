#!/usr/bin/env python3
"""One-call, strict file-level evidence-grid reranking for SWE-bench Lite.

This variant keeps V1's frozen Top50 file pool and opaque candidate IDs.  It
does not expose methods, source excerpts, statements, or lower-level graph
edges.  The only change is how file-level evidence is presented to the single
LLM ranking call: exact issue anchors, directed imports between candidates,
and factual module structure replace generic lexical word lists.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from collections import Counter
from pathlib import Path

import httpx
from openai import OpenAI

from swebench_file_v30a_clean_evidence import STOPWORDS
from swebench_file_v30b_source_context import structure_compress_issue
from swebench_fileonly_llm_rerank_v1 import (
    hit,
    load_candidates,
    load_dataset,
    opaque_file_ids,
    usage_dict,
)
from swebench_fileonly_static_v1 import import_graph
from swebench_program_graph_v11 import load_bundle
from swebench_stage1_multilevel_v25 import MODEL, first_json


VERSION = "swebench-fileonly-evidence-grid-v2-one-call"
IDENTIFIER_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{2,}\b")
EXCEPTION_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*(?:Error|Exception)\b")
PATH_RE = re.compile(r"\b(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+\.py\b")


def normalize_term(value: str) -> str:
    return value.strip().strip("`'\" ").replace("\\", "/")


def useful_term(value: str) -> bool:
    lowered = value.lower()
    if len(value) < 3 or len(value) > 96 or lowered in STOPWORDS:
        return False
    return lowered not in {"python", "none", "true", "false", "import", "return"}


def issue_anchors(problem: str) -> list[str]:
    """Extract high-information Issue entities without inspecting code bodies."""
    values: list[str] = []
    values.extend(normalize_term(value) for value in re.findall(r"`([^`]+)`", problem))
    values.extend(normalize_term(value) for value in re.findall(r"['\"]([A-Za-z_][A-Za-z0-9_./-]{2,})['\"]", problem))
    values.extend(normalize_term(value) for value in PATH_RE.findall(problem))
    values.extend(EXCEPTION_RE.findall(problem))
    for value in IDENTIFIER_RE.findall(problem):
        if "_" in value or any(char.isupper() for char in value):
            values.append(value)
    result: list[str] = []
    for value in values:
        if useful_term(value) and value.lower() not in {item.lower() for item in result}:
            result.append(value)
    # Exact identifiers and quoted API fragments are more diagnostic than
    # ordinary prose, so a compact cap intentionally retains their order.
    return result[:28]


def anchored_files(
    repository: Path,
    commit: str,
    candidates: list[str],
    anchors: list[str],
) -> dict[str, list[str]]:
    """Return exact Issue anchors found in complete candidate files at base commit."""
    evidence: dict[str, list[str]] = {name: [] for name in candidates}
    if not anchors:
        return evidence
    command = ["git", "-C", str(repository), "grep", "-n", "-I", "-i", "-F"]
    for anchor in anchors:
        command.extend(("-e", anchor))
    command.extend((commit, "--", *candidates))
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return evidence
    prefix = f"{commit}:"
    lowered = [(anchor, anchor.lower()) for anchor in anchors]
    for line in completed.stdout.splitlines():
        if not line.startswith(prefix):
            continue
        pieces = line[len(prefix):].split(":", 2)
        if len(pieces) != 3:
            continue
        file_name, _line_number, source = pieces
        if file_name not in evidence:
            continue
        source_lower = source.lower()
        for anchor, anchor_lower in lowered:
            if anchor_lower in source_lower and anchor not in evidence[file_name]:
                evidence[file_name].append(anchor)
    return evidence


def path_facts(file_name: str, retrieval_evidence: dict) -> list[str]:
    facts = retrieval_evidence["path_module_anchor"].get(file_name, [])
    normalized: list[str] = []
    for fact in facts:
        fact = str(fact).replace("configured-module:", "configured module: ").replace("title-path:", "title path: ")
        fact = fact.replace("basename:", "basename: ").replace("module:", "module: ")
        if fact not in normalized:
            normalized.append(fact)
    return normalized[:3]


def structural_facts(file_name: str, adjacency: dict[str, list[tuple[str, float, str]]]) -> list[str]:
    facts: list[str] = []
    basename = Path(file_name).name
    if basename == "__init__.py":
        facts.append("package initializer")
    edges = adjacency.get(file_name, [])
    incoming = sum(1 for _target, _weight, relation in edges if relation == "imported-by")
    outgoing = sum(1 for _target, _weight, relation in edges if relation == "imports")
    if incoming >= 12:
        facts.append(f"high import fan-in ({incoming})")
    elif incoming >= 6:
        facts.append(f"shared dependency ({incoming} importers)")
    if outgoing >= 12:
        facts.append(f"high import fan-out ({outgoing})")
    return facts


def candidate_relations(
    file_name: str,
    adjacency: dict[str, list[tuple[str, float, str]]],
    file_to_id: dict[str, str],
    direct_anchors: dict[str, list[str]],
) -> list[str]:
    relations: list[tuple[int, str]] = []
    for target, _weight, relation in adjacency.get(file_name, []):
        if target not in file_to_id:
            continue
        direction = "imports" if relation == "imports" else "is imported by"
        priority = 1 if direct_anchors.get(target) else 0
        relations.append((priority, f"{direction} {file_to_id[target]}"))
    return [value for _priority, value in sorted(relations, reverse=True)[:3]]


def card(
    identifier: str,
    file_name: str,
    retrieval_evidence: dict,
    adjacency: dict[str, list[tuple[str, float, str]]],
    file_to_id: dict[str, str],
    direct_anchors: dict[str, list[str]],
) -> str:
    lines = [f"{identifier} | file: {file_name}"]
    path = path_facts(file_name, retrieval_evidence)
    direct = direct_anchors.get(file_name, [])
    relations = candidate_relations(file_name, adjacency, file_to_id, direct_anchors)
    structure = structural_facts(file_name, adjacency)
    if path:
        lines.append("  path/module evidence: " + "; ".join(path))
    if direct:
        lines.append("  exact Issue anchors found in file: " + ", ".join(direct[:6]))
    if relations:
        lines.append("  candidate import relations: " + "; ".join(relations))
    if structure:
        lines.append("  structural facts: " + "; ".join(structure))
    if len(lines) == 1:
        lines.append("  evidence: no direct anchor; retained by independent static retrieval")
    return "\n".join(lines)


def build_prompt(issue: str, anchors: list[str], cards: list[str], identifiers: list[str]) -> str:
    return f"""Rank a fixed candidate set of repository files by patch responsibility.

Issue:
{issue}

High-information Issue anchors (these are extracted from quoted APIs, paths,
exceptions, and code-like identifiers, not a ranking):
{', '.join(anchors) if anchors else 'No explicit code-like anchor extracted.'}

Candidate file evidence:
{chr(10).join(cards)}

This is strictly file-level localization. The evidence does not include
function names, function bodies, source excerpts, statements, or test
coverage. Find the file that most likely owns the smallest correct patch:
the implementation of the faulty parsing, validation, state, exception, or
configuration behavior. A dependency relation proves connection, not fault
ownership. Do not favor a caller, wrapper, package initializer, registry, or
high-fan-in utility merely because it is related. Direct anchors are strong
evidence but their absence is not disqualifying.

Return JSON only in exactly this shape:
{{"top20":["F01","F02","F03","F04","F05","F06","F07","F08","F09","F10","F11","F12","F13","F14","F15","F16","F17","F18","F19","F20"],"top5_basis":{{"F01":"direct_anchor|path_module|dependency|semantic_context"}}}}
Return exactly 20 distinct IDs in descending likelihood. Include a one-label
basis for each of the first five IDs in top5_basis. Allowed IDs:
{','.join(identifiers)}
"""


def parse_order(payload: dict, valid_ids: set[str]) -> list[str]:
    order: list[str] = []
    for value in payload.get("top20", []):
        identifier = str(value).upper()
        if identifier in valid_ids and identifier not in order:
            order.append(identifier)
    if len(order) < 5:
        raise ValueError(f"Expected at least five valid IDs, received {len(order)}")
    return order


def call_model(client: OpenAI, model: str, prompt: str, valid_ids: set[str]) -> tuple[list[str], dict, str]:
    last_error: Exception | None = None
    for attempt in range(1, 4):
        try:
            stream = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "Return concise valid JSON only. Use only supplied file-level evidence."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0,
                max_completion_tokens=640,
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
            return parse_order(first_json(raw), valid_ids), usage, raw
        except Exception as exc:
            last_error = exc
            if attempt < 3:
                time.sleep(4 * attempt)
    raise RuntimeError(f"{type(last_error).__name__}: {last_error}")


def summarize(records: list[dict]) -> dict:
    return {
        "version": VERSION,
        "instances": len(records),
        "pool_hits": sum(record["pool_hit"] for record in records),
        **{f"top{k}": sum(record["metrics"][f"top{k}"] for record in records) for k in (1, 3, 5, 10, 20)},
        "model_errors": sum(bool(record.get("model_error")) for record in records),
        "average_tokens": {
            key: sum(record.get(key, 0) for record in records) / len(records) if records else 0.0
            for key in ("input_tokens", "output_tokens", "reasoning_tokens", "total_tokens")
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-records", type=Path, required=True)
    parser.add_argument("--baseline-records", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=Path("data/swebench_lite_test.jsonl"))
    parser.add_argument("--repository-cache", type=Path, default=Path(".cache/frugalloc/repos"))
    parser.add_argument("--graph-cache", type=Path, default=Path(".cache/frugalloc/graphs"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--api-base-url")
    parser.add_argument("--limit", type=int, help="Run only the first N selected Top1 misses.")
    parser.add_argument("--all-instances", action="store_true", help="Run all baseline instances instead of only baseline Top1 misses.")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    api_key = os.getenv("OPENAI_API_KEY")
    api_base = args.api_base_url or os.getenv("OPENAI_API_BASE") or os.getenv("OPENAI_BASE_URL")
    if not api_key or not api_base:
        raise RuntimeError("OPENAI_API_KEY and API base URL are required")
    client = OpenAI(api_key=api_key, base_url=api_base, timeout=240.0, max_retries=0, http_client=httpx.Client(timeout=240.0, trust_env=False))
    dataset = load_dataset(args.dataset)
    candidates = load_candidates(args.candidate_records)
    baseline = load_candidates(args.baseline_records)
    selected = list(baseline) if args.all_instances else [
        instance_id for instance_id, record in baseline.items() if not record["metrics"]["top1"]
    ]
    selected.sort()
    if args.limit is not None:
        selected = selected[:args.limit]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "selected_top1_misses.txt").write_text("\n".join(selected) + "\n", encoding="utf-8")
    records: list[dict] = []
    for position, instance_id in enumerate(selected, start=1):
        result_path = args.output_dir / instance_id / "result.json"
        if args.resume and result_path.exists():
            record = json.loads(result_path.read_text(encoding="utf-8"))
            if not record.get("model_error"):
                records.append(record)
                continue
        candidate = candidates[instance_id]
        top50 = candidate["candidate_topk"]
        file_ids = opaque_file_ids(instance_id, top50)
        file_to_id = {name: identifier for identifier, name in file_ids.items()}
        row = dataset[instance_id]
        issue, issue_mode = structure_compress_issue(str(row["problem_statement"]))
        anchors = issue_anchors(str(row["problem_statement"]))
        repository = args.repository_cache / str(row["repo"]).replace("/", "__")
        direct = anchored_files(repository, str(row["base_commit"]), top50, anchors)
        bundle = load_bundle(args.graph_cache / f"{instance_id}.pkl.gz")
        adjacency = import_graph(bundle)
        cards = [card(identifier, file_name, candidate["evidence"], adjacency, file_to_id, direct) for identifier, file_name in file_ids.items()]
        prompt = build_prompt(issue, anchors, cards, list(file_ids))
        result_path.parent.mkdir(parents=True, exist_ok=True)
        (result_path.parent / "file_ranking_prompt.txt").write_text(prompt, encoding="utf-8")
        usage: dict = {}
        raw = ""
        error: str | None = None
        try:
            ranked_ids, usage, raw = call_model(client, args.model, prompt, set(file_ids))
        except Exception as exc:
            ranked_ids = []
            error = f"{type(exc).__name__}: {exc}"
        (result_path.parent / "file_ranking_response.txt").write_text(raw, encoding="utf-8")
        model_order = [file_ids[identifier] for identifier in ranked_ids]
        final_order = [*model_order, *(name for name in top50 if name not in model_order)]
        gold = set(candidate["gold_files"])
        record = {
            "version": VERSION,
            "instance_id": instance_id,
            "gold_files": sorted(gold),
            "pool_hit": int(bool(gold.intersection(top50))),
            "file_order": final_order,
            "model_output_count": len(model_order),
            "model_error": error,
            "issue_mode": issue_mode,
            "anchors": anchors,
            "direct_anchor_files": sum(bool(values) for values in direct.values()),
            "input_tokens": int(usage.get("prompt_tokens", 0)),
            "output_tokens": int(usage.get("completion_tokens", 0)),
            "reasoning_tokens": int(usage.get("reasoning_tokens", 0)),
            "total_tokens": int(usage.get("total_tokens", 0)),
            "metrics": {f"top{k}": hit(final_order, gold, k) for k in (1, 3, 5, 10, 20)},
        }
        result_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        records.append(record)
        (args.output_dir / "records.jsonl").write_text("".join(json.dumps(value) + "\n" for value in records), encoding="utf-8")
        (args.output_dir / "summary.json").write_text(json.dumps(summarize(records), indent=2), encoding="utf-8")
        print(f"[{position}/{len(selected)}] {instance_id} T1={record['metrics']['top1']} T5={record['metrics']['top5']} tokens={record['total_tokens']} error={bool(error)}", flush=True)
    (args.output_dir / "records.jsonl").write_text("".join(json.dumps(value) + "\n" for value in records), encoding="utf-8")
    (args.output_dir / "summary.json").write_text(json.dumps(summarize(records), indent=2), encoding="utf-8")
    print(json.dumps(summarize(records), indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
