#!/usr/bin/env python3
"""LLM file reranking over the strict file-only Top50 candidate pool.

The model receives no function names, source code, statement slices, or
lower-level graph relations.  Every card contains only a file path, lexical
issue terms found somewhere in that complete file, and file-import evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import time
from pathlib import Path

import httpx
from openai import OpenAI

from swebench_file_v30b_source_context import structure_compress_issue
from swebench_stage1_multilevel_v25 import MODEL, first_json, usage_dict


VERSION = "swebench-fileonly-llm-rerank-v1"


def load_dataset(path: Path) -> dict[str, dict]:
    return {
        row["instance_id"]: row
        for row in (
            json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }


def load_candidates(path: Path) -> dict[str, dict]:
    return {
        row["instance_id"]: row
        for row in (
            json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }


def opaque_file_ids(instance_id: str, candidates: list[str]) -> dict[str, str]:
    """Use a stable shuffle so card position carries no retrieval-rank signal."""
    shuffled = sorted(
        candidates,
        key=lambda name: hashlib.sha256(f"{instance_id}|{name}".encode()).hexdigest(),
    )
    return {f"F{position:02d}": name for position, name in enumerate(shuffled, start=1)}


def clean_terms(values: list[str], limit: int = 4) -> list[str]:
    result: list[str] = []
    for value in values:
        value = re.sub(r"[^A-Za-z0-9_./-]", "", str(value)).strip()
        if len(value) < 3 or value.lower() in {"import", "python", "true", "false"}:
            continue
        if value not in result:
            result.append(value)
    return result[:limit]


def card(identifier: str, file_name: str, evidence: dict) -> str:
    facts: list[str] = [f"{identifier} | file: {file_name}"]
    anchors = [str(value) for value in evidence["path_module_anchor"].get(file_name, [])]
    lexical = clean_terms(evidence["complete_file_lexical"].get(file_name, []))
    relations = [str(value) for value in evidence["file_import_propagation"].get(file_name, [])[:2]]
    if anchors:
        facts.append("path/module clue: " + "; ".join(anchors[:2]))
    if lexical:
        facts.append("file text matches: " + ", ".join(lexical))
    if relations:
        facts.append("file import links: " + "; ".join(relations))
    return "\n  ".join(facts)


def build_prompt(issue: str, cards: list[str], identifiers: list[str]) -> str:
    return f"""Rank a fixed candidate set of repository files by patch responsibility.

Issue:
{issue}

Candidate file evidence:
{chr(10).join(cards)}

This is file-level localization. A card contains no function body or source
line. Infer which file is most likely to contain the declaration or behavior
that needs the smallest correct patch. Do not favor a file merely because it
uses, imports, exposes, documents, or observes the behavior. Candidate IDs and
their display order are opaque; they are not previous ranks.

Return JSON only in exactly this shape:
{{"top20":["F01","F02","F03","F04","F05","F06","F07","F08","F09","F10","F11","F12","F13","F14","F15","F16","F17","F18","F19","F20"],"rank1_reason":"one concise file-level reason"}}
Return exactly 20 distinct IDs in descending likelihood. Allowed IDs:
{','.join(identifiers)}
"""


def parse_order(payload: dict, valid_ids: set[str]) -> list[str]:
    order: list[str] = []
    for value in payload.get("top20", []):
        identifier = str(value).upper()
        if identifier in valid_ids and identifier not in order:
            order.append(identifier)
    # The requested contract is exactly 20. A few provider responses can omit
    # tail IDs while still giving a usable ordered head; retain that fact in
    # the record instead of discarding a valid Top1-Top5 judgment.
    if len(order) < 5:
        raise ValueError(f"Expected at least five valid IDs, received {len(order)}")
    return order


def thinking_control(model: str) -> dict:
    """Use the provider-specific switch without changing legacy Qwen runs."""
    if str(model).lower().startswith("deepseek"):
        return {"thinking": {"type": "disabled"}}
    return {"enable_thinking": False, "thinking_budget": 0}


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
                max_completion_tokens=512,
                response_format={"type": "json_object"},
                extra_body=thinking_control(model),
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


def hit(order: list[str], gold: set[str], cutoff: int) -> int:
    return int(bool(set(order[:cutoff]).intersection(gold)))


def summarize(records: list[dict]) -> dict:
    return {
        "version": VERSION,
        "instances": len(records),
        "pool_hits": sum(record["pool_hit"] for record in records),
        **{f"top{cutoff}": sum(record["metrics"][f"top{cutoff}"] for record in records) for cutoff in (1, 3, 5, 10, 20)},
        "model_errors": sum(bool(record.get("model_error")) for record in records),
        "average_tokens": {
            key: sum(record.get(key, 0) for record in records) / len(records) if records else 0.0
            for key in ("input_tokens", "output_tokens", "reasoning_tokens", "total_tokens")
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-records", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=Path("data/swebench_lite_test.jsonl"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--api-base-url")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--instance-id", action="append")
    parser.add_argument("--instances-file", type=Path, help="Optional newline-delimited instance IDs.")
    parser.add_argument("--sample-size", type=int, help="Sample this many candidate records with --random-seed.")
    parser.add_argument("--random-seed", type=int, default=20260801)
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
    selected = list(candidates)
    if args.instance_id:
        wanted = set(args.instance_id)
        selected = [instance_id for instance_id in selected if instance_id in wanted]
        missing = wanted - set(selected)
        if missing:
            raise ValueError(f"Unknown candidate records: {sorted(missing)}")
    if args.instances_file:
        wanted = {
            line.strip().lstrip("\ufeff")
            for line in args.instances_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        selected = [instance_id for instance_id in selected if instance_id in wanted]
        missing = wanted - set(selected)
        if missing:
            raise ValueError(f"Unknown candidate records: {sorted(missing)}")
    if args.sample_size is not None:
        if args.sample_size < 1 or args.sample_size > len(selected):
            raise ValueError(f"--sample-size must be between 1 and {len(selected)}")
        selected = random.Random(args.random_seed).sample(sorted(selected), args.sample_size)
    if args.limit:
        selected = selected[:args.limit]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "sampled_instances.txt").write_text(
        "\n".join(selected) + "\n", encoding="utf-8"
    )
    records: list[dict] = []
    for position, instance_id in enumerate(selected, start=1):
        destination = args.output_dir / instance_id
        result_path = destination / "result.json"
        if args.resume and result_path.exists():
            record = json.loads(result_path.read_text(encoding="utf-8"))
            if not record.get("model_error"):
                records.append(record)
                continue
        candidate = candidates[instance_id]
        # Small repositories can contain fewer than 50 production files.  The
        # experiment keeps their complete available pool, provided it can still
        # support the common Top20 model output contract.
        top50 = candidate["candidate_topk"]
        if len(top50) < 20:
            raise ValueError(f"{instance_id} has fewer than 20 production candidates")
        file_ids = opaque_file_ids(instance_id, top50)
        issue, issue_mode = structure_compress_issue(str(dataset[instance_id]["problem_statement"]))
        cards = [card(identifier, file_name, candidate["evidence"]) for identifier, file_name in file_ids.items()]
        prompt = build_prompt(issue, cards, list(file_ids))
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "file_ranking_prompt.txt").write_text(prompt, encoding="utf-8")
        usage: dict = {}
        raw = ""
        error: str | None = None
        try:
            ranked_ids, usage, raw = call_model(client, args.model, prompt, set(file_ids))
        except Exception as exc:
            ranked_ids = []
            error = f"{type(exc).__name__}: {exc}"
        (destination / "file_ranking_response.txt").write_text(raw, encoding="utf-8")
        (destination / "file_ranking_usage.json").write_text(json.dumps(usage, indent=2), encoding="utf-8")
        model_order = [file_ids[identifier] for identifier in ranked_ids]
        static_completion = [name for name in top50 if name not in model_order]
        final_order = [*model_order, *static_completion]
        gold = set(candidate["gold_files"])
        record = {
            "version": VERSION,
            "instance_id": instance_id,
            "gold_files": sorted(gold),
            "pool_hit": int(bool(gold.intersection(top50))),
            "model_file_order": model_order,
            "model_output_count": len(model_order),
            "static_completion_count": max(0, 20 - len(model_order)),
            "file_order": final_order,
            "metrics": {f"top{cutoff}": hit(final_order, gold, cutoff) for cutoff in (1, 3, 5, 10, 20)},
            "model_error": error,
            "issue_mode": issue_mode,
            "prompt_chars": len(prompt),
            "input_tokens": int(usage.get("prompt_tokens", 0)),
            "output_tokens": int(usage.get("completion_tokens", 0)),
            "reasoning_tokens": int(usage.get("reasoning_tokens", 0)),
            "total_tokens": int(usage.get("total_tokens", 0)),
        }
        result_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        records.append(record)
        (args.output_dir / "records.jsonl").write_text("".join(json.dumps(value) + "\n" for value in records), encoding="utf-8")
        (args.output_dir / "summary.json").write_text(json.dumps(summarize(records), indent=2), encoding="utf-8")
        print(f"[{position}/{len(selected)}] {instance_id} T1={record['metrics']['top1']} T5={record['metrics']['top5']} tokens={record['total_tokens']} error={bool(error)}", flush=True)
    # ``--resume`` can skip every instance, so persist the reconstructed
    # aggregate even when no newly completed call reaches the loop body above.
    (args.output_dir / "records.jsonl").write_text("".join(json.dumps(value) + "\n" for value in records), encoding="utf-8")
    (args.output_dir / "summary.json").write_text(json.dumps(summarize(records), indent=2), encoding="utf-8")
    print(json.dumps(summarize(records), indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
