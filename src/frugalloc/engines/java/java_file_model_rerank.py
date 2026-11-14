#!/usr/bin/env python3
"""Qwen file reranking for the Java current-pipeline adapter.

The input contract mirrors the current Python file stage: static Top-50 files
are anonymized, the model returns an ordered Top-20 plus a rank-1 reason, and
only the first ten entries of the resulting order are intended for the next
stage.  The API key is read only from OPENAI_API_KEY.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path

from openai import OpenAI


VERSION = "java-file-qwen-current-v1"
NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
TYPE_RE = re.compile(r"\b(?:class|interface|enum|record)\s+([A-Za-z_][A-Za-z0-9_]*)")
PACKAGE_RE = re.compile(r"(?m)^\s*package\s+([A-Za-z_][A-Za-z0-9_.]*)\s*;")
IMPORT_RE = re.compile(r"(?m)^\s*import\s+(?:static\s+)?([A-Za-z_][A-Za-z0-9_.*]*)\s*;")
CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
THROW_RE = re.compile(r"\bthrow\s+new\s+([A-Za-z_][A-Za-z0-9_]*)")
WRITE_RE = re.compile(r"\bthis\.([A-Za-z_][A-Za-z0-9_]*)\s*(?:=|\+=|-=|\*=|/=)")

STOP = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "can",
    "class", "code", "could", "do", "does", "error", "file", "for", "from",
    "get", "has", "have", "if", "in", "into", "is", "it", "java", "method",
    "not", "null", "of", "on", "or", "return", "should", "that", "the", "this",
    "to", "true", "false", "use", "using", "value", "when", "with", "would",
}
CALL_STOP = {
    "if", "for", "while", "switch", "catch", "return", "throw", "new", "super",
    "this", "synchronized", "assert", "try",
}


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def opaque_file_ids(instance_id: str, candidates: list[str]) -> dict[str, str]:
    shuffled = sorted(
        candidates,
        key=lambda name: hashlib.sha256(f"{instance_id}|{name}".encode()).hexdigest(),
    )
    return {f"F{position:02d}": name for position, name in enumerate(shuffled, 1)}


def issue_terms(issue: str) -> list[str]:
    result: list[str] = []
    for value in NAME_RE.findall(issue):
        lowered = value.lower()
        if len(value) < 3 or lowered in STOP or lowered in result:
            continue
        result.append(lowered)
    return result[:120]


def method_behavior(method: dict, source_lines: list[str], terms: list[str]) -> tuple[int, str]:
    start = max(0, int(method.get("start", 1)) - 1)
    end = min(len(source_lines), int(method.get("end", start + 1)))
    body = "\n".join(source_lines[start:end])
    lowered = body.lower()
    signature = str(method.get("signature") or method.get("qualname") or "")
    score = sum(2 for term in terms if term in signature.lower()) + sum(
        1 for term in terms if term in lowered
    )
    facts: list[str] = [signature]
    throws = list(dict.fromkeys(THROW_RE.findall(body)))[:2]
    writes = [name for name in dict.fromkeys(WRITE_RE.findall(body)) if name not in STOP][:3]
    own_name = signature.split("(", 1)[0].rsplit(".", 1)[-1]
    calls = [
        name for name in dict.fromkeys(CALL_RE.findall(body))
        if name.lower() not in CALL_STOP and name != own_name
    ][:2]
    actions: list[str] = []
    if throws:
        actions.append("throws=" + ",".join(throws))
    if writes:
        actions.append("writes=" + ",".join(writes))
    if calls:
        actions.append("calls=" + ",".join(calls))
    if re.search(r"\breturn\b", body):
        actions.append("returns-value")
    if actions:
        facts.append("; ".join(actions[:2]))
    return score, " | ".join(facts)[:220]


def build_cards(
    instance_id: str,
    issue: str,
    candidates: list[str],
    repository: Path,
    methods: list[dict],
) -> tuple[list[str], dict[str, str], dict]:
    file_ids = opaque_file_ids(instance_id, candidates)
    terms = issue_terms(issue)
    methods_by_file: dict[str, list[dict]] = defaultdict(list)
    for method in methods:
        methods_by_file[str(method["file"])].append(method)

    sources: dict[str, str] = {}
    declarations: dict[str, list[str]] = {}
    owner_by_type: dict[str, str] = {}
    for file_name in candidates:
        path = repository / Path(file_name)
        source = path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""
        sources[file_name] = source
        declared = list(dict.fromkeys(TYPE_RE.findall(source)))[:6]
        declarations[file_name] = declared
        for name in declared:
            owner_by_type.setdefault(name, file_name)

    cards: list[str] = []
    audit: dict[str, dict] = {}
    for identifier, file_name in file_ids.items():
        source = sources[file_name]
        lowered = source.lower()
        package_match = PACKAGE_RE.search(source)
        matched = [term for term in terms if re.search(rf"\b{re.escape(term)}\b", lowered)][:4]
        import_links: list[str] = []
        for imported in IMPORT_RE.findall(source):
            leaf = imported.rstrip(".*").split(".")[-1]
            owner = owner_by_type.get(leaf)
            if owner and owner != file_name and owner not in import_links:
                import_links.append(owner)
        ranked_methods = [
            method_behavior(method, source.splitlines(), terms)
            for method in methods_by_file.get(file_name, [])
        ]
        ranked_methods.sort(key=lambda value: (value[0], value[1]), reverse=True)
        summaries = [value[1] for value in ranked_methods[:1]]

        lines = [f"{identifier} | file: {file_name}"]
        if declarations[file_name]:
            lines.append("declares types: " + ", ".join(declarations[file_name][:3]))
        if matched:
            lines.append("exact Issue terms in file: " + ", ".join(matched))
        if import_links:
            lines.append("imports candidate owner: " + import_links[0])
        if summaries:
            lines.append("issue-linked method behavior: " + " || ".join(summaries))
        cards.append("\n  ".join(lines))
        audit[identifier] = {
            "file": file_name,
            "package": package_match.group(1) if package_match else "",
            "declared_types": declarations[file_name][:3],
            "matched_issue_terms": matched,
            "candidate_import_links": import_links[:1],
            "method_summaries": summaries,
        }
    return cards, file_ids, audit


def build_prompt(issue: str, cards: list[str], identifiers: list[str]) -> str:
    requested = min(20, len(identifiers))
    example = identifiers[:requested]
    return f"""Rank a fixed candidate set of repository files by patch responsibility.

Issue:
{issue}

Candidate file evidence:
{chr(10).join(cards)}

This is file-level localization. The cards contain file-level Java ownership
and compact method-behavior facts, but no statement locations. Infer which
file most likely owns the declaration or behavior requiring the smallest
correct patch. Prefer direct implementation, validation, state mutation, or
output control over callers, wrappers, imports, tests, and observers. Missing
evidence is not proof that a file is irrelevant.

Candidate IDs and display order are opaque and are not retrieval ranks.

Return JSON only in exactly this shape:
{{"top20":{json.dumps(example, separators=(',', ':'))},"rank1_reason":"one concise file-level reason"}}
Return exactly {requested} distinct IDs in descending likelihood. Allowed IDs:
{','.join(identifiers)}
"""


def first_json(text: str) -> dict:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I | re.S)
    try:
        value = json.loads(cleaned)
        if isinstance(value, dict):
            return value
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", cleaned, flags=re.S)
    if not match:
        raise ValueError("response contains no JSON object")
    value = json.loads(match.group(0))
    if not isinstance(value, dict):
        raise ValueError("response JSON is not an object")
    return value


def usage_dict(value: object) -> dict:
    if value is None:
        return {}
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if isinstance(value, dict):
        return value
    return {}


def call_model(client: OpenAI, model: str, prompt: str, valid_ids: set[str]) -> tuple[list[str], str, dict, str]:
    last_error: Exception | None = None
    for attempt in range(1, 4):
        raw = ""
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
            payload = first_json(raw)
            order: list[str] = []
            for value in payload.get("top20", []):
                identifier = str(value).upper()
                if identifier in valid_ids and identifier not in order:
                    order.append(identifier)
            if len(order) < min(5, len(valid_ids)):
                raise ValueError(f"only {len(order)} valid IDs returned")
            return order, str(payload.get("rank1_reason") or ""), usage, raw
        except Exception as exc:
            last_error = exc
            if attempt < 3:
                time.sleep(2 ** attempt)
    raise RuntimeError(f"model call failed after retries: {last_error}")


def hit(order: list[str], gold: set[str], cutoff: int) -> int:
    return int(bool(set(order[:cutoff]) & gold))


def summarize(records: list[dict], total: int) -> dict:
    evaluable = [row for row in records if row["gold_files"]]
    result = {
        "version": VERSION,
        "requested_instances": total,
        "completed": len(records),
        "model_errors": sum(bool(row.get("model_error")) for row in records),
        "evaluable": len(evaluable),
        "api_calls": sum(not bool(row.get("model_error")) for row in records),
        "input_tokens": sum(int(row.get("input_tokens", 0)) for row in records),
        "output_tokens": sum(int(row.get("output_tokens", 0)) for row in records),
        "total_tokens": sum(int(row.get("total_tokens", 0)) for row in records),
    }
    for cutoff in (1, 3, 5, 10, 20):
        count = sum(row["metrics"][f"top{cutoff}"] for row in evaluable)
        result[f"top{cutoff}"] = count
        result[f"accuracy_top{cutoff}"] = count / len(evaluable) if evaluable else 0.0
    return result


def write_outputs(output_dir: Path, selected: list[str], completed: dict[str, dict]) -> None:
    ordered = [completed[key] for key in selected if key in completed]
    (output_dir / "records.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in ordered), encoding="utf-8"
    )
    write_json(output_dir / "summary.json", summarize(ordered, len(selected)))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--file-records", type=Path, required=True)
    parser.add_argument("--analysis-root", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--api-base-url", required=True)
    parser.add_argument("--model", default="qwen3.8-flash")
    parser.add_argument("--instance-id", action="append")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-on-error", action="store_true")
    args = parser.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")
    dataset = {row["instance_id"]: row for row in read_jsonl(args.dataset)}
    file_records = {row["instance_id"]: row for row in read_jsonl(args.file_records)}
    selected = [key for key in dataset if key in file_records]
    if args.instance_id:
        requested = set(args.instance_id)
        selected = [key for key in selected if key in requested]
    if args.limit:
        selected = selected[: args.limit]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    records_path = args.output_dir / "records.jsonl"
    completed: dict[str, dict] = {}
    if args.resume and records_path.exists():
        completed = {row["instance_id"]: row for row in read_jsonl(records_path)}
    client = OpenAI(api_key=api_key, base_url=args.api_base_url, timeout=180.0, max_retries=0)

    for position, instance_id in enumerate(selected, 1):
        if instance_id in completed and not completed[instance_id].get("model_error"):
            print(f"[{position}/{len(selected)}] resume {instance_id}", flush=True)
            continue
        row = dataset[instance_id]
        static = file_records[instance_id]
        top50 = list(static["candidate_topk"][:50])
        repository = args.repo_root / "_c" / str(row["base_commit"])
        bundle_path = args.analysis_root / instance_id / "graph_bundle.json.gz"
        with gzip.open(bundle_path, "rt", encoding="utf-8") as handle:
            methods = json.load(handle)["methods"]
        cards, file_ids, card_audit = build_cards(
            instance_id, str(row["problem_statement"]), top50, repository, methods
        )
        prompt = build_prompt(str(row["problem_statement"]), cards, list(file_ids))
        destination = args.output_dir / instance_id
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "file_ranking_prompt.txt").write_text(prompt, encoding="utf-8")
        write_json(destination / "prepared.json", {
            "version": VERSION,
            "instance_id": instance_id,
            "model": args.model,
            "candidate_count": len(top50),
            "file_ids": file_ids,
            "cards": card_audit,
        })

        model_error = None
        raw = ""
        order_ids: list[str] = []
        reason = ""
        usage: dict = {}
        try:
            order_ids, reason, usage, raw = call_model(client, args.model, prompt, set(file_ids))
        except Exception as exc:
            model_error = f"{type(exc).__name__}: {exc}"
            if args.stop_on_error:
                raise
        (destination / "file_ranking_response.txt").write_text(raw, encoding="utf-8")
        model_order = [file_ids[value] for value in order_ids]
        final_order = model_order + [name for name in top50 if name not in model_order]
        gold = set(static.get("gold_files") or [])
        result = {
            "version": VERSION,
            "instance_id": instance_id,
            "model": args.model,
            "gold_files": sorted(gold),
            "pool_hit": int(bool(gold & set(top50))),
            "candidate_count": len(top50),
            "model_output_count": len(model_order),
            "model_order": model_order,
            "file_order": final_order,
            "file_top10": final_order[:10],
            "rank1_reason": reason,
            "model_error": model_error,
            "prompt_chars": len(prompt),
            "input_tokens": int(usage.get("prompt_tokens", 0)),
            "output_tokens": int(usage.get("completion_tokens", 0)),
            "total_tokens": int(usage.get("total_tokens", 0)),
            "metrics": {f"top{k}": hit(final_order, gold, k) for k in (1, 3, 5, 10, 20)},
        }
        write_json(destination / "result.json", result)
        completed[instance_id] = result
        write_outputs(args.output_dir, selected, completed)
        print(
            f"[{position}/{len(selected)}] {instance_id} model_n={len(model_order)} "
            f"T1={result['metrics']['top1']} T10={result['metrics']['top10']} "
            f"tokens={result['total_tokens']} error={bool(model_error)}",
            flush=True,
        )
    write_outputs(args.output_dir, selected, completed)
    print(json.dumps(summarize([completed[key] for key in selected if key in completed], len(selected)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
