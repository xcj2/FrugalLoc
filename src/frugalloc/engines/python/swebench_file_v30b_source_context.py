#!/usr/bin/env python3
"""V30-B: one-call reranking with long-Issue compression and source contexts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import time
import unicodedata
from collections import Counter
from pathlib import Path

from openai import OpenAI

from swebench_file_v30a_clean_evidence import (
    CARD_PATTERN,
    MODEL,
    STOPWORDS,
    candidate_files,
    clean_anchor_reasons,
    clean_code_anchor,
    clip,
    discriminative_terms,
    first_json,
    hit,
    issue_terms,
    meaningful_terms,
    reciprocal_rank_fusion,
    source_instances,
    usage_dict,
)
from swebench_program_graph_v11 import GraphBundle, load_bundle


VERSION = "swebench-file-v30b-source-context-one-call"
ISSUE_FULL_LIMIT = 6000
RICH_CONTEXT_BUDGET = 12
MAX_CONTEXTS_PER_FILE = 2


def normalize_issue(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).replace("\r\n", "\n").replace("\r", "\n")
    value = "".join(character for character in value if unicodedata.category(character) != "Cf")
    value = re.sub(r"[ \t]+", " ", value)
    return re.sub(r"\n{4,}", "\n\n\n", value).strip()


def add_section(parts: list[str], title: str, value: str, limit: int, budget: int) -> None:
    if not value or budget <= 0:
        return
    section = f"{title}:\n{clip(value, min(limit, budget))}"
    parts.append(section)


def structure_compress_issue(value: str, limit: int = ISSUE_FULL_LIMIT) -> tuple[str, str]:
    """Keep semantically distinct Issue sections instead of head/tail truncation."""
    # Select the policy using the source Issue length, as specified by the
    # experiment, then normalize text only for the model-facing representation.
    use_full_issue = len(value) <= limit
    value = normalize_issue(value)
    if use_full_issue:
        return value, "full"
    blocks = re.findall(r"```[^\n]*\n.*?```", value, flags=re.DOTALL)
    without_blocks = re.sub(r"```[^\n]*\n.*?```", "", value, flags=re.DOTALL)
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", without_blocks) if part.strip()]
    title = paragraphs[0] if paragraphs else value[:500]
    diagnostics = [
        part for part in paragraphs[1:]
        if re.search(r"expected|actual|error|exception|traceback|fail|assert|reproduc|steps", part, re.I)
    ]
    summary = "\n\n".join(paragraphs[1:3])
    parts: list[str] = []
    add_section(parts, "Title", title, 700, limit)
    used = sum(len(part) + 2 for part in parts)
    add_section(parts, "Description", summary, 1500, limit - used)
    used = sum(len(part) + 2 for part in parts)
    if diagnostics:
        add_section(parts, "Expected, actual, and diagnostics", "\n\n".join(diagnostics), 1500, limit - used)
    for index, block in enumerate(blocks[:3], start=1):
        used = sum(len(part) + 2 for part in parts)
        if used >= limit:
            break
        add_section(parts, f"Reproduction/code block {index}", block, 900, limit - used)
    result = "\n\n".join(parts)
    return clip(result, limit), "structured-compressed"


def load_dataset(dataset_path: Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    for line in dataset_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        rows[row["instance_id"]] = row
    return rows


def explicit_terms(problem: str) -> list[str]:
    values = re.findall(r"`([^`]+)`|['\"]([A-Za-z_][A-Za-z0-9_.]{2,})['\"]", problem)
    terms = [next(value for value in pair if value) for pair in values]
    for token in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]{3,}\b", problem):
        if "_" in token or any(character.isupper() for character in token):
            terms.append(token)
    result: list[str] = []
    for term in terms:
        lowered = term.lower()
        if lowered not in STOPWORDS and term not in result:
            result.append(term)
    return result[:24]


class RevisionSource:
    def __init__(self, repository: Path, commit: str) -> None:
        self.repository = repository
        self.commit = commit
        self.cache: dict[str, str | None] = {}

    def file(self, file_name: str) -> str | None:
        if file_name in self.cache:
            return self.cache[file_name]
        command = [
            "git", "-c", f"safe.directory={self.repository.as_posix()}",
            "-C", str(self.repository), "show", f"{self.commit}:{file_name}",
        ]
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=20,
                check=False,
            )
            result = completed.stdout if completed.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            result = None
        self.cache[file_name] = result
        return result


def evidence_quality(file_name: str, evidence: dict, problem: str) -> tuple[int, str]:
    roles, symbols = clean_anchor_reasons(evidence.get("anchor_reasons", []), problem)
    score = 0
    if evidence.get("implementation_lines"):
        score += 6
    if roles:
        score += 4 + len(symbols)
    if evidence.get("child_methods"):
        score += 2
    path_tokens = set(re.findall(r"[a-z0-9]+", file_name.lower()))
    score += len(path_tokens & issue_terms(problem))
    return score, file_name


def method_contexts(
    bundle: GraphBundle,
    source: RevisionSource,
    file_name: str,
    problem: str,
) -> list[str]:
    text = source.file(file_name)
    if not text:
        return []
    lines = text.splitlines()
    terms = [term.lower() for term in explicit_terms(problem)]
    terms.extend(sorted(issue_terms(problem)))
    candidates: list[tuple[int, int, str]] = []
    for method in bundle.methods:
        if method.file != file_name or method.start < 1 or method.end > len(lines):
            continue
        body = "\n".join(lines[method.start - 1:method.end])
        lowered = body.lower()
        qualified = method.qualname.lower()
        score = sum(5 for term in terms if term in qualified)
        score += sum(2 for term in terms if term in lowered)
        if score:
            candidates.append((score, method.start, method.qualname))
    candidates.sort(key=lambda value: (-value[0], value[1], value[2]))
    result: list[str] = []
    for _, start, qualname in candidates[:MAX_CONTEXTS_PER_FILE]:
        method = next(
            item for item in bundle.methods
            if item.file == file_name and item.start == start and item.qualname == qualname
        )
        method_lines = lines[method.start - 1:method.end]
        focus = next(
            (index for index, line in enumerate(method_lines) if any(term in line.lower() for term in terms)),
            0,
        )
        begin = max(0, focus - 2)
        end = min(len(method_lines), focus + 5)
        excerpt = "\n".join(method_lines[begin:end])
        result.append(
            f"{method.signature} (lines {method.start + begin}-{method.start + end - 1}): "
            f"{clip(excerpt, 460)}"
        )
    return result


def static_facts(evidence: dict, problem: str, allowed_terms: set[str]) -> list[str]:
    _, symbols = clean_anchor_reasons(evidence.get("anchor_reasons", []), problem)
    facts: list[str] = []
    if symbols:
        facts.append(f"Issue symbol match: {', '.join(symbols[:3])}")
    if evidence.get("implementation_lines"):
        facts.append(f"Source match: {clean_code_anchor(evidence['implementation_lines'][0])}")
    return facts


def build_cards(
    file_ids: dict[str, str],
    retrieval: dict,
    bundle: GraphBundle,
    source: RevisionSource,
    problem: str,
) -> tuple[list[str], list[str]]:
    allowed_terms = discriminative_terms(retrieval, list(file_ids.values()))
    rich_files = {
        file_name for file_name, _ in sorted(
            ((file_name, evidence_quality(file_name, retrieval["evidence"][file_name], problem)) for file_name in file_ids.values()),
            key=lambda value: (-value[1][0], value[1][1]),
        )[:RICH_CONTEXT_BUDGET]
    }
    cards: list[str] = []
    for identifier, file_name in file_ids.items():
        evidence = retrieval["evidence"][file_name]
        facts = static_facts(evidence, problem, allowed_terms)
        lines = [f"{identifier} | file: {file_name}"]
        if facts:
            lines.append(f"  static facts: {'; '.join(facts)}")
        if file_name in rich_files:
            contexts = method_contexts(bundle, source, file_name, problem)
            if contexts:
                for context in contexts:
                    lines.append(f"  source context: {context}")
            elif evidence.get("child_methods"):
                lines.append(f"  local anchor: {clean_code_anchor(evidence['child_methods'][0])}")
        cards.append("\n".join(lines))
    return cards, sorted(rich_files)


def build_prompt(
    issue: str,
    cards: list[str],
    identifiers: list[str],
    id_only_output: bool = False,
) -> str:
    response_shape = (
        '{"top5":["F01","F02","F03","F04","F05"]}'
        if id_only_output
        else '{"top5":[{"id":"F01","evidence":"short source-grounded patch evidence"},'
        '{"id":"F02","evidence":"short source-grounded patch evidence"}],'
        '"rank1_check":"short comparison of the first two candidates"}'
    )
    return f"""Rank this frozen, unordered set of candidate files by patch responsibility.

Issue:
{issue}

Candidate evidence:
{chr(10).join(cards)}

The static facts and source contexts are evidence, not conclusions. Determine
which file's own code or declaration most likely needs the smallest correct
patch. Do not prefer a file merely because it calls, exposes, or observes the
behavior. Compare the strongest alternatives before deciding the first rank.
Candidate IDs and card order are not prior rankings.

Return concise JSON only:
{response_shape}
Return exactly five distinct IDs in descending likelihood. Allowed IDs:
{','.join(identifiers)}
"""


def parse_ranking(payload: dict, valid_ids: set[str]) -> list[str]:
    result: list[str] = []
    for value in payload.get("top5", ()):
        identifier = value.get("id") if isinstance(value, dict) else value
        identifier = str(identifier).upper()
        if identifier in valid_ids and identifier not in result:
            result.append(identifier)
    if len(result) != 5:
        raise ValueError(f"Expected five valid IDs, received {len(result)}")
    return result


def call_ranking(
    client: OpenAI,
    model: str,
    prompt: str,
    valid_ids: set[str],
    max_completion_tokens: int,
) -> tuple[list[str], dict, str]:
    last_error: Exception | None = None
    for attempt in range(1, 4):
        try:
            stream = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "Return concise valid JSON grounded in the supplied evidence."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0,
                max_completion_tokens=max_completion_tokens,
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
            return parse_ranking(first_json(raw), valid_ids), usage, raw
        except Exception as exc:
            last_error = exc
            if attempt < 3:
                time.sleep(4 * attempt)
    raise RuntimeError(f"{type(last_error).__name__}: {last_error}")


def summarize(records: list[dict]) -> dict:
    return {
        "version": VERSION,
        "instances": len(records),
        "pool_hits": sum(int(record["pool_hit"]) for record in records),
        **{
            f"top{cutoff}": sum(int(record["metrics"][f"top{cutoff}"]) for record in records)
            for cutoff in (1, 3, 5, 10, 20)
        },
        "model_fallback_count": sum(bool(record.get("model_error")) for record in records),
        "average_tokens": {
            key: sum(float(record.get(key, 0)) for record in records) / len(records) if records else 0.0
            for key in ("input_tokens", "output_tokens", "reasoning_tokens", "total_tokens")
        },
        "issue_modes": dict(Counter(record["issue_mode"] for record in records)),
        "average_rich_files": sum(len(record["rich_files"]) for record in records) / len(records) if records else 0.0,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, action="append", required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--repository-cache", type=Path, default=Path(".cache/frugalloc/repos"))
    parser.add_argument("--graph-cache", type=Path, default=Path(".cache/frugalloc/graphs"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--api-base-url")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-completion-tokens", type=int, default=512)
    parser.add_argument("--id-only-output", action="store_true")
    parser.add_argument(
        "--instance-id",
        action="append",
        help="Run only these SWE-bench instance IDs; repeat the option for multiple IDs.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    api_key = os.getenv("OPENAI_API_KEY")
    api_base = args.api_base_url or os.getenv("OPENAI_API_BASE") or os.getenv("OPENAI_BASE_URL")
    if not api_key or not api_base:
        raise RuntimeError("OPENAI_API_KEY and API base URL are required")
    client = OpenAI(api_key=api_key, base_url=api_base, timeout=240.0)
    instances = source_instances(args.source_dir)
    if args.instance_id:
        selected = set(args.instance_id)
        instances = [path for path in instances if path.name in selected]
        missing = selected - {path.name for path in instances}
        if missing:
            raise ValueError(f"Unknown source instance IDs: {sorted(missing)}")
    if args.limit is not None:
        instances = instances[:args.limit]
    dataset = load_dataset(args.dataset)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []

    for index, source_dir in enumerate(instances, start=1):
        instance_id = source_dir.name
        destination = args.output_dir / instance_id
        result_path = destination / "result.json"
        existing = json.loads(result_path.read_text(encoding="utf-8")) if args.resume and result_path.exists() else None
        if existing is not None and not existing.get("model_error"):
            record = existing
        else:
            row = dataset[instance_id]
            source_result = json.loads((source_dir / "result.json").read_text(encoding="utf-8"))
            retrieval = json.loads((source_dir / "file_retrieval.json").read_text(encoding="utf-8"))
            file_ids = candidate_files((source_dir / "file_shortlist_prompt.txt").read_text(encoding="utf-8"))
            if set(file_ids.values()) != set(retrieval["pool"]):
                raise ValueError(f"Frozen pool mismatch for {instance_id}")
            bundle = load_bundle(args.graph_cache / f"{instance_id}.pkl.gz")
            repository = args.repository_cache / str(row["repo"]).replace("/", "__")
            issue, issue_mode = structure_compress_issue(str(row["problem_statement"]))
            cards, rich_files = build_cards(
                file_ids, retrieval, bundle,
                RevisionSource(repository, str(row["base_commit"])), issue,
            )
            prompt = build_prompt(issue, cards, list(file_ids), args.id_only_output)
            destination.mkdir(parents=True, exist_ok=True)
            (destination / "file_ranking_prompt.txt").write_text(prompt, encoding="utf-8")
            usage: dict = {}
            raw = ""
            model_error: str | None = None
            try:
                ranked_ids, usage, raw = call_ranking(
                    client,
                    args.model,
                    prompt,
                    set(file_ids),
                    args.max_completion_tokens,
                )
            except Exception as exc:
                ranked_ids = []
                model_error = str(exc)
            (destination / "file_ranking_response.txt").write_text(raw, encoding="utf-8")
            (destination / "file_ranking_usage.json").write_text(json.dumps(usage, indent=2), encoding="utf-8")
            model_order = [file_ids[identifier] for identifier in ranked_ids]
            pool = set(file_ids.values())
            static_order = [name for name in source_result["static_file_order"] if name in pool]
            graph_order = [name for name in source_result["graph_file_order"] if name in pool]
            rankings = [static_order, graph_order]
            if model_order:
                rankings.append(model_order)
            fused_order, _ = reciprocal_rank_fusion(rankings)
            final_order = [*model_order, *(name for name in fused_order if name not in model_order)]
            gold = set(source_result["gold_files"])
            record = {
                "version": VERSION,
                "instance_id": instance_id,
                "source_dir": str(source_dir),
                "gold_files": sorted(gold),
                "model_file_order": model_order,
                "file_order": final_order,
                "pool_hit": int(bool(pool & gold)),
                "pool_hash": hashlib.sha256("\n".join(sorted(pool)).encode()).hexdigest(),
                "metrics": {f"top{cutoff}": hit(final_order, gold, cutoff) for cutoff in (1, 3, 5, 10, 20)},
                "model_error": model_error,
                "issue_mode": issue_mode,
                "rich_files": rich_files,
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
        print(f"[{index}/{len(instances)}] {instance_id} T1={record['metrics']['top1']} T5={record['metrics']['top5']} tokens={record['total_tokens']} error={bool(record.get('model_error'))}", flush=True)
    print(json.dumps(summarize(records), indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
