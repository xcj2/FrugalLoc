#!/usr/bin/env python3
"""V30-A: one-call file reranking with clean, evidence-grounded text cards."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
import re
import time
import unicodedata
from pathlib import Path

from openai import OpenAI

from swebench_stage1_file_v27 import reciprocal_rank_fusion
from swebench_stage1_multilevel_v25 import MODEL, first_json, usage_dict


VERSION = "swebench-file-v30a-clean-evidence-one-call"
CARD_PATTERN = re.compile(r"^(F\d+)\|file=([^|\r\n]+)\|", re.MULTILINE)
STOPWORDS = {
    "a", "about", "after", "all", "also", "an", "and", "any", "are",
    "as", "at", "be", "because", "been", "before", "being", "but", "by",
    "can", "could", "did", "do", "does", "doesn", "each", "for", "from",
    "had", "has", "have", "how", "if", "in", "into", "is", "it", "its",
    "may", "more", "no", "not", "of", "on", "one", "only", "or", "other",
    "our", "out", "same", "see", "set", "should", "some", "such", "than",
    "that", "the", "their", "then", "there", "these", "this", "to", "too",
    "use", "used", "using", "value", "was", "we", "were", "what", "when",
    "where", "which", "while", "will", "with", "would", "you",
}


def candidate_files(prompt: str) -> dict[str, str]:
    result = {identifier: file_name for identifier, file_name in CARD_PATTERN.findall(prompt)}
    if not result:
        raise ValueError("No frozen candidate cards found")
    return result


def source_instances(source_dirs: list[Path]) -> list[Path]:
    by_id: dict[str, Path] = {}
    for source_dir in source_dirs:
        for result_path in source_dir.glob("*/result.json"):
            instance_id = result_path.parent.name
            if instance_id in by_id:
                raise ValueError(f"Duplicate source instance: {instance_id}")
            by_id[instance_id] = result_path.parent
    return [by_id[instance_id] for instance_id in sorted(by_id)]


def load_problems(dataset_path: Path) -> dict[str, str]:
    problems: dict[str, str] = {}
    for line in dataset_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        problems[row["instance_id"]] = row["problem_statement"]
    return problems


def clean_issue(value: str, limit: int = 4200) -> str:
    value = unicodedata.normalize("NFKC", value).replace("\r\n", "\n").replace("\r", "\n")
    value = "".join(character for character in value if unicodedata.category(character) != "Cf")
    value = re.sub(r"[ \t]+", " ", value)
    value = re.sub(r"\n{4,}", "\n\n\n", value).strip()
    if len(value) <= limit:
        return value
    head = value[:3200].rstrip()
    tail = value[-900:].lstrip()
    return f"{head}\n\n[... middle omitted ...]\n\n{tail}"


def clip(value: str, limit: int) -> str:
    value = re.sub(r"\s+", " ", value).strip()
    if len(value) <= limit:
        return value
    shortened = value[: limit - 3].rstrip()
    boundary = max(shortened.rfind(" "), shortened.rfind(")"), shortened.rfind("]"))
    if boundary >= int(limit * 0.65):
        shortened = shortened[: boundary + 1].rstrip()
    return shortened + "..."


def meaningful_terms(values: list[str]) -> list[str]:
    result: list[str] = []
    for value in values:
        token = value.strip()
        lowered = token.lower()
        if len(token) < 3 or lowered in STOPWORDS or not re.search(r"[A-Za-z0-9]", token):
            continue
        if token not in result:
            result.append(token)
    return result[:4]


def issue_terms(problem: str) -> set[str]:
    return {
        token.lower()
        for token in re.findall(r"[A-Za-z][A-Za-z0-9_]{2,}", problem)
        if len(token) >= 4 and token.lower() not in STOPWORDS
    }


def discriminative_terms(retrieval: dict, files: list[str]) -> set[str]:
    frequency: Counter[str] = Counter()
    for file_name in files:
        terms = {
            term.lower()
            for term in meaningful_terms(retrieval["evidence"][file_name].get("behavior_terms", []))
        }
        frequency.update(terms)
    ceiling = max(3, int(len(files) * 0.25))
    return {term for term, count in frequency.items() if count <= ceiling}


def clean_anchor_reasons(reasons: list[str], problem: str) -> tuple[list[str], list[str]]:
    roles: list[str] = []
    symbols: list[str] = []
    lowered_problem = problem.lower()
    for reason in reasons:
        family, _, value = reason.partition(":")
        value = value.strip()
        if not value or value.lower() not in lowered_problem:
            continue
        if family in {"file", "file-suffix"}:
            role = "explicit file reference"
        elif family in {"module", "configured-module"}:
            role = "explicit module reference"
        elif family in {"qualified", "method"}:
            role = "mentioned code symbol"
        else:
            continue
        if role not in roles:
            roles.append(role)
        if value.lower() not in STOPWORDS and len(value) >= 3 and value not in symbols:
            symbols.append(value)
    return roles, symbols[:4]


def clean_code_anchor(value: str) -> str:
    value = re.sub(r"^rank\d+:", "", value)
    value = re.sub(r"^(?:module-)?reference:\d+:", "", value)
    value = value.replace("|statement=", " :: ")
    value = re.sub(r"\|explicit=.*$", "", value)
    return clip(value, 210)


def evidence_card(
    identifier: str,
    file_name: str,
    evidence: dict,
    problem: str,
    allowed_terms: set[str],
) -> str:
    roles, symbols = clean_anchor_reasons(evidence.get("anchor_reasons", []), problem)
    terms = [
        term for term in meaningful_terms(evidence.get("behavior_terms", []))
        if term.lower() in allowed_terms
    ]
    snippets = [
        *evidence.get("implementation_lines", []),
        *evidence.get("child_methods", []),
    ]
    if evidence.get("implementation_lines"):
        roles.append("module-level definition/reference")
    relevant_issue_terms = issue_terms(problem)
    scored_snippets = sorted(
        snippets,
        key=lambda value: -len(
            relevant_issue_terms
            & set(re.findall(r"[A-Za-z][A-Za-z0-9_]{2,}", value.lower()))
        ),
    )
    selected_snippet = next(
        (
            value for value in scored_snippets
            if relevant_issue_terms
            & set(re.findall(r"[A-Za-z][A-Za-z0-9_]{2,}", value.lower()))
        ),
        evidence.get("implementation_lines", [None])[0]
        if evidence.get("implementation_lines") else None,
    )
    if selected_snippet:
        roles.append("relevant code anchor")
    roles = list(dict.fromkeys(roles))
    fields = [f"{identifier} | file: {file_name}"]
    if roles:
        fields.append(f"role: {', '.join(roles[:3])}")
    matches = list(dict.fromkeys([*symbols, *terms]))[:5]
    if matches:
        fields.append(f"matches: {', '.join(matches)}")
    if selected_snippet:
        fields.append(f"code: {clean_code_anchor(selected_snippet)}")
    return " | ".join(fields)


def build_prompt(problem: str, cards: list[str], identifiers: list[str]) -> str:
    return f"""Rank this frozen, unordered file candidate set by patch responsibility.

Issue:
{clean_issue(problem)}

Candidate evidence:
{chr(10).join(cards)}

Use one decision pass. Identify what code or declaration would actually change,
discount files that only call, expose, or observe the faulty behavior, and then
recheck the first choice directly against the second choice. Candidate IDs and
card order are not prior rankings. Use only evidence shown above.

Return concise JSON only:
{{"top5":[
  {{"id":"F01","role":"implementation|declaration|caller|symptom|unknown","evidence":"short patch-site evidence","confidence":0.90}},
  {{"id":"F02","role":"implementation","evidence":"short evidence","confidence":0.70}}
],"rank1_check":"one short comparison of the first two"}}
Return up to five distinct IDs in descending likelihood. Allowed IDs:
{','.join(identifiers)}
"""


def parse_ranking(payload: dict, valid_ids: set[str]) -> list[str]:
    result: list[str] = []
    for value in payload.get("top5", ()):
        identifier = value.get("id") if isinstance(value, dict) else value
        identifier = str(identifier).upper()
        if identifier in valid_ids and identifier not in result:
            result.append(identifier)
    if not result:
        raise ValueError("No valid candidate IDs returned")
    return result[:5]


def call_ranking(
    client: OpenAI,
    model: str,
    prompt: str,
    valid_ids: set[str],
) -> tuple[list[str], dict, str]:
    last_error: Exception | None = None
    for attempt in range(1, 4):
        try:
            stream = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a software fault-localization ranker. Return valid, "
                            "concise JSON grounded in the supplied code evidence."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0,
                max_completion_tokens=512,
                extra_body={"enable_thinking": False, "thinking_budget": 0},
                stream=True,
                stream_options={"include_usage": True},
            )
            parts: list[str] = []
            usage: dict = {}
            for chunk in stream:
                if chunk.choices:
                    value = chunk.choices[0].delta.content
                    if isinstance(value, str):
                        parts.append(value)
                if getattr(chunk, "usage", None):
                    usage = usage_dict(chunk.usage)
            raw = "".join(parts)
            return parse_ranking(first_json(raw), valid_ids), usage, raw
        except Exception as exc:
            last_error = exc
            if attempt < 3:
                time.sleep(4 * attempt)
    raise RuntimeError(f"{type(last_error).__name__}: {last_error}")


def hit(order: list[str], gold: set[str], cutoff: int) -> int:
    return int(bool(set(order[:cutoff]) & gold))


def summarize(records: list[dict]) -> dict:
    succeeded = [record for record in records if not record.get("model_error")]
    return {
        "version": VERSION,
        "instances": len(records),
        "pool_hits": sum(int(record["pool_hit"]) for record in records),
        **{
            f"top{cutoff}": sum(int(record["metrics"][f"top{cutoff}"]) for record in records)
            for cutoff in (1, 3, 5, 10, 20)
        },
        "model_fallback_count": len(records) - len(succeeded),
        "average_tokens": {
            key: (
                sum(float(record.get(key, 0)) for record in records) / len(records)
                if records else 0.0
            )
            for key in ("input_tokens", "output_tokens", "reasoning_tokens", "total_tokens")
        },
        "average_prompt_chars": (
            sum(int(record.get("prompt_chars", 0)) for record in records) / len(records)
            if records else 0.0
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, action="append", required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--api-base-url")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    api_key = os.getenv("OPENAI_API_KEY")
    api_base = args.api_base_url or os.getenv("OPENAI_API_BASE") or os.getenv("OPENAI_BASE_URL")
    if not api_key or not api_base:
        raise RuntimeError("OPENAI_API_KEY and API base URL are required")
    client = OpenAI(api_key=api_key, base_url=api_base, timeout=240.0)
    instances = source_instances(args.source_dir)
    if args.limit is not None:
        instances = instances[: args.limit]
    problems = load_problems(args.dataset)
    if not instances:
        raise RuntimeError("No frozen V28 instances found")
    missing = [path.name for path in instances if path.name not in problems]
    if missing:
        raise RuntimeError(f"Dataset is missing {len(missing)} instances")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []

    for index, source_dir in enumerate(instances, start=1):
        instance_id = source_dir.name
        destination = args.output_dir / instance_id
        result_path = destination / "result.json"
        existing = None
        if args.resume and result_path.exists():
            existing = json.loads(result_path.read_text(encoding="utf-8"))
        if existing is not None and not existing.get("model_error"):
            record = existing
        else:
            destination.mkdir(parents=True, exist_ok=True)
            source_result = json.loads((source_dir / "result.json").read_text(encoding="utf-8"))
            retrieval = json.loads((source_dir / "file_retrieval.json").read_text(encoding="utf-8"))
            original_prompt = (source_dir / "file_shortlist_prompt.txt").read_text(encoding="utf-8")
            file_ids = candidate_files(original_prompt)
            if set(file_ids.values()) != set(retrieval["pool"]):
                raise ValueError(f"Frozen pool mismatch for {instance_id}")
            problem = problems[instance_id]
            allowed_terms = discriminative_terms(retrieval, list(file_ids.values()))
            cards = [
                evidence_card(
                    identifier,
                    file_name,
                    retrieval["evidence"][file_name],
                    problem,
                    allowed_terms,
                )
                for identifier, file_name in file_ids.items()
            ]
            prompt = build_prompt(problem, cards, list(file_ids))
            (destination / "file_ranking_prompt.txt").write_text(prompt, encoding="utf-8")
            usage: dict = {}
            raw = ""
            model_error: str | None = None
            try:
                ranked_ids, usage, raw = call_ranking(client, args.model, prompt, set(file_ids))
            except Exception as exc:
                ranked_ids = []
                model_error = str(exc)
            (destination / "file_ranking_response.txt").write_text(raw, encoding="utf-8")
            (destination / "file_ranking_usage.json").write_text(
                json.dumps(usage, indent=2), encoding="utf-8"
            )

            model_order = [file_ids[identifier] for identifier in ranked_ids]
            pool = set(file_ids.values())
            static_order = [name for name in source_result["static_file_order"] if name in pool]
            graph_order = [name for name in source_result["graph_file_order"] if name in pool]
            rankings = [static_order, graph_order]
            if model_order:
                rankings.append(model_order)
            fused_order, _ = reciprocal_rank_fusion(rankings)
            final_order = [
                *model_order,
                *(name for name in fused_order if name not in model_order),
            ]
            gold = set(source_result["gold_files"])
            metrics = {
                f"top{cutoff}": hit(final_order, gold, cutoff)
                for cutoff in (1, 3, 5, 10, 20)
            }
            record = {
                "version": VERSION,
                "instance_id": instance_id,
                "source_dir": str(source_dir),
                "gold_files": sorted(gold),
                "model_file_order": model_order,
                "file_order": final_order,
                "pool_hit": int(bool(pool & gold)),
                "pool_hash": hashlib.sha256("\n".join(sorted(pool)).encode()).hexdigest(),
                "metrics": metrics,
                "model_error": model_error,
                "prompt_chars": len(prompt),
                "input_tokens": int(usage.get("prompt_tokens", 0)),
                "output_tokens": int(usage.get("completion_tokens", 0)),
                "reasoning_tokens": int(usage.get("reasoning_tokens", 0)),
                "total_tokens": int(usage.get("total_tokens", 0)),
            }
            result_path.write_text(json.dumps(record, indent=2), encoding="utf-8")

        records.append(record)
        (args.output_dir / "records.jsonl").write_text(
            "".join(json.dumps(value) + "\n" for value in records), encoding="utf-8"
        )
        summary = summarize(records)
        (args.output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        print(
            f"[{index}/{len(instances)}] {instance_id} "
            f"T1={record['metrics']['top1']} T5={record['metrics']['top5']} "
            f"tokens={record['total_tokens']} error={bool(record.get('model_error'))}",
            flush=True,
        )

    print(json.dumps(summarize(records), indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
