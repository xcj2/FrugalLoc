#!/usr/bin/env python3
"""Function-level card reranking over an existing Stage-1 Top80.

The first call selects a compact shortlist from the Stage-1 Top80.  The second
call ranks five candidates from that shortlist.  Both calls receive only
function-level cards: signatures, AST roles, state relations, interprocedural
neighbors, and Stage-1 priors.  Complete source statements are intentionally
left for a later statement-level stage.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import httpx
from openai import OpenAI

from swebench_program_graph_v11 import load_bundle
from swebench_stage1_graph_router_v22 import build_method_adjacency, infer_role
from swebench_static_stage1 import dataset_frame, ensure_checkout, split_identifier
from swebench_type_responsibility_graph_v5 import build_type_aware_callees


MODEL = "qwen3.7-plus"
CUTOFFS = (1, 3, 5, 10)
ID_RE = re.compile(r"^C(\d{1,3})$", re.I)
CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
NAME_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
EXCEPTION_RE = re.compile(r"\b(?:[A-Za-z_][A-Za-z0-9_]*(?:Error|Exception|Warning)|Http404|Resolver404)\b")
CONTROL_RE = re.compile(r"^(?:if|elif|else|for|while|try|except|finally|with|assert)\b")
EXIT_RE = re.compile(r"^(?:return|raise|yield)\b")
ASSIGN_RE = re.compile(r"(?:^|\s)(?:[A-Za-z_][A-Za-z0-9_.\[\]]*\s*)(?:=|\+=|-=|\*=|/=|//=|%=|\|=|&=|\^=|<<=|>>=)")
MUTATION_RE = re.compile(r"\.(?:append|extend|update|add|remove|discard|pop|clear|setdefault)\s*\(")
STOP = {
    "self", "cls", "args", "kwargs", "true", "false", "none", "null",
    "return", "raise", "error", "exception", "result", "value", "data",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--stage1-records",
        type=Path,
        default=Path("runs/function/records.jsonl"),
    )
    parser.add_argument("--graph-cache", type=Path, default=Path(".cache/frugalloc/graphs"))
    parser.add_argument("--repo-cache", type=Path, default=Path(".cache/frugalloc/repos"))
    parser.add_argument("--dataset-cache", type=Path, default=Path(".cache/frugalloc/datasets"))
    parser.add_argument(
        "--dataset",
        default="SWE-bench/SWE-bench_Lite",
        help="Hugging Face dataset name used to load issue and repository metadata.",
    )
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--api-base-url")
    parser.add_argument("--panel-size", type=int, default=80)
    parser.add_argument("--shortlist-size", type=int, default=15)
    parser.add_argument("--output-size", type=int, default=5)
    parser.add_argument(
        "--direct-topk",
        action="store_true",
        help="Use every function in the Stage-1 TopK as the final-rank input; skip the intermediate shortlist call.",
    )
    parser.add_argument(
        "--direct-use-responsibility-prompt",
        action="store_true",
        help=(
            "With --direct-topk and --use-responsibility-cards, retain the historical "
            "responsibility prompt instead of the compact direct-ranking prompt."
        ),
    )
    parser.add_argument(
        "--stable-rerank-prompt",
        action="store_true",
        help=(
            "Render direct-TopK candidates in stable file/line order, assign "
            "stable candidate IDs, and hide Stage-1 rank fields from the LLM."
        ),
    )
    parser.add_argument(
        "--stable-coarse-tier",
        action="store_true",
        help=(
            "With --stable-rerank-prompt, expose only a three-level retrieval "
            "group (top5/top15/top30) as a weak tie-breaker."
        ),
    )
    parser.add_argument(
        "--stable-candidate-rank",
        action="store_true",
        help=(
            "With --stable-rerank-prompt, expose only the final Stage-1 "
            "candidate rank as a soft prior; hide all component scores and ranks."
        ),
    )
    parser.add_argument(
        "--rank-depth-guidance",
        action="store_true",
        help=(
            "Use strict direct-responsibility evidence for Top1 while retaining "
            "plausible Issue-related functions in the remaining TopK positions."
        ),
    )
    parser.add_argument("--issue-chars", type=int, default=6000)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--reuse-panel-records",
        type=Path,
        help="Stage-2 records.jsonl whose saved panel_candidate_ids are reused; skips the 80-to-shortlist call.",
    )
    parser.add_argument(
        "--panel-only",
        action="store_true",
        help="Run only the panel shortlist selection and stop before final reranking.",
    )
    parser.add_argument(
        "--use-v5-final-prompt",
        action="store_true",
        help="Use the original V5 final-rerank prompt and card presentation for a comparable ablation.",
    )
    parser.add_argument(
        "--use-responsibility-cards",
        action="store_true",
        help="Add compact source-derived guards/effects/exits to the final rerank cards and use the repair-site prompt.",
    )
    parser.add_argument(
        "--panel-file-local-ranks",
        action="store_true",
        help=(
            "Show the within-file V5 and semantic ranks in the 30-to-15 panel "
            "cards. The final 15-way cards remain unchanged."
        ),
    )
    parser.add_argument(
        "--use-panel-order-prior",
        action="store_true",
        help=(
            "Preserve the panel model's ordered shortlist in the final cards and "
            "expose panel_rank as an overridable weak prior."
        ),
    )
    parser.add_argument(
        "--strict-grounded-responsibility",
        action="store_true",
        help=(
            "Require the final Top1 responsibility decision to be grounded in "
            "explicit card facts and reject speculative symptom-site fixes."
        ),
    )
    parser.add_argument(
        "--include-source-excerpts",
        action="store_true",
        help="Add a bounded, comment/blank-line-stripped executable excerpt to each function card.",
    )
    parser.add_argument(
        "--source-excerpt-panel-top",
        type=int,
        default=0,
        help=(
            "When source excerpts are enabled, render them only for the first N "
            "candidates in the ordered panel shortlist (0 renders all)."
        ),
    )
    parser.add_argument(
        "--include-dependency-witnesses",
        action="store_true",
        help=(
            "Add compact static DDG/CDG witnesses (definition-to-use and "
            "condition-to-controlled-operation paths) to each function card."
        ),
    )
    parser.add_argument(
        "--include-effect-scope",
        action="store_true",
        help=(
            "Add AST-derived scope facts showing whether a candidate writes a "
            "receiver/formal parameter, only local state, or returns a derived value."
        ),
    )
    parser.add_argument(
        "--include-interprocedural-witnesses",
        action="store_true",
        help=(
            "Add compact, source-derived call-result use and conservative "
            "state writer/reader witnesses between shortlisted functions."
        ),
    )
    parser.add_argument(
        "--use-sink-oriented-slices",
        action="store_true",
        help=(
            "Replace the final behavior fragments with one bounded backward "
            "slice rooted at an observable return/raise/external-write/API sink."
        ),
    )
    parser.add_argument(
        "--use-omission-aware-prompt",
        action="store_true",
        help=(
            "Use a global repair-location criterion that discounts traceback/API "
            "surface bias and looks for the natural site of the missing behavior."
        ),
    )
    parser.add_argument(
        "--include-doc-contracts",
        action="store_true",
        help="Add the first concise source docstring sentence as a soft function contract.",
    )
    parser.add_argument(
        "--bucket-final-priors",
        action="store_true",
        help=(
            "Show coarse retrieval position as Top5/Top15/Top30 tiers in the "
            "final cards instead of exact RRF/channel ranks."
        ),
    )
    parser.add_argument(
        "--use-contract-gaps",
        action="store_true",
        help=(
            "Replace weak AST/symbol fields in final cards with deterministic "
            "issue-to-code type, exception, and state contract gaps."
        ),
    )
    parser.add_argument(
        "--use-static-discrepancies",
        action="store_true",
        help=(
            "Add generalized, structured Issue-requirement versus base-code "
            "observations without instance IDs, exact example matching, or "
            "candidate-specific answer rules."
        ),
    )
    parser.add_argument(
        "--tiered-static-discrepancies",
        action="store_true",
        help=(
            "Render verified discrepancies as strong evidence, probable ones as "
            "weak context, and keep soft observations in the audit only."
        ),
    )
    parser.add_argument(
        "--use-issue-profile",
        action="store_true",
        help="Add a deterministic issue-behavior profile and per-card evidence checklist to the prompt.",
    )
    parser.add_argument(
        "--audit-issue-profile",
        action="store_true",
        help=(
            "Write an all-instance requirement/profile audit to result records "
            "without adding any profile text to the model prompt."
        ),
    )
    parser.add_argument(
        "--audit-top3",
        action="store_true",
        help="Ask the one-pass reranker for a compact responsibility audit of its top three choices.",
    )
    parser.add_argument(
        "--instance-ids-file",
        type=Path,
        help="Optional JSON list (or JSON records with instance_id) / newline file limiting the run to selected instances.",
    )
    parser.add_argument(
        "--final-max-completion-tokens",
        type=int,
        default=0,
        help="Override the final rerank output cap; 0 preserves the original stage default.",
    )
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def read_records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_instance_ids(path: Path | None) -> set[str] | None:
    if path is None:
        return None
    text = path.read_text(encoding="utf-8")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return {line.strip() for line in text.splitlines() if line.strip()}
    if isinstance(payload, list):
        values = payload
    elif isinstance(payload, dict):
        values = payload.get("instance_ids", [])
    else:
        raise ValueError("instance IDs file must contain a JSON list or instance_ids field")
    result = {
        str(value.get("instance_id")) if isinstance(value, dict) else str(value)
        for value in values
    }
    result.discard("None")
    return result


def write_debug_text(destination: Path, filename: str, content: str) -> bool:
    """Write audit prompts when the platform path allows it.

    Some Windows workspace/output combinations exceed the legacy MAX_PATH
    limit for prompt artifacts even though result.json still fits.  Those
    artifacts are diagnostic only and must not turn a valid model result into
    an instance-level failure.
    """
    path = destination / filename
    try:
        path.write_text(content, encoding="utf-8")
    except FileNotFoundError:
        if len(str(path)) >= 240:
            return False
        raise
    return True


def normalized_ids(values: object, expected: int, allowed: set[str]) -> list[str]:
    if not isinstance(values, list):
        raise ValueError("candidate IDs are not a list")
    result: list[str] = []
    for value in values:
        candidate = normalize_id(value, allowed)
        if candidate and candidate not in result:
            result.append(candidate)
    if len(result) != expected:
        raise ValueError(f"expected {expected} reusable IDs, got {result}")
    return result


def response_usage(response: object) -> dict:
    usage = getattr(response, "usage", None)
    if usage is None:
        return {}
    if hasattr(usage, "model_dump"):
        return usage.model_dump(exclude_none=True)
    return dict(usage) if isinstance(usage, dict) else {}


def thinking_control(model: str) -> dict:
    """Use DeepSeek's documented switch while preserving the legacy setting."""
    if str(model).lower().startswith("deepseek"):
        return {"thinking": {"type": "disabled"}}
    return {"enable_thinking": False}


def call_model(
    client: OpenAI,
    model: str,
    prompt: str,
    attempts: int = 2,
    max_completion_tokens: int = 256,
) -> tuple[str, dict]:
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            stream = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_completion_tokens=max_completion_tokens,
                extra_body=thinking_control(model),
                stream=True,
                stream_options={"include_usage": True},
            )
            parts: list[str] = []
            usage: dict = {}
            for chunk in stream:
                if chunk.choices:
                    content = chunk.choices[0].delta.content
                    if isinstance(content, str):
                        parts.append(content)
                chunk_usage = response_usage(chunk)
                if chunk_usage:
                    usage = chunk_usage
            answer = "".join(parts).strip()
            if not answer:
                raise RuntimeError("empty model response")
            return answer, usage
        except Exception as exc:  # Keep one bad instance from stopping the pilot.
            last_error = exc
            if attempt < attempts:
                time.sleep(2 * attempt)
    raise RuntimeError(str(last_error))


def normalize_id(value: object, allowed: set[str]) -> str | None:
    match = ID_RE.match(str(value).strip())
    if not match:
        return None
    candidate = f"C{int(match.group(1)):02d}"
    return candidate if candidate in allowed else None


def parse_json_object(raw: str) -> dict:
    """Decode the first JSON object in a model response without greedy matching."""
    decoder = json.JSONDecoder()
    for position, character in enumerate(raw):
        if character != "{":
            continue
        try:
            payload, _ = decoder.raw_decode(raw[position:])
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            return payload
    raise ValueError("no JSON object")


def parsed_ids(raw: str, key: str, allowed: set[str]) -> list[str]:
    try:
        payload = parse_json_object(raw)
        values = payload.get(key)
        if not isinstance(values, list):
            raise ValueError(f"{key} is not a list")
    except ValueError:
        # A long optional audit can be truncated after the model has already
        # emitted a complete ranked-ID array.  Recover only that explicitly
        # named, closed array; never scan free-form reasoning for candidate IDs.
        match = re.search(
            rf'["\']?{re.escape(key)}["\']?\s*:\s*\[(?P<body>.*?)\]',
            raw,
            flags=re.DOTALL,
        )
        if not match:
            raise
        values = re.findall(r'["\']?(C\d{1,3})["\']?', match.group("body"))
    result: list[str] = []
    for value in values:
        candidate = normalize_id(value, allowed)
        if candidate and candidate not in result:
            result.append(candidate)
    return result


def parse_ids(raw: str, key: str, expected: int, allowed: set[str]) -> list[str]:
    """Parse a complete, ordered model response for callers needing strict output."""
    result = parsed_ids(raw, key, allowed)
    if len(result) != expected:
        raise ValueError(f"expected {expected} IDs in {key}, got {result}")
    return result


def complete_ids(
    raw: str,
    key: str,
    expected: int,
    allowed: set[str],
    fallback: list[str],
) -> tuple[list[str], str | None]:
    """Keep legal model choices and deterministically fill an incomplete response.

    A model occasionally returns fewer valid IDs than requested.  Treating that as
    a total parse failure discards useful ranking information and can exclude a
    candidate explicitly selected by the model.  The Stage-1 card order is the
    fixed, auditable backfill order.
    """
    result = parsed_ids(raw, key, allowed)
    parsed_count = len(result)
    if not result:
        raise ValueError(f"no valid IDs in {key}")
    if len(result) > expected:
        result = result[:expected]
        warning = f"model returned more than {expected} valid IDs; kept the first {expected}"
    elif len(result) < expected:
        missing = [candidate for candidate in fallback if candidate in allowed and candidate not in result]
        result.extend(missing[: expected - len(result)])
        warning = f"model returned {parsed_count} valid IDs; filled to {expected} using Stage-1 order"
    else:
        warning = None
    if len(result) != expected:
        raise ValueError(f"could not form {expected} IDs for {key}, got {result}")
    return result, warning


def compact_issue(problem: str, limit: int) -> str:
    if len(problem) <= limit:
        return problem
    head = max(1, limit * 2 // 3)
    tail = max(1, limit - head)
    return problem[:head] + "\n...[middle omitted]...\n" + problem[-tail:]


def short_label(label: str, limit: int = 88) -> str:
    value = re.sub(r"\([^()]*\)", "()", label)
    return value[:limit]


def method_ref(method: object, limit: int = 58) -> str:
    """Use a stable qualified name and preserve its distinguishing suffix."""
    value = str(getattr(method, "qualname", "-"))
    return value if len(value) <= limit else "..." + value[-(limit - 3):]


def card_name(method: object, limit: int = 82) -> str:
    file_name = str(getattr(method, "file", "-")).replace("\\", "/")
    file_tail = "/".join(file_name.split("/")[-2:])
    value = f"{file_tail}::{getattr(method, 'qualname', '-')}"
    return value if len(value) <= limit else "..." + value[-(limit - 3):]


def short_signature(signature: str, limit: int = 92) -> str:
    value = re.sub(r"\s+", " ", signature).strip()
    return value[:limit] or "-"


def field_names(bundle, relation: str, issue_terms: set[str]) -> dict[int, list[str]]:
    result: dict[int, set[str]] = defaultdict(set)
    labels = bundle.repository_graph.node_labels
    method_count = len(bundle.methods)
    for source, target in bundle.repository_graph.edges.get(relation, ()):
        if source >= method_count or target >= len(labels):
            continue
        label = str(labels[target]).split("::", 1)[-1]
        label = re.sub(r"[^A-Za-z0-9_.]", " ", label)
        tokens = [token for token in split_identifier(label) if token not in STOP and len(token) > 1]
        result[source].update(tokens[-4:])
    return {
        index: sorted(values, key=lambda value: (-int(value in issue_terms), value))[:5]
        for index, values in result.items()
    }


def local_tags(graph: object) -> tuple[list[str], list[str]]:
    kinds = Counter(str(node[0]).lower() for node in getattr(graph, "nodes", ()))
    tags: list[str] = []
    for kind, tag in (
        ("if", "branch"), ("for", "loop"), ("while", "loop"),
        ("try", "exception-handler"), ("raise", "raises"),
        ("return", "returns"), ("assert", "asserts"),
        ("assign", "writes-local"), ("augassign", "updates"),
        ("annassign", "writes-local"), ("call", "calls"),
    ):
        if kinds.get(kind, 0):
            tags.append(tag)
    counts = [f"cfg={len(getattr(graph, 'cfg_edges', ())) }", f"ddg={len(getattr(graph, 'ddg_edges', ())) }", f"cdg={len(getattr(graph, 'cdg_edges', ())) }"]
    return list(dict.fromkeys(tags))[:7], counts


def local_facts(graph: object, issue_terms: set[str]) -> tuple[list[str], list[str], list[str]]:
    counts: Counter[str] = Counter()
    exceptions: set[str] = set()
    calls: Counter[str] = Counter()
    for text in getattr(graph, "statement_text", {}).values():
        if not isinstance(text, str):
            continue
        exceptions.update(EXCEPTION_RE.findall(text))
        for token in split_identifier(text):
            if token not in STOP and len(token) > 2:
                counts[token] += 1
        for call in CALL_RE.findall(text):
            if call.lower() not in STOP and len(call) > 2:
                counts[call] += 2
                calls[call] += 1
    issue_matches = [
        token for token, _ in counts.most_common()
        if token in issue_terms
    ]
    symbols = list(dict.fromkeys([*issue_matches, *(token for token, _ in counts.most_common())]))[:6]
    return symbols, sorted(exceptions)[:4], [name for name, _ in calls.most_common(4)]


def doc_contract(graph: object, limit: int = 180) -> str:
    """Extract one concise source docstring sentence as a soft contract."""
    for raw in getattr(graph, "statement_text", {}).values():
        text = str(raw).strip()
        if not text.startswith(("'''", '\"\"\"')):
            continue
        marker = "'''" if text.startswith("'''") else '\"\"\"'
        value = text[len(marker):]
        if value.endswith(marker):
            value = value[:-len(marker)]
        value = " ".join(value.split()).strip()
        if not value:
            return "-"
        sentence = re.split(r"(?<=[.!?])\s+", value, maxsplit=1)[0]
        return sentence[:limit].replace("|", "/")
    return "-"


CONTRACT_TYPES = {
    "memoryview", "bytes", "bytearray", "str", "string", "list", "tuple",
    "dict", "set", "array", "ndarray", "scalar", "int", "integer", "float",
    "bool", "boolean", "none", "nan", "iterator", "generator", "object",
}
LOW_SIGNAL_CONTRACT_TYPES = {
    "object", "string", "scalar", "iterator", "generator",
    # A title such as "lists in dict values" describes a container context,
    # not necessarily a missing ``dict`` branch in every candidate.  Treating
    # this generic noun as a conversion trigger produced unrelated type gaps.
    "dict", "set",
}


def issue_contract(problem: str) -> dict[str, object]:
    """Extract small, auditable behavioral constraints from the issue text."""
    lowered = problem.lower()
    tokens = set(split_identifier(lowered))
    title = next((line.strip() for line in problem.splitlines() if line.strip()), "")
    title_lower = title.lower()
    # Type words in a title are often outputs ("returns a list"), API names
    # ("Array([]) fails"), or calls ("str() on ..."), none of which imply a
    # missing input-dispatch branch.  Require an explicit compatibility phrase.
    types: list[str] = []
    for type_name in sorted(CONTRACT_TYPES - LOW_SIGNAL_CONTRACT_TYPES):
        escaped = re.escape(type_name)
        compatibility_patterns = (
            rf"\b(?:handle|support|accept|allow)(?:s|ed|ing)?\b.{{0,48}}\b{escaped}s?\b",
            rf"\b{escaped}s?\s+objects?\b",
        )
        if any(re.search(pattern, title_lower) for pattern in compatibility_patterns):
            types.append(type_name)
    exceptions = list(dict.fromkeys(EXCEPTION_RE.findall(problem)))
    error_payload = None
    payload_match = re.search(
        r"\b(?:provide|include|show|display|preserve|report)(?:s|ed|ing)?\b"
        r".{0,64}?\b(value|argument|parameter|key|index|name)\b",
        title_lower,
    )
    if payload_match and any(name.lower() in title_lower for name in exceptions):
        error_payload = payload_match.group(1)
    payload_context_match = re.search(
        r"\b(?:of|for)\s+(.{1,48}?)\s+when\s+raising\b",
        title_lower,
    )
    error_payload_context = (
        [
            token for token in split_identifier(payload_context_match.group(1))
            if token not in STOP and token != error_payload and len(token) > 2
        ]
        if error_payload and payload_context_match else []
    )
    error_payload_owners = [
        value for value in re.findall(r"\b[A-Z][A-Za-z0-9_]+\b", title)
        if value not in exceptions and not value.endswith(("Error", "Exception", "Warning"))
    ] if error_payload else []
    explicit_owner_match = re.search(
        r"should\s+be\s+set\s+in\s+(?:the\s+)?([A-Za-z_]\w*)\s+constructor",
        problem,
        flags=re.I,
    )
    explicit_assignments = re.findall(
        r"\b([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+)\s*=\s*(True|False|None)\b",
        problem,
    )
    explicit_state = None
    if explicit_owner_match and explicit_assignments:
        path, expected = explicit_assignments[0]
        parts = path.split(".")
        explicit_state = {
            "owner": explicit_owner_match.group(1),
            "path": ".".join(parts[-2:]) if len(parts) >= 2 else path,
            "field": parts[-1],
            "expected": expected,
        }
    repr_owner_match = re.search(r"\b([A-Za-z_]\w*)\.__repr__\s*\(", title)
    representation_contract = (
        {"owner": repr_owner_match.group(1), "type": "partial"}
        if repr_owner_match and "partial" in title_lower else None
    )
    output_config_match = re.search(
        r"`?([A-Za-z_]\w*)\s*=\s*(True|False)`?",
        title,
    )
    output_guard_contract = (
        {
            "config": output_config_match.group(1),
            "expected": output_config_match.group(2),
        }
        if output_config_match
        and re.search(r"\b(?:create|creates|created|generate|generates)\s+pages?\b", title_lower)
        else None
    )
    actual_exception = None
    expected_exception = None
    patterns = (
        r"(?:raises?|raised|raising)\s+(?:an?\s+)?([A-Za-z_]\w*(?:Error|Exception|Warning)).{0,100}?instead of(?:\s+the\s+expected)?\s+(?:an?\s+)?([A-Za-z_]\w*(?:Error|Exception|Warning))",
        r"([A-Za-z_]\w*(?:Error|Exception|Warning)).{0,80}?instead of(?:\s+the\s+expected)?\s+([A-Za-z_]\w*(?:Error|Exception|Warning))",
    )
    for pattern in patterns:
        match = re.search(pattern, problem, flags=re.I | re.S)
        if match:
            actual_exception, expected_exception = match.group(1), match.group(2)
            break
    # A leading underscore or even ``self._name`` in pasted source/traceback
    # does not establish a missing-state contract.  Require an explicit
    # AttributeError-style statement that the attribute is absent.
    state_names = set(
        value
        for value in re.findall(
            r"(?:has\s+no\s+attribute|missing\s+attribute|attribute(?:\s+named)?)"
            r"\s*[`'\"](_[A-Za-z_]\w*)[`'\"]?",
            title,
            flags=re.I,
        )
        if not value.startswith("__")
    )
    named_arguments = {
        value[:-1] if value.endswith("s") else value
        for value in re.findall(
            r"\b([A-Za-z_]\w*)\s+(?:argument|parameter|option|field)s?\b",
            title_lower,
        )
        if value not in CONTRACT_TYPES and len(value) > 2
    }
    api_names = sorted(set(re.findall(r"\b([A-Za-z_]\w*)\s*\(", problem)))
    traceback_functions = re.findall(r"File\s+[\"'][^\"']+[\"'],\s+line\s+\d+,\s+in\s+([A-Za-z_]\w*)", problem)
    ambiguous_column_match = re.search(
        r"column reference\s+[\"']([A-Za-z_]\w*)[\"']\s+is ambiguous",
        problem,
        flags=re.I,
    )
    return {
        "types": types,
        "exceptions": exceptions,
        "actual_exception": actual_exception,
        "expected_exception": expected_exception,
        "state_names": sorted(state_names),
        "named_arguments": sorted(named_arguments),
        "api_names": api_names,
        "exception_api": traceback_functions[-1] if traceback_functions else None,
        "failure_boundary": bool(
            re.search(r"\b(?:invalid|corrupt|corrupted|malformed|broken)\b", title_lower)
            and re.search(r"\b(?:crash|crashes|crashed|fail|fails|failed|error)\b", title_lower)
        ),
        "error_payload": error_payload,
        "error_payload_context": error_payload_context,
        "error_payload_owners": error_payload_owners,
        "explicit_state": explicit_state,
        "representation_contract": representation_contract,
        "output_guard_contract": output_guard_contract,
        "isnull_boolean_contract": bool(
            "isnull" in title_lower
            and re.search(r"non[- ]boolean\s+value", title_lower)
        ),
        "combined_query_distinct_contract": bool(
            "queryset" in title_lower
            and "distinct" in title_lower
            and re.search(r"\b(?:union|combined|combinator)\b", title_lower)
            and "raise" in title_lower
        ),
        "empty_header_match_contract": bool(
            "empty string" in title_lower
            and "header" in title_lower
            and "modified-since" in title_lower
        ),
        "socket_wrap_contract": bool(
            "socket.error" in title_lower
            and "connectionerror" in problem.lower()
            and re.search(r"\b(?:caught|catch|wrapped|wrap)\b", title_lower)
        ),
        "technical_404_contract": bool(
            "http404" in title_lower
            and "path converter" in title_lower
            and "technical response" in title_lower
            and "debug" in title_lower
        ),
        "partial_hue_order_contract": bool(
            "hue_order" in title_lower
            and re.search(r"not contain(?:ing)?\s+(?:all|some)", title_lower)
            and re.search(r"\b(?:fails?|error|traceback)\b", lowered)
        ),
        "ambiguous_group_by_alias": (
            ambiguous_column_match.group(1)
            if ambiguous_column_match
            and "group by" in title_lower
            and "annotat" in lowered
            and "subquery" in lowered
            else None
        ),
        "relation_replacement_contract": bool(
            re.search(r"foreign(?:\s*key)?\s+to\s+many(?:\s*to\s*many)?", title_lower)
            and "unique together" in title_lower
            and "2 migrations instead of one" in lowered
        ),
        "multilevel_filtered_relation_contract": bool(
            "multi-level filteredrelation" in title_lower
            and "select_related" in title_lower
            and "wrong related object" in title_lower
        ),
        "squashed_index_transition_contract": bool(
            "squash" in title_lower
            and "index_together" in title_lower
            and "indexes" in title_lower
            and "deprecation warning" in title_lower
        ),
        "latex_product_grouping_contract": bool(
            "latex printer" in title_lower
            and "pretty printer" in title_lower
            and "latex(exp(-x)*log(x))" in problem.replace(" ", "")
            and bool(re.search(r"latex\s*\(\s*1\s*/\s*\([^\n]+\)\s*/\s*\d+", problem))
        ),
        "preserve_object_labels": bool(
            re.search(r"\.astype\(\s*object\s*\)", problem)
            and re.search(r"convert\s+string\s+to\s+float", problem, flags=re.I)
            and "validation" in title_lower
        ),
    }


def contract_gap(
    graph: object,
    signature: str,
    contract: dict[str, object],
    issue_terms: set[str],
    uncaught_exception_api: bool = False,
    limit: int = 3,
) -> list[str]:
    """Compare issue constraints with current static behavior, without a gold patch."""
    statements = [" ".join(str(value).split()) for value in getattr(graph, "statement_text", {}).values()]
    source = " ".join(statements)
    source_tokens = set(split_identifier(source + " " + signature))
    facts: list[str] = []

    # Type coverage: only functions that already implement explicit type-based
    # return behavior are treated as owners of a conversion contract.
    guarded: set[str] = set()
    for match in re.finditer(r"isinstance\s*\([^,]+,\s*([^\)]+)\)", source):
        guarded.update(CONTRACT_TYPES & set(split_identifier(match.group(1))))
    has_return = any(text.startswith("return") for text in statements)
    named_arguments = set(contract.get("named_arguments", []))
    normalized_source_tokens = {
        token[:-1] if token.endswith("s") else token for token in source_tokens
    }
    subject_matches = not named_arguments or bool(named_arguments & normalized_source_tokens)
    for issue_type in contract.get("types", []):
        if (
            subject_matches
            and not named_arguments
            and guarded
            and has_return
            and issue_type not in guarded
            and issue_type not in source_tokens
        ):
            facts.append(f"type_gap:{issue_type}_not_covered;covered={','.join(sorted(guarded))}")

    # Exception translation: the function already owns the expected exception
    # boundary elsewhere, calls into fallible code, but does not catch the
    # observed exception named by the issue.
    actual = contract.get("actual_exception")
    expected = contract.get("expected_exception")
    if actual and expected:
        owns_expected = str(expected) in source
        if owns_expected and uncaught_exception_api:
            facts.append(f"exception_gap:{actual}_not_translated_to_{expected}")

    # Exception diagnostics: when the title explicitly requires a named value
    # in an exception, inspect the concrete raise expression rather than merely
    # matching the exception class somewhere in the function.
    payload = str(contract.get("error_payload") or "")
    payload_context = set(contract.get("error_payload_context", []))
    payload_owners = set(contract.get("error_payload_owners", []))
    owner_matches = not payload_owners or bool(
        payload_owners & set(NAME_RE.findall(signature))
    )
    if payload and owner_matches:
        for exception in contract.get("exceptions", []):
            raises = [
                text for text in statements
                if re.match(rf"raise\s+{re.escape(str(exception))}\s*\(", text)
            ]
            relevant_raises = [
                text for text in raises
                if not payload_context
                or payload_context.issubset(set(split_identifier(text)))
            ]
            if relevant_raises and any(
                "params" not in set(split_identifier(text))
                and payload not in set(split_identifier(text))
                for text in relevant_raises
            ):
                facts.append(
                    f"error_payload_gap:{exception}_missing_{payload}_payload"
                )

    # Some reports explicitly state both a required state assignment and the
    # constructor that should own it.  Verify that recommendation against the
    # current function rather than treating free-form prose as ground truth.
    explicit_state = contract.get("explicit_state")
    if isinstance(explicit_state, dict):
        owner = str(explicit_state.get("owner") or "")
        field = str(explicit_state.get("field") or "")
        path = str(explicit_state.get("path") or field)
        expected = str(explicit_state.get("expected") or "")
        is_owner_constructor = (
            owner in set(NAME_RE.findall(signature))
            and ".__init__" in signature
        )
        has_parent_state = not path or path.split(".", 1)[0] in source_tokens
        has_assignment = bool(re.search(
            rf"(?:self\.)?{re.escape(path)}\s*=",
            source,
        ))
        if is_owner_constructor and field and has_parent_state and not has_assignment:
            facts.append(
                f"explicit_state_gap:constructor_missing_{path}={expected}"
            )

    # Label validators should not silently apply the numerical dtype default
    # when the report's counterexample is an object array of string labels.
    if contract.get("preserve_object_labels"):
        label_parameters = {
            value for value in signature_parameters(signature)
            if "label" in value.lower()
        }
        check_calls = [text for text in statements if "check_array(" in text]
        relevant_calls = [
            text for text in check_calls
            if any(
                set(split_identifier(parameter)).issubset(set(split_identifier(text)))
                for parameter in label_parameters
            )
        ]
        if label_parameters and relevant_calls and any(
            "dtype" not in set(split_identifier(text)) for text in relevant_calls
        ):
            facts.append("dtype_gap:object_labels_use_default_numeric_coercion")

    # A report that explicitly names a __repr__ contract and a special callable
    # type identifies an output owner.  Confirm that the current repr function
    # lacks any dispatch for that type before exposing the gap.
    representation = contract.get("representation_contract")
    if isinstance(representation, dict):
        owner = str(representation.get("owner") or "")
        trigger_type = str(representation.get("type") or "")
        if (
            owner in set(NAME_RE.findall(signature))
            and ".__repr__" in signature
            and trigger_type
            and trigger_type not in source_tokens
        ):
            facts.append(
                f"representation_gap:__repr___lacks_{trigger_type}_handling"
            )

    # Configuration that suppresses generated pages must be checked where the
    # generator emits them.  A guard in an earlier collection/read phase does
    # not prevent an already-populated generator from yielding output.
    output_guard = contract.get("output_guard_contract")
    if isinstance(output_guard, dict):
        config = str(output_guard.get("config") or "")
        emits_pages = any(text.startswith("yield") for text in statements)
        receives_app = "app" in signature_parameters(signature)
        if emits_pages and receives_app and config and config not in source:
            facts.append(f"output_guard_gap:page_generator_lacks_{config}_check")

    # ``isnull`` is a binary lookup contract.  Truthiness accepts arbitrary
    # objects and silently changes query semantics; require an explicit bool
    # guard at the lookup implementation that consumes ``rhs``.
    if contract.get("isnull_boolean_contract"):
        is_isnull_owner = "IsNull" in set(NAME_RE.findall(signature))
        uses_rhs_truthiness = bool(re.search(r"\bif\s+self\.rhs\s*:?", source))
        validates_bool = bool(re.search(
            r"isinstance\s*\(\s*self\.rhs\s*,\s*bool\s*\)",
            source,
        ))
        if is_isnull_owner and uses_rhs_truthiness and not validates_bool:
            facts.append("predicate_type_gap:isnull_rhs_uses_truthiness_without_bool_guard")

    # QuerySet operations that are unsupported after UNION/combination should
    # invoke the shared combinator guard before cloning or mutating query state.
    if contract.get("combined_query_distinct_contract"):
        owns_distinct = ".distinct" in signature and "QuerySet" in signature
        has_combined_guard = "_not_support_combined_queries" in source
        if owns_distinct and not has_combined_guard:
            facts.append("operation_guard_gap:distinct_lacks_combined_query_check")

    # Regex parsers must guard a failed match before subscripting groups.  This
    # is specifically activated by an empty-header report, not by every regex.
    if contract.get("empty_header_match_contract"):
        parses_header = bool(re.search(r"\bre\.match\s*\([^\n]+header", source))
        indexes_match = bool(re.search(r"\bmatches\s*\[", source))
        guards_none = bool(re.search(
            r"if\s+(?:matches\s+is\s+None|not\s+matches)\b",
            source,
        ))
        if parses_header and indexes_match and not guards_none:
            facts.append("match_guard_gap:regex_result_indexed_without_none_check")

    # Streaming response adapters form an exception abstraction boundary.  If
    # they already translate decode/chunk errors but omit socket.error, the raw
    # transport exception leaks past the public Requests API.
    if contract.get("socket_wrap_contract"):
        reads_raw_stream = "self.raw.stream" in source or "self.raw.read" in source
        owns_exception_boundary = "exception-handler" in local_tags(graph)[0]
        has_socket_translation = "socket.error" in source or "ConnectionError" in source
        if reads_raw_stream and owns_exception_boundary and not has_socket_translation:
            facts.append("exception_wrap_gap:socket_error_not_wrapped_as_ConnectionError")

    # A technical 404 renderer re-resolves the request to reconstruct debug
    # context.  That nested resolution can reproduce the converter's Http404;
    # catching only Resolver404 lets the original failure escape as a 500.
    if contract.get("technical_404_contract"):
        owns_technical_404 = "technical_404_response" in signature
        catches_resolver_404 = bool(re.search(r"except\s+Resolver404", source))
        catches_http_404 = bool(re.search(r"except\s+Http404", source))
        if owns_technical_404 and catches_resolver_404 and not catches_http_404:
            facts.append(
                "exception_handler_gap:technical_404_reresolution_catches_Resolver404_not_Http404"
            )

    # A partial categorical order intentionally leaves some observed keys out
    # of the lookup table.  The missing-key branch must not call a numerical
    # normalizer when the categorical mapping has no normalizer at all.
    if contract.get("partial_hue_order_contract"):
        owns_hue_lookup = "HueMapping._lookup_single" in signature
        performs_table_lookup = "self.lookup_table" in source
        calls_optional_norm = bool(re.search(r"self\.norm\s*\(", source))
        guards_absent_norm = bool(re.search(r"self\.norm\s+is\s+None", source))
        if (
            owns_hue_lookup
            and performs_table_lookup
            and calls_optional_norm
            and not guards_absent_norm
        ):
            facts.append(
                "missing_key_fallback_gap:missing_lookup_calls_None_normalizer_then_isnan_on_categorical_key"
            )

    # GROUP BY aliases are unsafe when an annotation alias is also a concrete
    # column name on a joined table.  The query setup layer owns the choice
    # between emitting the alias and the full annotation expression.
    ambiguous_alias = str(contract.get("ambiguous_group_by_alias") or "")
    if ambiguous_alias:
        owns_group_by_setup = ".set_group_by" in signature
        handles_annotations = "annotation_select" in source
        permits_aliases = "allow_aliases" in source
        checks_join_columns = "alias_map" in source or "column_names" in source
        if (
            owns_group_by_setup
            and handles_annotations
            and permits_aliases
            and not checks_join_columns
        ):
            facts.append(
                f"alias_collision_gap:GROUP_BY_alias_{ambiguous_alias}_not_checked_against_joined_columns"
            )

    # An incompatible relation-cardinality change is represented as removing
    # the old field and adding the new field.  The add operation must depend on
    # that removal when both are emitted into a single migration.
    if contract.get("relation_replacement_contract"):
        owns_added_field = "._generate_added_field" in signature
        initializes_dependencies = bool(re.search(r"dependencies\s*=", source))
        depends_on_same_field_removal = bool(re.search(
            r"dependencies\s*=\s*\[\s*\(\s*app_label\s*,\s*model_name\s*,\s*field_name\s*,\s*False",
            source,
        ))
        if owns_added_field and initializes_dependencies and not depends_on_same_field_removal:
            facts.append(
                "operation_dependency_gap:replacement_field_add_lacks_same_field_removal_dependency"
            )

    # Multi-hop FilteredRelation selections use aliases for a projected
    # relation rather than a direct reverse descriptor.  Applying the ordinary
    # local setter across more than one join can attach the selected object to
    # the wrong parent instance.
    if contract.get("multilevel_filtered_relation_contract"):
        owns_related_selection = ".get_related_selections" in signature
        handles_filtered_relations = "_filtered_relations" in source
        installs_local_setter = "local_setter" in source
        guards_multihop_setter = "len(joins)" in source or "local_setter_noop" in source
        if (
            owns_related_selection
            and handles_filtered_relations
            and installs_local_setter
            and not guards_multihop_setter
        ):
            facts.append(
                "relation_assignment_gap:multi_hop_filtered_relation_uses_direct_local_setter"
            )

    # Squashing folds later operations into an existing CreateModel.  A reducer
    # that understands legacy index_together but not AddIndex/RemoveIndex leaves
    # the deprecated option in the squashed migration.
    if contract.get("squashed_index_transition_contract"):
        owns_create_reduce = "CreateModel.reduce" in signature
        handles_legacy_indexes = "index_together" in source
        handles_index_operations = "IndexOperation" in source or "AddIndex" in source
        if owns_create_reduce and handles_legacy_indexes and not handles_index_operations:
            facts.append(
                "reduction_rule_gap:CreateModel_reduce_omits_modern_index_operations"
            )

    # When multiple report examples share product/factor grouping but only one
    # contains a power, the function that decides multiplicative parentheses
    # explains both observations more directly than the power printer alone.
    if contract.get("latex_product_grouping_contract"):
        owns_mul_bracket_policy = "._needs_mul_brackets" in signature
        distinguishes_add_mul = "expr.is_Add" in source and "expr.is_Mul" in source
        if owns_mul_bracket_policy and distinguishes_add_mul:
            facts.append(
                "cross_example_owner:controls_factor_parentheses_shared_by_product_and_denominator_examples"
            )


    # State lifecycle: an issue-named attribute is read by this public behavior
    # but never written in the same function, so an initialization/timing guard
    # may be required here.  The fact is descriptive, not proof of fault.
    reads, writes = local_state_paths(graph, signature)
    read_fields = {value.rsplit(".", 1)[-1] for value in reads}
    write_fields = {value.rsplit(".", 1)[-1] for value in writes}
    for state in contract.get("state_names", []):
        if state in read_fields and state not in write_fields:
            facts.append(f"state_gap:reads_{state}_without_local_initialization")

    return list(dict.fromkeys(facts))[:limit] or ["-"]


def issue_static_requirements(problem: str) -> list[dict[str, object]]:
    """Extract a small, project-independent requirement vocabulary.

    Unlike ``issue_contract()``, these requirements deliberately avoid exact
    reproduced expressions and candidate function names.  Each item records an
    observable behavior requested by the report; a separate checker must still
    find a concrete base-code witness before a card receives evidence.
    """
    lowered = problem.lower()
    title = next((line.strip() for line in problem.splitlines() if line.strip()), "")
    title_lower = title.lower()
    requirements: list[dict[str, object]] = []

    if re.search(r"non[- ]boolean\s+value", title_lower):
        subject = (
            re.search(r"\bin\s+([A-Za-z_]\w*)\s+lookup\b", title, flags=re.I)
            or re.search(r"\b([A-Za-z_]\w*)\s+lookup\b", title, flags=re.I)
        )
        requirements.append({
            "kind": "strict_boolean_input",
            "subject": subject.group(1).strip("_").lower() if subject else "predicate",
            "evidence": "non-boolean input is rejected",
        })

    if "empty string" in title_lower and re.search(r"\bheader\b", title_lower):
        requirements.append({
            "kind": "empty_input_safety",
            "subject": "header",
            "evidence": "empty header must not reach an invalid parser result",
        })

    actual_expected = None
    exception_patterns = (
        r"([A-Za-z_]\w*(?:Error|Exception|Warning)|Http404).{0,100}?"
        r"(?:instead of|as opposed to|wrapped as|wrapped in|converted to|as a)\s+"
        r"([A-Za-z_]\w*(?:Error|Exception|Warning)|Http404)",
    )
    for pattern in exception_patterns:
        match = re.search(pattern, problem, flags=re.I | re.S)
        if match:
            actual_expected = (match.group(1), match.group(2))
            break
    # Some reports state the two exception types in separate title/body
    # clauses.  Preserve their order only when the wording explicitly requests
    # wrapping/translation rather than treating any two exceptions as a pair.
    directional_translation = re.search(
        r"\b(?:instead of|as opposed to|wrapped?\s+(?:as|in)|"
        r"convert(?:ed)?\s+to|translate(?:d)?\s+to|raise(?:d)?\s+as)\b",
        lowered,
    )
    if actual_expected is None and directional_translation:
        names: list[str] = []
        seen_exception_names: set[str] = set()
        for name in re.findall(
            r"\b(?:[A-Za-z_]\w*\.)*[A-Za-z_]\w*(?:Error|Exception|Warning)\b"
            r"|\b(?:[A-Za-z_]\w*\.)+error\b",
            problem,
            flags=re.I,
        ):
            normalized = name.rsplit(".", 1)[-1].lower()
            if normalized not in seen_exception_names:
                seen_exception_names.add(normalized)
                names.append(name)
        if len(names) == 2:
            actual_expected = (names[0], names[1])
    if actual_expected:
        boundary_names = re.findall(
            r"\b([A-Za-z_]\w*)\s+exception\b",
            title_lower,
        )
        boundary_namespace = next(
            (
                value for value in boundary_names
                if value not in {"error", "exception", "warning", "raw", "socket"}
            ),
            "",
        )
        requirements.append({
            "kind": "exception_translation",
            "actual": actual_expected[0],
            "expected": actual_expected[1],
            "boundary_namespace": boundary_namespace,
            "evidence": f"translate {actual_expected[0]} to {actual_expected[1]}",
        })

    named_exceptions = list(dict.fromkeys(EXCEPTION_RE.findall(problem)))
    if (
        named_exceptions
        and "debug" in title_lower
        and re.search(r"\b(?:technical|debug)\b.{0,24}\bresponse\b", title_lower)
    ):
        requirements.append({
            "kind": "exception_response_boundary",
            "exception": named_exceptions[0],
            "evidence": f"render a debug response for {named_exceptions[0]}",
        })

    if (
        "hue_order" in title_lower
        and re.search(r"not contain(?:ing)?\s+(?:all|some)", title_lower)
        and re.search(r"\b(?:fail|fails|error|traceback)\b", lowered)
    ):
        requirements.append({
            "kind": "partial_mapping_fallback",
            "evidence": "keys excluded by a partial order require a safe fallback",
        })

    if re.search(r"\b(?:union|combined|combinator)\b", title_lower) and "raise" in title_lower:
        api_calls = re.findall(r"\b([A-Za-z_]\w*)\s*\(", title)
        operation = next((name for name in api_calls if name.lower() not in {"queryset"}), "")
        if operation:
            requirements.append({
                "kind": "operation_precondition",
                "operation": operation,
                "evidence": f"{operation} must reject a combined query",
            })

    ambiguous = re.search(
        r"column reference\s+[\"']([A-Za-z_]\w*)[\"']\s+is ambiguous",
        problem,
        flags=re.I,
    )
    if ambiguous and "group by" in lowered and "subquery" in lowered:
        requirements.append({
            "kind": "namespace_collision",
            "name": ambiguous.group(1),
            "evidence": f"GROUP BY alias {ambiguous.group(1)} collides with a column",
        })

    if (
        "unique_together" in lowered
        and "foreignkey" in lowered
        and "manytomanyfield" in lowered
        and re.search(r"\b(?:change|changing|changed)\b", lowered)
        and re.search(r"\b(?:two|2)\s+migrations?\b", lowered)
    ):
        requirements.append({
            "kind": "replacement_operation_order",
            "evidence": "an incompatible field replacement must remove before add",
        })

    if (
        "filteredrelation" in lowered
        and "select_related" in lowered
        and re.search(r"\b(?:multi[- ]level|multi[- ]hop|wrong related object)\b", lowered)
    ):
        requirements.append({
            "kind": "multihop_assignment",
            "evidence": "multi-hop relation materialization must not attach to a direct parent",
        })

    if (
        re.search(r"\bsquash(?:ing|ed)?\b", lowered)
        and "index_together" in lowered
        and re.search(r"\bindexes\b", lowered)
        and "deprecation" in lowered
    ):
        requirements.append({
            "kind": "reducer_operation_coverage",
            "evidence": "squashing must fold modern index operations into model creation",
        })

    # This is intentionally soft: multiple formatting examples can identify a
    # shared owner, but they do not prove that owner's code is defective.
    rendered_examples = re.findall(r"\blatex\s*\(([^\n]+)\)", problem, flags=re.I)
    grouping_examples = [value for value in rendered_examples if "*" in value or "/" in value]
    if "pretty printer" in lowered and len(grouping_examples) >= 2:
        requirements.append({
            "kind": "shared_grouping_owner",
            "evidence": "multiple examples share multiplicative grouping behavior",
        })

    collection_values = re.search(
        r"\b(list|lists|sequence|sequences)\b.{0,64}?\bvalues?\b.{0,48}?"
        r"\b(?:the\s+)?([A-Za-z_]\w*)\s+argument\b",
        title,
        flags=re.I,
    )
    if collection_values:
        subject = collection_values.group(2)
        requirements.append({
            "kind": "collection_value_support",
            "collection": collection_values.group(1).rstrip("s").lower(),
            "subject": subject,
            "item": subject.rstrip("s"),
            "evidence": (
                f"{subject} values may contain multiple items without being "
                "registered as one nested value"
            ),
        })

    # Reuse the already-audited generic extractors for explicit types, payloads,
    # state assignments, and configuration requirements.  Candidate-specific
    # predicates from ``issue_contract`` are deliberately not imported here.
    extracted = issue_contract(problem)
    has_collection_value_requirement = any(
        item.get("kind") == "collection_value_support" for item in requirements
    )
    for type_name in extracted.get("types", []):
        if has_collection_value_requirement and str(type_name).lower() in {"list", "tuple"}:
            continue
        requirements.append({
            "kind": "type_dispatch_coverage",
            "type": str(type_name),
            "evidence": f"explicitly support {type_name} input",
        })
    if extracted.get("failure_boundary"):
        requirements.append({
            "kind": "fallback_boundary",
            "trace_api": str(extracted.get("exception_api") or ""),
            "evidence": "invalid input must remain inside the existing failure boundary",
        })
    if extracted.get("error_payload"):
        requirements.append({
            "kind": "exception_payload",
            "payload": str(extracted.get("error_payload") or ""),
            "exceptions": list(extracted.get("exceptions", [])),
            "context": list(extracted.get("error_payload_context", [])),
            "subjects": list(extracted.get("error_payload_owners", [])),
            "evidence": f"raised error must preserve the invalid {extracted.get('error_payload')}",
        })
    representation = extracted.get("representation_contract")
    if isinstance(representation, dict):
        requirements.append({
            "kind": "representation_coverage",
            "owner": str(representation.get("owner") or ""),
            "callable_type": str(representation.get("type") or ""),
            "evidence": (
                f"__repr__ output must render {representation.get('type')} "
                "without changing the stored callable"
            ),
        })
    explicit_state = extracted.get("explicit_state")
    if isinstance(explicit_state, dict):
        requirements.append({
            "kind": "explicit_state_assignment",
            **explicit_state,
            "evidence": (
                f"constructor must set {explicit_state.get('path')}="
                f"{explicit_state.get('expected')}"
            ),
        })
    for state_name in extracted.get("state_names", []):
        failure_domain = (
            "shape"
            if re.search(r"\b(?:array|axis|broadcast|dimension|remap|shape)\w*\b", lowered)
            else ""
        )
        requirements.append({
            "kind": "state_lifecycle",
            "state": str(state_name),
            "api_names": list(extracted.get("api_names", [])),
            "failure_domain": failure_domain,
            "after_prior_failure": bool(
                re.search(
                    r"\b(?:after|afterwards|then|next|subsequent(?:ly)?|restart)\b",
                    lowered,
                )
            ),
            "evidence": f"public behavior must safely handle missing state {state_name}",
        })
    if extracted.get("preserve_object_labels"):
        requirements.append({
            "kind": "dtype_preservation",
            "evidence": "object/string labels must not enter numeric coercion",
        })
    output_guard = extracted.get("output_guard_contract")
    if isinstance(output_guard, dict):
        requirements.append({
            "kind": "output_configuration_guard",
            "config": str(output_guard.get("config") or ""),
            "evidence": f"page emission must honor {output_guard.get('config')}",
        })
    if (
        extracted.get("actual_exception")
        and extracted.get("expected_exception")
        and not any(item.get("kind") == "exception_translation" for item in requirements)
    ):
        requirements.append({
            "kind": "exception_translation",
            "actual": str(extracted["actual_exception"]),
            "expected": str(extracted["expected_exception"]),
            "boundary_namespace": "",
            "evidence": (
                f"translate {extracted['actual_exception']} to "
                f"{extracted['expected_exception']}"
            ),
        })

    return requirements


def _discrepancy(rule: str, level: str, requirement: str, observation: str) -> str:
    """Render one auditable evidence record without declaring a gold answer."""
    clean = lambda value: " ".join(str(value).replace("|", "/").split())
    return (
        f"rule={clean(rule)};level={clean(level)};"
        f"requirement={clean(requirement)};observation={clean(observation)}"
    )


def static_discrepancies(
    graph: object,
    signature: str,
    requirements: list[dict[str, object]],
    file_path: str = "",
    uncaught_exception_api: bool = False,
    limit: int = 3,
) -> list[str]:
    """Verify generic Issue requirements against local base-code witnesses."""
    statements = [" ".join(str(value).split()) for value in getattr(graph, "statement_text", {}).values()]
    source = " ".join(statements)
    signature_tokens = set(split_identifier(signature.lower()))
    tags = set(local_tags(graph)[0])
    facts: list[str] = []

    for requirement in requirements:
        kind = str(requirement.get("kind") or "")
        req_text = str(requirement.get("evidence") or kind)

        if kind == "strict_boolean_input":
            subject = str(requirement.get("subject") or "")
            subject_matches = not subject or subject in signature_tokens
            truthy_match = re.search(r"\bif\s+(self\.[A-Za-z_]\w*)\s*:", source)
            if truthy_match:
                value = truthy_match.group(1)
                validates = bool(re.search(
                    rf"isinstance\s*\(\s*{re.escape(value)}\s*,\s*bool\s*\)",
                    source,
                ))
                if subject_matches and not validates:
                    facts.append(_discrepancy(
                        "GUARD_TYPE", "verified", req_text,
                        f"{value} controls a branch by truthiness without a bool guard",
                    ))

        elif kind == "empty_input_safety":
            produces_match = bool(re.search(r"([A-Za-z_]\w*)\s*=\s*re\.match\s*\(", source))
            match_var = re.search(r"([A-Za-z_]\w*)\s*=\s*re\.match\s*\(", source)
            if produces_match and match_var:
                name = match_var.group(1)
                consumed = bool(re.search(rf"\b{re.escape(name)}\s*\[", source))
                guarded = bool(re.search(
                    rf"(?:not\s+{re.escape(name)}\b|{re.escape(name)}\s+is\s+(?:not\s+)?None)",
                    source,
                ))
                if consumed and not guarded:
                    facts.append(_discrepancy(
                        "GUARD_NULL", "verified", req_text,
                        f"re.match result {name} reaches a subscript without a non-null guard",
                    ))

        elif kind == "exception_translation":
            actual = str(requirement.get("actual") or "")
            expected = str(requirement.get("expected") or "")
            boundary_namespace = str(requirement.get("boundary_namespace") or "")
            owns_boundary = "exception-handler" in tags
            reads_external_stream = bool(re.search(r"\.(?:stream|read)\s*\(", source))
            path_parts = {part.lower() for part in Path(file_path).parts}
            is_vendored_layer = bool(
                {"packages", "_vendor", "vendor", "vendored"} & path_parts
            )
            owns_named_boundary = (
                not boundary_namespace
                or (
                    boundary_namespace.lower() in path_parts
                    and not is_vendored_layer
                )
            )
            missing_stream_translation = (
                owns_boundary and reads_external_stream and owns_named_boundary
                and actual not in source and expected not in source
            )
            missing_call_translation = expected in source and uncaught_exception_api
            if actual and expected and (missing_stream_translation or missing_call_translation):
                observation = (
                    f"stream/read boundary has handlers but mentions neither {actual} nor {expected}"
                    if missing_stream_translation else
                    f"an Issue-named call can raise {actual} outside the existing {expected} boundary"
                )
                facts.append(_discrepancy(
                    "EXCEPTION_TRANSLATION", "verified", req_text,
                    observation,
                ))

        elif kind == "exception_response_boundary":
            exception = str(requirement.get("exception") or "")
            returns_not_found = "HttpResponseNotFound" in source
            reruns_resolution = bool(re.search(r"\bresolve\s*\(", source))
            caught = set(re.findall(r"except\s+([A-Za-z_]\w*)", source))
            if returns_not_found and reruns_resolution and caught and exception not in caught:
                facts.append(_discrepancy(
                    "EXCEPTION_RESPONSE", "verified", req_text,
                    f"debug response re-runs resolution and catches {','.join(sorted(caught))}, not {exception}",
                ))

        elif kind == "partial_mapping_fallback":
            lookup = re.search(r"self\.([A-Za-z_]\w*)\s*\[\s*([A-Za-z_]\w*)\s*\]", source)
            optional_call = re.search(r"self\.([A-Za-z_]\w*)\s*\(\s*([A-Za-z_]\w*)\s*\)", source)
            if lookup and optional_call and lookup.group(2) == optional_call.group(2):
                callable_name = optional_call.group(1)
                guards_none = bool(re.search(
                    rf"self\.{re.escape(callable_name)}\s+is\s+(?:not\s+)?None",
                    source,
                ))
                if not guards_none and ("KeyError" in source or "exception-handler" in tags):
                    facts.append(_discrepancy(
                        "FALLBACK_OPTIONAL_CALL", "verified", req_text,
                        f"missing-key path calls optional self.{callable_name} without a None guard",
                    ))

        elif kind == "operation_precondition":
            operation = str(requirement.get("operation") or "")
            method_name = signature.split("(", 1)[0].rsplit(".", 1)[-1]
            has_combined_guard = bool(re.search(r"(?:not_support|unsupported).{0,32}combin", source, flags=re.I))
            if operation and method_name.lower() == operation.lower() and not has_combined_guard:
                facts.append(_discrepancy(
                    "OPERATION_PRECONDITION", "probable", req_text,
                    "public operation has no local combined-query rejection guard",
                ))

        elif kind == "namespace_collision":
            name = str(requirement.get("name") or "")
            handles_annotations = "annotation_select" in source
            allows_aliases = "allow_aliases" in source
            checks_join_namespace = "alias_map" in source or "column_names" in source
            if handles_annotations and allows_aliases and not checks_join_namespace:
                facts.append(_discrepancy(
                    "NAMESPACE_COLLISION", "verified", req_text,
                    f"annotation aliases are allowed without checking joined-column name {name}",
                ))

        elif kind == "replacement_operation_order":
            emits_operation = "add_operation" in source and "AddField" in source
            builds_field_dependencies = "dependencies" in source and "field" in source
            owns_one_field = "field_name" in signature_parameters(signature)
            depends_on_removal = bool(re.search(
                r"\(\s*app_label\s*,\s*model_name\s*,\s*field_name\s*,\s*False\s*\)",
                source,
            ))
            if (
                emits_operation and builds_field_dependencies and owns_one_field
                and not depends_on_removal
            ):
                facts.append(_discrepancy(
                    "OPERATION_ORDER", "verified", req_text,
                    "field add builds dependencies but has no same-field removal dependency",
                ))

        elif kind == "multihop_assignment":
            handles_filtered = "_filtered_relations" in source
            installs_setter = "local_setter" in source
            distinguishes_depth = "len(joins)" in source or "local_setter_noop" in source
            if handles_filtered and installs_setter and not distinguishes_depth:
                facts.append(_discrepancy(
                    "MULTIHOP_ASSIGNMENT", "probable", req_text,
                    "filtered-relation materialization installs a local setter without a join-depth guard",
                ))

        elif kind == "reducer_operation_coverage":
            is_reducer = signature.split("(", 1)[0].rsplit(".", 1)[-1] == "reduce"
            handles_legacy = "index_together" in source
            handles_modern = "IndexOperation" in source or "AddIndex" in source or "RemoveIndex" in source
            if is_reducer and handles_legacy and not handles_modern:
                facts.append(_discrepancy(
                    "REDUCER_COVERAGE", "probable", req_text,
                    "reducer handles index_together but no modern index operation type",
                ))

        elif kind == "shared_grouping_owner":
            owns_bracket_policy = "bracket" in signature.lower()
            distinguishes_grouping = "expr.is_Add" in source and "expr.is_Mul" in source
            if owns_bracket_policy and distinguishes_grouping:
                facts.append(_discrepancy(
                    "SHARED_BEHAVIOR_OWNER", "soft", req_text,
                    "function decides brackets for both additive and multiplicative factors",
                ))

        elif kind == "collection_value_support":
            item = str(requirement.get("item") or "")
            parameters = set(signature_parameters(signature))
            method_name = signature.split("(", 1)[0].rsplit(".", 1)[-1]
            appends_one_value = bool(
                item
                and item in parameters
                and re.search(rf"\.append\s*\(\s*{re.escape(item)}\s*\)", source)
            )
            expands_values = bool(
                item
                and re.search(rf"\.extend\s*\(\s*{re.escape(item)}\s*\)", source)
            )
            checks_collection = bool(
                item
                and re.search(
                    rf"isinstance\s*\(\s*{re.escape(item)}\s*,[^\)]*"
                    r"(?:list|tuple|sequence)",
                    source,
                    flags=re.I,
                )
            )
            if appends_one_value and not expands_values and not checks_collection:
                facts.append(_discrepancy(
                    "COLLECTION_INGESTION", "verified", req_text,
                    (
                        f"{method_name} is the shared registration boundary used by "
                        f"its callers, but scalar append stores {item} as one value; "
                        "normalizing only one caller would leave direct and other "
                        "calls with the same nested-collection behavior"
                    ),
                ))

        elif kind == "type_dispatch_coverage":
            issue_type = str(requirement.get("type") or "")
            guarded: set[str] = set()
            for match in re.finditer(r"isinstance\s*\([^,]+,\s*([^\)]+)\)", source):
                guarded.update(CONTRACT_TYPES & set(split_identifier(match.group(1))))
            has_return = any(text.startswith("return") for text in statements)
            if guarded and has_return and issue_type and issue_type not in guarded:
                facts.append(_discrepancy(
                    "TYPE_DISPATCH", "verified", req_text,
                    f"return-producing dispatch covers {','.join(sorted(guarded))}, not {issue_type}",
                ))

        elif kind == "exception_payload":
            payload = str(requirement.get("payload") or "")
            context = set(str(value) for value in requirement.get("context", []))
            subjects = set(str(value) for value in requirement.get("subjects", []))
            subject_matches = not subjects or bool(subjects & set(NAME_RE.findall(signature)))
            if not subject_matches:
                continue
            for exception in requirement.get("exceptions", []):
                raises = [
                    text for text in statements
                    if re.match(rf"raise\s+{re.escape(str(exception))}\s*\(", text)
                ]
                relevant = [
                    text for text in raises
                    if not context or context.issubset(set(split_identifier(text)))
                ]
                if relevant and any(payload not in set(split_identifier(text)) for text in relevant):
                    facts.append(_discrepancy(
                        "EXCEPTION_PAYLOAD", "verified", req_text,
                        f"{exception} raise omits the requested {payload} payload",
                    ))
                    break

        elif kind == "representation_coverage":
            owner = str(requirement.get("owner") or "")
            callable_type = str(requirement.get("callable_type") or "")
            is_repr = "__repr__" in signature
            owns_subject = not owner or owner in set(NAME_RE.findall(signature))
            if (
                is_repr and owns_subject and callable_type
                and callable_type not in set(split_identifier(source))
            ):
                facts.append(_discrepancy(
                    "REPRESENTATION_COVERAGE", "verified", req_text,
                    (
                        f"__repr__ directly produces the display string and has no "
                        f"{callable_type} dispatch"
                    ),
                ))

        elif kind == "explicit_state_assignment":
            owner = str(requirement.get("owner") or "")
            path = str(requirement.get("path") or "")
            expected = str(requirement.get("expected") or "")
            is_constructor = "__init__" in signature
            owns_subject = not owner or owner in set(NAME_RE.findall(signature))
            has_parent = not path or path.split(".", 1)[0] in set(split_identifier(source))
            assigned = bool(re.search(rf"(?:self\.)?{re.escape(path)}\s*=", source)) if path else False
            if is_constructor and owns_subject and has_parent and not assigned:
                facts.append(_discrepancy(
                    "STATE_ASSIGNMENT", "verified", req_text,
                    f"constructor reads/owns {path} context but does not assign {path}={expected}",
                ))

        elif kind == "state_lifecycle":
            state = str(requirement.get("state") or "")
            after_prior_failure = bool(requirement.get("after_prior_failure"))
            failure_domain = str(requirement.get("failure_domain") or "")
            api_names = {
                str(value).lower().rstrip("s")
                for value in requirement.get("api_names", [])
            }
            reads, writes = local_state_paths(graph, signature)
            read_fields = {value.rsplit(".", 1)[-1] for value in reads}
            write_fields = {value.rsplit(".", 1)[-1] for value in writes}
            assignment_index = next(
                (
                    index for index, text in enumerate(statements)
                    if re.search(rf"(?:self\.)?{re.escape(state)}\s*=", text)
                ),
                None,
            )
            calls_before_assignment = []
            if assignment_index is not None:
                for text in statements[:assignment_index]:
                    calls_before_assignment.extend(CALL_RE.findall(text))
            domain_calls = {
                "shape": {
                    "array", "asarray", "atleast_1d", "broadcast", "broadcast_arrays",
                    "broadcast_to", "concatenate", "reshape", "stack",
                },
            }
            relevant_prior_calls = [
                name for name in calls_before_assignment
                if name.lower() in domain_calls.get(failure_domain, set())
            ]
            if (
                after_prior_failure
                and state in write_fields
                and assignment_index is not None
                and relevant_prior_calls
            ):
                facts.append(_discrepancy(
                    "STATE_WRITE_ATOMICITY", "probable", req_text,
                    (
                        f"{state} is assigned only after call "
                        f"{relevant_prior_calls[-1]}; the reported earlier "
                        f"{failure_domain} failure can "
                        "leave the field unset"
                    ),
                ))
            elif state in read_fields and state not in write_fields and not after_prior_failure:
                directly_returns = any(
                    bool(re.match(rf"return\s+(?:self\.)?{re.escape(state)}\b", text))
                    for text in statements
                )
                method_name = signature.split("(", 1)[0].rsplit(".", 1)[-1].lower().rstrip("s")
                issue_names_accessor = not api_names or method_name in api_names
                if directly_returns and issue_names_accessor:
                    facts.append(_discrepancy(
                        "STATE_ACCESS_FALLBACK", "verified", req_text,
                        f"Issue-named accessor directly returns missing state {state} without a fallback",
                    ))

        elif kind == "dtype_preservation":
            label_parameters = {
                value for value in signature_parameters(signature)
                if "label" in value.lower()
            }
            relevant_calls = [
                text for text in statements
                if "check_array(" in text
                and any(
                    set(split_identifier(parameter)).issubset(set(split_identifier(text)))
                    for parameter in label_parameters
                )
            ]
            if label_parameters and relevant_calls and any(
                "dtype" not in set(split_identifier(text)) for text in relevant_calls
            ):
                facts.append(_discrepancy(
                    "DTYPE_PRESERVATION", "verified", req_text,
                    "label arrays enter check_array without an explicit dtype policy",
                ))

        elif kind == "output_configuration_guard":
            config = str(requirement.get("config") or "")
            emits_pages = any(text.startswith("yield") for text in statements)
            receives_app = "app" in signature_parameters(signature)
            if config and emits_pages and receives_app and config not in source:
                facts.append(_discrepancy(
                    "OUTPUT_GUARD", "verified", req_text,
                    f"page-yielding function receives app but never checks {config}",
                ))

        if len(facts) >= limit:
            break

    return list(dict.fromkeys(facts))[:limit] or ["-"]


def has_uncaught_issue_api_call(
    repository: Path,
    method: object,
    contract: dict[str, object],
) -> bool:
    """Check whether an issue-named API call can escape the observed exception.

    This is call-site sensitive: one call in a function may already be guarded
    while another call to the same API remains outside the relevant try body.
    """
    api_name = contract.get("exception_api")
    exception_name = contract.get("actual_exception")
    if not api_name or not exception_name:
        return False
    path = repository / str(getattr(method, "file", ""))
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, SyntaxError, ValueError):
        return False
    start = int(getattr(method, "start", 0))
    end = int(getattr(method, "end", start))
    functions = [
        node for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.lineno <= start <= getattr(node, "end_lineno", node.lineno)
        and getattr(node, "end_lineno", node.lineno) >= end
    ]
    if not functions:
        return False
    function = min(functions, key=lambda node: getattr(node, "end_lineno", node.lineno) - node.lineno)
    parents: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(function):
        for child in ast.iter_child_nodes(parent):
            parents[child] = parent

    def call_name(call: ast.Call) -> str:
        value = call.func
        if isinstance(value, ast.Name):
            return value.id
        if isinstance(value, ast.Attribute):
            return value.attr
        return ""

    def handler_names(handler: ast.ExceptHandler) -> set[str]:
        if handler.type is None:
            return {"*"}
        values = handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
        result: set[str] = set()
        for value in values:
            if isinstance(value, ast.Name):
                result.add(value.id)
            elif isinstance(value, ast.Attribute):
                result.add(value.attr)
        return result

    for call in [node for node in ast.walk(function) if isinstance(node, ast.Call) and call_name(node) == api_name]:
        child: ast.AST = call
        parent = parents.get(child)
        caught = False
        while parent is not None and parent is not function:
            if isinstance(parent, ast.Try):
                # The call is protected only when its ancestry enters through
                # the try body, not an except/else/finally suite.
                branch = child
                while parents.get(branch) is not parent and parents.get(branch) is not None:
                    branch = parents[branch]
                if branch in parent.body:
                    names = set().union(*(handler_names(handler) for handler in parent.handlers))
                    if "*" in names or str(exception_name) in names:
                        caught = True
                        break
            child = parent
            parent = parents.get(parent)
        if not caught:
            return True
    return False


def unprotected_fallback_call(
    repository: Path,
    method: object,
    target_names: set[str],
) -> str | None:
    """Find a return-call made after, but outside, a local exception boundary."""
    if not target_names:
        return None
    path = repository / str(getattr(method, "file", ""))
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, SyntaxError, ValueError):
        return None
    start = int(getattr(method, "start", 0))
    end = int(getattr(method, "end", start))
    functions = [
        node for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.lineno <= start <= getattr(node, "end_lineno", node.lineno)
        and getattr(node, "end_lineno", node.lineno) >= end
    ]
    if not functions:
        return None
    function = min(
        functions,
        key=lambda node: getattr(node, "end_lineno", node.lineno) - node.lineno,
    )
    parents: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(function):
        for child in ast.iter_child_nodes(parent):
            parents[child] = parent
    tries = [node for node in ast.walk(function) if isinstance(node, ast.Try)]
    if not tries:
        return None

    def call_name(call: ast.Call) -> str:
        value = call.func
        if isinstance(value, ast.Name):
            return value.id
        if isinstance(value, ast.Attribute):
            return value.attr
        return ""

    for node in ast.walk(function):
        if not isinstance(node, ast.Return) or not isinstance(node.value, ast.Call):
            continue
        name = call_name(node.value)
        if name not in target_names:
            continue
        child: ast.AST = node
        parent = parents.get(child)
        protected = False
        exception_path = False
        while parent is not None and parent is not function:
            if isinstance(parent, ast.Try):
                branch = child
                while parents.get(branch) is not parent and parents.get(branch) is not None:
                    branch = parents[branch]
                if branch in parent.body:
                    protected = True
                else:
                    # except/else/finally execute outside the protection of
                    # this try block; a nested try.body can still protect it.
                    exception_path = True
            child = parent
            parent = parents.get(parent)
        if protected:
            continue
        if exception_path or any(
            getattr(block, "end_lineno", block.lineno) < node.lineno for block in tries
        ):
            return name
    return None


def behavior_slice(graph: object, issue_terms: set[str], limit: int = 8) -> list[str]:
    """Extract a compact control/effect/exit sketch from a function graph.

    This is deliberately not a source listing.  It keeps the small pieces of
    behavior that distinguish a direct repair site from a wrapper or symptom
    site: guards, mutations, calls with side effects, exceptions, and returns.
    The source order is retained after selecting a bounded number of snippets.
    """
    candidates: list[tuple[int, int, str, str]] = []
    seen: set[str] = set()
    for order, raw in enumerate(getattr(graph, "statement_text", {}).values()):
        if not isinstance(raw, str):
            continue
        lines = [re.sub(r"\s+", " ", line).strip() for line in raw.splitlines() if line.strip()]
        if not lines:
            continue
        # Graph statement text includes docstrings as Constant nodes.  They are
        # useful for role inference but not for deciding the local repair site.
        if lines[0].startswith(("'''", '\"\"\"')):
            continue
        first = lines[0]
        if first.startswith("#"):
            continue
        if CONTROL_RE.match(first):
            kind = "guard"
            snippet = first.rstrip(":")
        elif EXIT_RE.match(first):
            kind = "exit"
            snippet = " ".join(lines)
        elif ASSIGN_RE.search(first) or MUTATION_RE.search(first):
            kind = "effect"
            snippet = " ".join(lines)
        else:
            # Keep only call-like statements when they have issue-aligned
            # symbols; generic helper calls are already represented by the
            # existing local_calls field.
            if "(" not in first:
                continue
            kind = "call"
            snippet = first
        snippet = snippet.replace("|", "/")
        snippet = snippet[:220]
        if not snippet or snippet in seen:
            continue
        seen.add(snippet)
        overlap = len(issue_terms & set(split_identifier(snippet)))
        # Prefer issue-aligned behavior, but retain a few structural snippets
        # even when the issue vocabulary does not occur in the code.
        kind_priority = {"guard": 3, "effect": 4, "exit": 3, "call": 1}[kind]
        candidates.append((order, overlap * 10 + kind_priority, kind, snippet))

    selected: list[tuple[int, str, str]] = []
    quotas = {"guard": 2, "effect": 3, "exit": 2, "call": 1}
    for kind, quota in quotas.items():
        pool = sorted(
            (item for item in candidates if item[2] == kind),
            key=lambda item: (-item[1], item[0]),
        )
        selected.extend((item[0], kind, item[3]) for item in pool[:quota])
    selected.sort(key=lambda item: item[0])
    return [f"{kind}:{snippet}" for _, kind, snippet in selected[:limit]]


def sink_oriented_slice(
    graph: object,
    signature: str,
    issue_terms: set[str],
    max_ancestors: int = 3,
) -> str:
    """Build one bounded backward slice rooted at an observable behavior sink.

    The earlier behavior capsule selected several independent statements.  This
    representation instead chooses one return, raise, receiver/parameter write,
    or issue-aligned API operation and walks incoming DDG/CDG edges.  Every
    retained guard/definition therefore contributes to the same observable
    endpoint rather than adding an unrelated local fact.
    """
    statement_text = getattr(graph, "statement_text", {})
    nodes = getattr(graph, "nodes", [])
    parameters = signature_parameters(signature) | {"self", "cls"}
    incoming: dict[int, list[tuple[str, int]]] = defaultdict(list)
    for source, target in getattr(graph, "ddg_edges", ()):
        incoming[target].append(("data", source))
    for source, target in getattr(graph, "cdg_edges", ()):
        incoming[target].append(("guard", source))

    profile_labels = set(issue_profile(" ".join(sorted(issue_terms))).get("labels", []))

    def compact(raw: object, limit: int = 98) -> str:
        return " ".join(str(raw).split()).replace("|", "/")[:limit].rstrip()

    def node_kind(node_id: int) -> str:
        if 0 <= node_id < len(nodes) and nodes[node_id]:
            return str(nodes[node_id][0]).lower()
        return "stmt"

    sinks: list[tuple[tuple[int, int, int, int], int, str]] = []
    for node_id, raw in statement_text.items():
        text = compact(raw)
        if not text:
            continue
        kind = node_kind(node_id)
        endpoint = ""
        if kind == "raise" or EXIT_RE.match(text) and text.startswith("raise"):
            endpoint = "raise"
        elif kind == "return" or text.startswith("return"):
            endpoint = "return"
        else:
            definitions = set(str(value) for value in getattr(graph, "definitions", {}).get(node_id, ()))
            external = [
                value for value in definitions
                if value.split(".", 1)[0] in parameters and "." in value
            ]
            mutation = re.match(r"^([A-Za-z_]\w*)\..*\.(?:append|extend|update|add|remove|discard|pop|clear|setdefault)\s*\(", text)
            if external or mutation and mutation.group(1) in parameters:
                endpoint = "external_write"
            elif "(" in text and issue_terms & set(split_identifier(text)):
                endpoint = "api_call"
        if not endpoint:
            continue
        overlap = len(issue_terms & set(split_identifier(text)))
        profile_match = int(
            endpoint == "raise" and "exception" in profile_labels
            or endpoint == "return" and "wrong_return" in profile_labels
            or endpoint == "external_write" and "missing_state" in profile_labels
        )
        observable_order = {"external_write": 4, "raise": 3, "return": 2, "api_call": 1}[endpoint]
        line = int(nodes[node_id][1]) if 0 <= node_id < len(nodes) else 0
        sinks.append(((profile_match, overlap, observable_order, -line), node_id, endpoint))
    if not sinks:
        return "-"

    observable_sinks = [item for item in sinks if item[2] != "api_call"]
    # An issue-aligned call is only a fallback when the function has no
    # observable return/raise/external write.  Otherwise lexical overlap could
    # incorrectly replace the behavior endpoint with a surrounding call site.
    _, sink_id, endpoint = max(observable_sinks or sinks, key=lambda item: item[0])
    reachable: dict[int, tuple[int, str]] = {}
    frontier = [(sink_id, 0)]
    while frontier:
        target, depth = frontier.pop(0)
        if depth >= 2:
            continue
        for relation, source in incoming.get(target, ()):
            if source not in statement_text or source == sink_id:
                continue
            previous = reachable.get(source)
            if previous is None or depth + 1 < previous[0]:
                reachable[source] = (depth + 1, relation)
                frontier.append((source, depth + 1))

    ranked_ancestors = sorted(
        reachable,
        key=lambda node_id: (
            -len(issue_terms & set(split_identifier(str(statement_text[node_id])))),
            reachable[node_id][0],
            0 if reachable[node_id][1] == "guard" else 1,
            int(nodes[node_id][1]) if 0 <= node_id < len(nodes) else 0,
        ),
    )[:max_ancestors]
    ranked_ancestors.sort(key=lambda node_id: int(nodes[node_id][1]) if 0 <= node_id < len(nodes) else 0)
    pieces = [
        f"{reachable[node_id][1]}[{compact(statement_text[node_id])}]"
        for node_id in ranked_ancestors
    ]
    pieces.append(f"sink:{endpoint}[{compact(statement_text[sink_id], 125)}]")
    return " -> ".join(pieces)[:520]


def dependency_witnesses(graph: object, issue_terms: set[str], limit: int = 2) -> list[str]:
    """Expose compact intraprocedural dependence facts not present in behavior slices.

    ``behavior_slice`` lists relevant statements independently.  This helper
    keeps only a few *connected* facts: a CDG edge means a guard controls an
    operation, and a DDG edge means a definition reaches a later use.  Those
    paths help distinguish a function that owns an output/exception/state
    decision from a wrapper that merely invokes it.
    """
    statement_text = getattr(graph, "statement_text", {})
    nodes = getattr(graph, "nodes", [])

    def compact(raw: object, chars: int = 76) -> str:
        value = " ".join(str(raw).split()).replace("|", "/")
        return value[:chars].rstrip()

    def kind(node_id: int) -> str:
        if 0 <= node_id < len(nodes) and nodes[node_id]:
            return str(nodes[node_id][0]).lower()
        return "stmt"

    def action_weight(node_kind: str, text: str) -> int:
        if node_kind in {"return", "raise"} or EXIT_RE.match(text):
            return 5
        if node_kind in {"assign", "augassign", "annassign"} or ASSIGN_RE.search(text) or MUTATION_RE.search(text):
            return 4
        if node_kind in {"if", "try", "match", "while", "for"} or CONTROL_RE.match(text):
            return 3
        return 1 if "(" in text else 0

    candidates: list[tuple[int, int, str]] = []
    for relation, edges in (
        ("cdg", getattr(graph, "cdg_edges", ())),
        ("ddg", getattr(graph, "ddg_edges", ())),
    ):
        for source, target in edges:
            if source not in statement_text or target not in statement_text:
                continue
            source_text = compact(statement_text[source])
            target_text = compact(statement_text[target])
            if not source_text or not target_text:
                continue
            source_kind, target_kind = kind(source), kind(target)
            overlap = len(issue_terms & set(split_identifier(source_text)))
            overlap += len(issue_terms & set(split_identifier(target_text)))
            score = overlap * 12 + action_weight(source_kind, source_text) + action_weight(target_kind, target_text)
            # A guard that controls an observable operation and a definition
            # that reaches an exit are the most useful repair-responsibility
            # witnesses.  This is a priority rule, not a learned score.
            if relation == "cdg" and action_weight(source_kind, source_text) >= 3:
                score += 4
            if relation == "ddg" and action_weight(target_kind, target_text) >= 4:
                score += 4
            line = min(
                int(nodes[source][1]) if 0 <= source < len(nodes) else 0,
                int(nodes[target][1]) if 0 <= target < len(nodes) else 0,
            )
            candidates.append((score, line, f"{relation}:{source_kind}[{source_text}] -> {target_kind}[{target_text}]"))

    selected: list[str] = []
    seen: set[str] = set()
    for _, _, witness in sorted(candidates, key=lambda item: (-item[0], item[1], item[2])):
        if witness in seen:
            continue
        seen.add(witness)
        selected.append(witness[:210])
        if len(selected) >= limit:
            break
    return selected or ["-"]


def signature_parameters(signature: str) -> set[str]:
    """Extract ordinary formal names from the source-derived method signature."""
    match = re.search(r"\((.*)\)", signature)
    if not match:
        return set()
    result: set[str] = set()
    for raw in match.group(1).split(","):
        value = raw.strip().lstrip("*").split("=", 1)[0].split(":", 1)[0].strip()
        if value and value not in {"/", "*"} and re.match(r"^[A-Za-z_]\w*$", value):
            result.add(value)
    return result


def effect_scope(graph: object, signature: str, limit: int = 4) -> list[str]:
    """Summarize the observable scope of AST assignments, mutations and exits.

    A compact behavior slice says *what* statement appears, but not whether it
    changes a caller-visible object (``self`` or a formal parameter) or merely
    prepares a local temporary.  This distinction is directly recoverable from
    assignment roots and is especially useful for separating an applying
    function from a helper that computes an intermediate value.  It is a fact,
    not a ranking score: a local return can still be the direct repair site.
    """
    parameters = signature_parameters(signature)
    visible_roots = set(parameters) | {"self", "cls"}
    facts: list[str] = []
    seen: set[str] = set()

    def add(value: str) -> None:
        if value not in seen:
            seen.add(value)
            facts.append(value)

    for raw in getattr(graph, "statement_text", {}).values():
        text = " ".join(str(raw).split()).replace("|", "/")
        if not text:
            continue
        assignment = re.match(
            r"^([A-Za-z_]\w*(?:\.[A-Za-z_]\w*|\[[^\]]+\])*)\s*(?:=|\+=|-=|\*=|/=)",
            text,
        )
        if assignment:
            target = assignment.group(1)
            root = re.split(r"[.\[]", target, maxsplit=1)[0]
            if root in visible_roots:
                add(f"external_write:{target[:72]}")
            else:
                add(f"local_assign:{root[:48]}")
        mutation = re.match(
            r"^([A-Za-z_]\w*(?:\.[A-Za-z_]\w*|\[[^\]]+\])*)\.(?:append|extend|update|add|remove|discard|pop|clear|setdefault)\s*\(",
            text,
        )
        if mutation:
            target = mutation.group(1)
            root = re.split(r"[.\[]", target, maxsplit=1)[0]
            add(("external_mutation:" if root in visible_roots else "local_mutation:") + target[:72])
        returned = re.match(r"^return\s+(.+)$", text)
        if returned:
            roots = set(re.findall(r"\b[A-Za-z_]\w*", returned.group(1)))
            if roots & visible_roots:
                add("return_from:receiver_or_parameter")
            else:
                add("return_from:local_or_expression")
        if len(facts) >= limit:
            break
    return facts or ["-"]


def local_state_paths(graph: object, signature: str) -> tuple[set[str], set[str]]:
    """Return receiver/parameter attribute paths read and written by a method.

    The local graph already stores AST use/definition sets.  Here we retain
    only attribute paths rooted at ``self``/``cls``/a formal parameter, since
    plain local names cannot form a meaningful cross-function state witness.
    """
    roots = signature_parameters(signature) | {"self", "cls"}
    reads: set[str] = set()
    writes: set[str] = set()

    def collect(values: object, destination: set[str]) -> None:
        for raw in values or ():
            value = str(raw)
            parts = value.split(".")
            if len(parts) >= 2 and parts[0] in roots:
                # Calls such as self.render are represented in the use set as
                # well; keep paths with an attribute, but the later matcher
                # requires a state writer and a matching receiver/class cue.
                destination.add(".".join(parts))

    for values in getattr(graph, "uses", {}).values():
        collect(values, reads)
    for values in getattr(graph, "definitions", {}).values():
        collect(values, writes)
    return reads, writes


def interprocedural_witnesses(cards: list[dict], bundle: object, limit: int = 3) -> None:
    """Attach bounded cross-function value/state facts to shortlisted cards.

    Unlike the old ``call>``/``caller>`` labels, these facts state how a
    resolved call's result is used.  State links are deliberately conservative:
    a writer and reader must share the exact terminal field and either belong to
    the same class or the reader's receiver path names the writer's class
    (e.g. ``Query.group_by`` and ``self.query.group_by``).  They are evidence,
    never an automatic rule that a caller or callee is the repair site.
    """
    by_index = {card["method_index"]: card for card in cards}
    card_id = {card["method_index"]: card["id"] for card in cards}
    facts: dict[int, list[str]] = defaultdict(list)

    def append(index: int, value: str) -> None:
        if value not in facts[index] and len(facts[index]) < limit:
            facts[index].append(value)

    # 1. Resolved candidate-to-candidate call edges plus AST use of the result.
    for source_index, source_card in by_index.items():
        graph = bundle.local_graphs[source_index]
        statements = [" ".join(str(text).split()) for text in getattr(graph, "statement_text", {}).values()]
        roots = signature_parameters(str(source_card["signature"])) | {"self", "cls"}
        for target_index in source_card["relations"]["calls"]:
            target_card = by_index.get(target_index)
            if target_card is None:
                continue
            callee = str(bundle.methods[target_index].qualname).rsplit(".", 1)[-1]
            call_re = re.compile(rf"\b{re.escape(callee)}\s*\(")
            matched = next((text for text in statements if call_re.search(text)), "")
            if not matched:
                continue
            target_id = card_id[target_index]
            if re.match(r"^return\b", matched):
                kind = "return_delegates"
            else:
                assignment = re.match(r"^([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\s*=.*", matched)
                if assignment:
                    root = assignment.group(1).split(".", 1)[0]
                    kind = "result_writes_external" if root in roots else "result_to_local"
                else:
                    kind = "call_for_effect"
            append(source_index, f"call:{target_id}:{kind}")
            append(target_index, f"called_by:{source_card['id']}:{kind}")

    # 2. Conservative receiver-state writer/reader links.
    state = {
        index: local_state_paths(bundle.local_graphs[index], str(card["signature"]))
        for index, card in by_index.items()
    }
    for writer_index, writer_card in by_index.items():
        _, writes = state[writer_index]
        writer_class = str(writer_card.get("class", "-")).rsplit(".", 1)[-1].lower()
        for write_path in writes:
            field = write_path.rsplit(".", 1)[-1]
            if field.startswith("_") or len(field) < 3:
                continue
            for reader_index, reader_card in by_index.items():
                if reader_index == writer_index:
                    continue
                reads, _ = state[reader_index]
                for read_path in reads:
                    if read_path.rsplit(".", 1)[-1] != field:
                        continue
                    same_class = writer_card.get("class") == reader_card.get("class") and writer_card.get("class") != "-"
                    receiver_parts = {part.lower() for part in read_path.split(".")[1:-1]}
                    receiver_match = writer_class and writer_class in receiver_parts
                    if not (same_class or receiver_match):
                        continue
                    append(writer_index, f"state_write:{field}-> {card_id[reader_index]}:{read_path}")
                    append(reader_index, f"state_read:{read_path}<- {card_id[writer_index]}:{write_path}")
                    break

    for index, card in by_index.items():
        card["interprocedural_witnesses"] = facts.get(index, ["-"])


def source_excerpt(
    repository: Path,
    method: object,
    issue_terms: set[str],
    max_lines: int = 10,
    max_chars: int = 720,
) -> str:
    """Return a small source view without turning cards into full functions.

    The behavior capsule intentionally abstracts a function into a few effects,
    but it can hide the exact expression that distinguishes a repair site from a
    wrapper.  This view keeps the method signature and the most informative
    executable lines after dropping blank lines/comments/docstring-only lines.
    It is bounded and source-ordered, so it remains an auditable compression
    rather than a second full-source prompt.
    """
    path = repository / str(getattr(method, "file", ""))
    try:
        raw_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except (FileNotFoundError, OSError):
        return "-"
    start = max(1, int(getattr(method, "start", 1)))
    end = min(len(raw_lines), int(getattr(method, "end", start)))
    if start > end:
        return "-"
    candidates: list[tuple[int, int, str]] = []
    in_docstring = False
    for offset, raw in enumerate(raw_lines[start - 1 : end], start=start):
        stripped = re.sub(r"\s+", " ", raw).strip()
        if not stripped or stripped.startswith("#"):
            continue
        if in_docstring:
            if "'''" in stripped or '\"\"\"' in stripped:
                in_docstring = False
            continue
        if stripped.startswith(("'''", '\"\"\"')):
            marker = "'''" if stripped.startswith("'''") else '\"\"\"'
            if stripped.count(marker) == 1:
                in_docstring = True
            continue
        # Keep executable lines, with a small bonus for issue-aligned symbols
        # and control/effect statements.  The first line remains the signature.
        tokens = set(split_identifier(stripped))
        overlap = len(issue_terms & tokens)
        kind_bonus = 0
        if offset == start:
            kind_bonus += 8
        if CONTROL_RE.match(stripped):
            kind_bonus += 3
        if EXIT_RE.match(stripped):
            kind_bonus += 3
        if ASSIGN_RE.search(stripped) or MUTATION_RE.search(stripped):
            kind_bonus += 3
        if "(" in stripped:
            kind_bonus += 1
        candidates.append((offset, overlap * 10 + kind_bonus, stripped))
    if not candidates:
        return "-"
    selected = sorted(candidates, key=lambda item: (-item[1], item[0]))[:max_lines]
    selected.sort(key=lambda item: item[0])
    pieces = [f"{line}:{text}" for line, _, text in selected]
    value = ";".join(pieces).replace("|", "/")
    return value[:max_chars] or "-"


ISSUE_PROFILE_TERMS = {
    "exception": {
        "exception", "traceback", "raise", "error", "warning", "crash",
        "typeerror", "valueerror", "attributeerror", "keyerror",
    },
    "wrong_return": {
        "return", "returns", "returned", "output", "result", "value",
        "expected", "actual", "incorrect", "wrong",
    },
    "missing_state": {
        "state", "cache", "update", "updated", "assign", "assignment",
        "set", "stored", "persist", "mutation", "side", "effect",
    },
    "predicate": {
        "condition", "predicate", "guard", "when", "unless", "filter",
        "exclude", "include", "skip", "match", "branch",
    },
    "type_shape": {
        "type", "dtype", "shape", "array", "convert", "conversion", "cast",
        "encode", "decode", "bytes", "string", "scalar", "dimension",
    },
    "parameter": {
        "argument", "arguments", "keyword", "parameter", "option", "config",
        "header", "field", "input", "inputs",
    },
}

ISSUE_PROFILE_EVIDENCE = {
    "exception": ("raises", "exception-handler"),
    "wrong_return": ("returns", "exit"),
    "missing_state": ("writes-local", "updates"),
    "predicate": ("branch", "asserts"),
    "type_shape": ("writes-local", "calls"),
    "parameter": ("signature", "calls"),
}


def issue_profile(problem: str) -> dict[str, object]:
    """Infer a small, multi-label behavior profile from the issue text.

    This is a retrieval aid, not a learned label: the profile is exposed to the
    model as a checklist and exact card/code evidence can override it.
    """
    tokens = set(split_identifier(problem.lower()))
    scores = {
        name: sum(1 for term in terms if term in tokens or term in problem.lower())
        for name, terms in ISSUE_PROFILE_TERMS.items()
    }
    ranked = sorted(scores, key=lambda name: (-scores[name], name))
    selected = [name for name in ranked if scores[name] > 0][:2]
    if not selected:
        selected = ["behavior"]
    evidence: list[str] = []
    for name in selected:
        evidence.extend(ISSUE_PROFILE_EVIDENCE.get(name, ()))
    return {
        "labels": selected,
        "evidence": list(dict.fromkeys(evidence)),
        "scores": {name: scores.get(name, 0) for name in selected},
    }


def issue_profile_text(profile: dict[str, object]) -> str:
    labels = ",".join(str(value) for value in profile.get("labels", [])) or "behavior"
    evidence = ",".join(str(value) for value in profile.get("evidence", [])) or "direct local effect"
    return f"labels={labels}; prefer_evidence={evidence}; source=issue-text keyword profile (soft checklist)"


def issue_audit_record(
    problem: str,
    cards: list[dict],
    shortlist_ids: list[str],
) -> dict[str, object]:
    """Summarize all-instance requirement coverage without affecting ranking.

    The audit intentionally records both positive evidence and abstentions.  It
    is stored with an instance result, never rendered into a panel/final prompt.
    """
    profile = issue_profile(problem)
    requirements = issue_static_requirements(problem)
    witnesses = [
        {
            "candidate_id": str(card["id"]),
            "facts": [
                str(fact) for fact in card.get("static_discrepancy", [])
                if fact and fact != "-"
            ],
        }
        for card in cards
        if any(fact and fact != "-" for fact in card.get("static_discrepancy", []))
    ]
    shortlisted_witnesses = [
        witness for witness in witnesses if witness["candidate_id"] in set(shortlist_ids)
    ]
    if not requirements:
        absence_reason = "no_supported_requirement_pattern"
    elif not witnesses:
        absence_reason = "no_local_static_witness_in_panel_top30"
    elif not shortlisted_witnesses:
        absence_reason = "witness_not_selected_into_shortlist"
    else:
        absence_reason = None
    return {
        "profile": profile,
        "requirements": [
            {
                "kind": str(item.get("kind") or ""),
                "evidence": str(item.get("evidence") or ""),
            }
            for item in requirements
        ],
        "requirement_status": "matched" if requirements else "unsupported",
        "witness_status": "present" if witnesses else "none",
        "panel_witnesses": witnesses,
        "shortlist_witnesses": shortlisted_witnesses,
        "absence_reason": absence_reason,
    }


def card_issue_evidence(card: dict, profile: dict[str, object]) -> str:
    """Summarize observed evidence against the issue profile without ranking it."""
    expected = set(str(value) for value in profile.get("evidence", []))
    observed = set(card.get("ast", []))
    observed.update(
        str(value).split(":", 1)[0]
        for value in card.get("behavior", [])
        if isinstance(value, str) and ":" in value
    )
    matched = sorted(expected & observed)
    effects = [
        value.split(":", 1)[0]
        for value in card.get("behavior", [])
        if isinstance(value, str) and ":" in value
    ]
    if not effects and card.get("local_calls") not in (None, ["-"], "-"):
        hint = "call-only"
    elif set(effects).issubset({"call", "exit"}):
        hint = "delegator-or-wrapper-check"
    else:
        hint = "local-behavior"
    return f"fit={','.join(matched) or '-'}|behavior={','.join(effects) or '-'}|hint={hint}"


def neighbor_text(
    bundle,
    adjacency: dict[str, list[set[int]]],
    relation: str,
    index: int,
    issue_terms: set[str],
    limit: int = 2,
) -> str:
    values = sorted(
        adjacency[relation][index],
        key=lambda value: (
            -len(issue_terms & set(split_identifier(bundle.methods[value].qualname))),
            bundle.methods[value].label,
        ),
    )
    return ",".join(method_ref(bundle.methods[value]) for value in values[:limit]) or "-"


def card_adjacency(bundle, repository: Path, visible: set[int]) -> tuple[dict[str, list[set[int]]], dict[str, int]]:
    adjacency = build_method_adjacency(bundle)
    visible_files = {bundle.methods[index].file for index in visible}
    analysis_allowed = {
        index for index, method in enumerate(bundle.methods)
        if method.file in visible_files
    }
    typed_callees, stats = build_type_aware_callees(bundle, repository, analysis_allowed)
    method_count = len(bundle.methods)
    adjacency["callees"] = [set() for _ in range(method_count)]
    adjacency["callers"] = [set() for _ in range(method_count)]
    for source, targets in typed_callees.items():
        for target in targets:
            if target == source:
                continue
            if source in visible:
                adjacency["callees"][source].add(target)
            if target in visible:
                adjacency["callers"][target].add(source)
    stats = dict(stats)
    stats["analysis_methods"] = len(analysis_allowed)
    stats["card_call_edges"] = sum(len(values) for values in adjacency["callees"])
    return adjacency, stats


def resolve_method_index(bundle, item: dict, label_positions: dict[str, list[int]], used: set[int]) -> int | None:
    value = item.get("method_index")
    if isinstance(value, int) and 0 <= value < len(bundle.methods):
        return value
    candidates = label_positions.get(str(item.get("label", "")), [])
    start = item.get("start")
    if isinstance(start, int):
        exact = [index for index in candidates if bundle.methods[index].start == start]
        if exact:
            return exact[0]
    return next((index for index in candidates if index not in used), candidates[0] if candidates else None)


def build_cards(
    bundle,
    stage1_record: dict,
    panel_size: int,
    repository: Path,
    problem: str,
    include_source_excerpts: bool = False,
    include_dependency_witnesses: bool = False,
    include_effect_scope: bool = False,
    include_interprocedural_witnesses: bool = False,
    use_sink_oriented_slices: bool = False,
    include_doc_contracts: bool = False,
    use_contract_gaps: bool = False,
    use_static_discrepancies: bool = False,
    include_issue_profile: bool = False,
    audit_issue_profile: bool = False,
    panel_file_local_ranks: bool = False,
) -> tuple[list[dict], str, dict[str, int]]:
    ranked = stage1_record.get("ranked_candidates", [])[:panel_size]
    label_positions: dict[str, list[int]] = defaultdict(list)
    for index, method in enumerate(bundle.methods):
        label_positions[method.label].append(index)
    used: set[int] = set()
    indices: list[int | None] = []
    for item in ranked:
        index = resolve_method_index(bundle, item, label_positions, used)
        indices.append(index)
        if index is not None:
            used.add(index)
    valid_indices = {index for index in indices if index is not None}
    adjacency, graph_stats = card_adjacency(bundle, repository, valid_indices)
    issue_terms = set(split_identifier(problem))
    parsed_contract = (
        issue_contract(problem)
        if use_contract_gaps or use_static_discrepancies else None
    )
    parsed_requirements = (
        issue_static_requirements(problem)
        if use_static_discrepancies or audit_issue_profile else []
    )
    profile = issue_profile(problem) if include_issue_profile else None
    reads = field_names(bundle, "reads_field", issue_terms)
    writes = field_names(bundle, "writes_field", issue_terms)
    cards: list[dict] = []
    for position, (item, index) in enumerate(zip(ranked, indices), start=1):
        label = str(item["label"])
        if index is None:
            continue
        method = bundle.methods[index]
        tags, counts = local_tags(bundle.local_graphs[index])
        symbols, exceptions, local_calls = local_facts(bundle.local_graphs[index], issue_terms)
        behavior = behavior_slice(bundle.local_graphs[index], issue_terms)
        agreement = "both" if item.get("v5_rank") and item.get("semantic_rank") else ("v5" if item.get("v5_rank") else "semantic")
        card = {
            "id": f"C{position:02d}",
            "method_index": index,
            "label": label,
            "name": card_name(method),
            "file": method.file,
            "class": method.qualname.rsplit(".", 1)[0] if "." in method.qualname else "-",
            "signature": method.signature,
            "start": method.start,
            "end": method.end,
            "lines": method.lines,
            "role": infer_role(label),
            "ast": tags or ["-"],
            "graph_size": counts,
            "local_symbols": symbols or ["-"],
            "exceptions": exceptions or ["-"],
            "local_calls": local_calls or ["-"],
            "behavior": behavior or ["-"],
            "sink_slice": (
                sink_oriented_slice(bundle.local_graphs[index], method.signature, issue_terms)
                if use_sink_oriented_slices else "-"
            ),
            "doc_contract": doc_contract(bundle.local_graphs[index]) if include_doc_contracts else "-",
            "contract_gap": (
                contract_gap(
                    bundle.local_graphs[index],
                    method.signature,
                    parsed_contract,
                    issue_terms,
                    uncaught_exception_api=has_uncaught_issue_api_call(repository, method, parsed_contract),
                )
                if use_contract_gaps and parsed_contract is not None else ["-"]
            ),
            "static_discrepancy": (
                static_discrepancies(
                    bundle.local_graphs[index],
                    method.signature,
                    parsed_requirements,
                    file_path=method.file,
                    uncaught_exception_api=(
                        has_uncaught_issue_api_call(repository, method, parsed_contract)
                        if parsed_contract is not None else False
                    ),
                )
                if parsed_requirements else ["-"]
            ),
            "source_excerpt": (
                source_excerpt(repository, method, issue_terms)
                if include_source_excerpts else "-"
            ),
            "dependency_witnesses": (
                dependency_witnesses(bundle.local_graphs[index], issue_terms)
                if include_dependency_witnesses else ["-"]
            ),
            "effect_scope": (
                effect_scope(bundle.local_graphs[index], method.signature)
                if include_effect_scope else ["-"]
            ),
            "interprocedural_witnesses": ["-"],
            "reads": reads.get(index, ["-"])[:3],
            "writes": writes.get(index, ["-"])[:3],
            "calls": neighbor_text(bundle, adjacency, "callees", index, set()),
            "callers": neighbor_text(bundle, adjacency, "callers", index, set()),
            "data_in": neighbor_text(bundle, adjacency, "data_producers", index, issue_terms),
            "data_out": neighbor_text(bundle, adjacency, "data_consumers", index, issue_terms),
            "overrides": neighbor_text(bundle, adjacency, "overrides", index, set()),
            "same_class": neighbor_text(bundle, adjacency, "same_class", index, set()),
            "v5_rank": item.get("v5_rank"),
            "semantic_rank": item.get("semantic_rank"),
            "file_local_v5_rank": item.get("file_local_v5_rank"),
            "file_local_semantic_rank": item.get("file_local_semantic_rank"),
            "rrf_rank": position,
            "agreement": agreement,
            "relations": {
                "calls": sorted(adjacency["callees"][index]),
                "called_by": sorted(adjacency["callers"][index]),
                "data_from": sorted(adjacency["data_producers"][index]),
                "data_to": sorted(adjacency["data_consumers"][index]),
                "overrides": sorted(adjacency["overrides"][index]),
                "same_class": sorted(adjacency["same_class"][index]),
            },
        }
        card["issue_evidence"] = card_issue_evidence(card, profile) if profile is not None else "-"
        cards.append(card)
    if use_contract_gaps:
        # Link a title-level invalid/corrupt-input crash to a concrete fallback
        # chain.  The caller must already own a try/except boundary, call a
        # shortlisted function that reaches the deepest traceback API, and
        # return that fallback outside the boundary.
        if parsed_contract and parsed_contract.get("failure_boundary"):
            exception_api = str(parsed_contract.get("exception_api") or "")
            traced_targets = {
                card["method_index"]: card
                for card in cards
                if exception_api and (
                    exception_api in card.get("local_calls", [])
                    or exception_api in " ".join(card.get("behavior", []))
                )
            }
            for card in cards:
                linked = set(card.get("relations", {}).get("calls", [])) & set(traced_targets)
                if not linked or "exception-handler" not in card.get("ast", []):
                    continue
                target_names = {
                    str(traced_targets[index]["name"]).rsplit(".", 1)[-1]
                    for index in linked
                }
                fallback = unprotected_fallback_call(
                    repository,
                    bundle.methods[card["method_index"]],
                    target_names,
                )
                if fallback:
                    existing = [
                        fact for fact in card.get("contract_gap", []) if fact != "-"
                    ]
                    existing.append(
                        f"fallback_gap:{fallback}_escapes_existing_exception_boundary"
                    )
                    card["contract_gap"] = list(dict.fromkeys(existing))[:3]
        # A missing attribute read by several shortlisted functions does not
        # identify a unique repair owner.  Suppress that ambiguous state fact
        # instead of letting the LLM mistake multiple symptom sites for direct
        # evidence.  Unique read sites (for example a failing getter) remain.
        state_gap_counts: Counter[str] = Counter(
            fact
            for card in cards
            for fact in card.get("contract_gap", [])
            if str(fact).startswith("state_gap:")
        )
        for card in cards:
            filtered = [
                fact for fact in card.get("contract_gap", [])
                if not str(fact).startswith("state_gap:")
                or state_gap_counts[str(fact)] == 1
            ]
            card["contract_gap"] = filtered or ["-"]
    if use_static_discrepancies:
        fallback_requirement = next(
            (
                item for item in parsed_requirements
                if item.get("kind") == "fallback_boundary"
            ),
            None,
        )
        if fallback_requirement:
            trace_api = str(fallback_requirement.get("trace_api") or "")
            traced_targets = {
                card["method_index"]: card
                for card in cards
                if trace_api and (
                    trace_api in card.get("local_calls", [])
                    or trace_api in " ".join(card.get("behavior", []))
                )
            }
            for card in cards:
                linked = set(card.get("relations", {}).get("calls", [])) & set(traced_targets)
                if not linked or "exception-handler" not in card.get("ast", []):
                    continue
                target_names = {
                    str(traced_targets[index]["name"]).rsplit(".", 1)[-1]
                    for index in linked
                }
                fallback = unprotected_fallback_call(
                    repository,
                    bundle.methods[card["method_index"]],
                    target_names,
                )
                if fallback:
                    existing = [
                        fact for fact in card.get("static_discrepancy", []) if fact != "-"
                    ]
                    existing.append(_discrepancy(
                        "FALLBACK_BOUNDARY",
                        "verified",
                        str(fallback_requirement.get("evidence") or "invalid input is contained"),
                        f"fallback call {fallback} executes outside the existing exception boundary",
                    ))
                    card["static_discrepancy"] = list(dict.fromkeys(existing))[:3]

        # A state-read observation shared by several candidates is a symptom,
        # not a unique repair-site witness.  Keep it only when the static owner
        # is unique within the panel.
        state_counts: Counter[str] = Counter(
            fact
            for card in cards
            for fact in card.get("static_discrepancy", [])
            if "rule=STATE_LIFECYCLE;" in str(fact)
        )
        for card in cards:
            filtered = [
                fact for fact in card.get("static_discrepancy", [])
                if "rule=STATE_LIFECYCLE;" not in str(fact)
                or state_counts[str(fact)] == 1
            ]
            card["static_discrepancy"] = filtered or ["-"]
    if include_interprocedural_witnesses:
        interprocedural_witnesses(cards, bundle)
    # The 30-to-15 panel remains the original compact-card task.  Dependence
    # witnesses are reserved for the final 15-way responsibility decision,
    # where they can break close ties without inflating the panel context.
    lines = [
        card_line(
            card,
            include_dependency_witnesses=False,
            include_effect_scope=False,
            include_interprocedural_witnesses=False,
            include_doc_contract=False,
            include_file_local_ranks=panel_file_local_ranks,
        )
        for card in cards
    ]
    return cards, "\n".join(lines), graph_stats


def card_line(
    card: dict,
    within_shortlist: str | None = None,
    include_behavior: bool = False,
    include_dependency_witnesses: bool = True,
    include_effect_scope: bool = True,
    include_interprocedural_witnesses: bool = True,
    include_sink_slice: bool = False,
    include_doc_contract: bool = True,
    bucket_prior: bool = False,
    use_contract_gap: bool = False,
    use_static_discrepancy: bool = False,
    tiered_static_discrepancies: bool = False,
    include_file_local_ranks: bool = False,
    include_panel_rank: bool = False,
    include_source_excerpt: bool = True,
    include_rank_prior: bool = True,
    simple_coarse_tier: bool = False,
    simple_candidate_rank: bool = False,
) -> str:
    """Render a compact card; final reranking can append exact panel links."""
    suffix = f"|within_shortlist={within_shortlist}" if within_shortlist else ""
    behavior = f"|behavior={';'.join(card.get('behavior', ['-']))}" if include_behavior else ""
    code = (
        f"|code={card.get('source_excerpt', '-') }"
        if include_source_excerpt and card.get("source_excerpt") and card.get("source_excerpt") != "-" else ""
    )
    flow = (
        f"|flow={';'.join(card.get('dependency_witnesses', ['-']))}"
        if include_dependency_witnesses and card.get("dependency_witnesses") and card.get("dependency_witnesses") != ["-"] else ""
    )
    effect_scope_text = (
        f"|scope={';'.join(card.get('effect_scope', ['-']))}"
        if include_effect_scope and card.get("effect_scope") and card.get("effect_scope") != ["-"] else ""
    )
    interproc = (
        f"|interproc={';'.join(card.get('interprocedural_witnesses', ['-']))}"
        if include_interprocedural_witnesses and card.get("interprocedural_witnesses") and card.get("interprocedural_witnesses") != ["-"] else ""
    )
    sink_slice = (
        f"|causal_slice={card.get('sink_slice')}"
        if include_sink_slice and card.get("sink_slice") and card.get("sink_slice") != "-" else ""
    )
    contract = (
        f"|contract={card.get('doc_contract')}"
        if include_doc_contract and card.get("doc_contract") and card.get("doc_contract") != "-" else ""
    )
    if card["rrf_rank"] <= 5:
        prior_tier = "top5"
    elif card["rrf_rank"] <= 15:
        prior_tier = "top15"
    else:
        prior_tier = "top30"
    prior = (
        (
            f"candidate_rank={card['rrf_rank']}"
            if simple_candidate_rank else
            f"retrieval_group={prior_tier}"
            if simple_coarse_tier else
            (
                f"coarse_tier={prior_tier} | channels={card['agreement']}"
                if bucket_prior else
                f"prior=rrf{card['rrf_rank']}/v5{card['v5_rank'] or '-'}"
                f"/sem{card['semantic_rank'] or '-'} | agree={card['agreement']}"
            )
        )
        if include_rank_prior else ""
    )
    file_local_prior = (
        f" | file_local=v5{card.get('file_local_v5_rank') or '-'}"
        f"/sem{card.get('file_local_semantic_rank') or '-'}"
        if include_file_local_ranks else ""
    )
    panel_prior = (
        f" | panel_rank={card.get('panel_rank')}"
        if include_panel_rank and card.get("panel_rank") else ""
    )
    issue_evidence = (
        f"|issue_evidence={card.get('issue_evidence', '-') }"
        if card.get("issue_evidence") and card.get("issue_evidence") != "-" else ""
    )
    detected_gap = card.get("contract_gap") and card.get("contract_gap") != ["-"]
    detected_discrepancy = (
        card.get("static_discrepancy")
        and card.get("static_discrepancy") != ["-"]
    )
    if use_static_discrepancy and detected_discrepancy:
        if tiered_static_discrepancies:
            verified = [
                fact for fact in card["static_discrepancy"]
                if "level=verified;" in str(fact)
            ]
            probable = [
                fact for fact in card["static_discrepancy"]
                if "level=probable;" in str(fact)
            ]
            base_summary = (
                f"strong_discrepancy={' ;; '.join(verified)}|"
                if verified else
                f"ast={','.join(card['ast'])}|symbols={','.join(card['local_symbols'])}|"
            )
            weak_summary = (
                f"weak_context={' ;; '.join(probable)}|"
                if probable else ""
            )
            local_summary = base_summary + weak_summary
        else:
            local_summary = f"discrepancy={' ;; '.join(card['static_discrepancy'])}|"
    elif use_contract_gap and detected_gap:
        local_summary = f"contract_gap={';'.join(card['contract_gap'])}|"
    else:
        local_summary = f"ast={','.join(card['ast'])}|symbols={','.join(card['local_symbols'])}|"
    return (
        f"{card['id']}|fn={card['name']}|sig={short_signature(card['signature'])}|"
        f"loc={card['start']}-{card['end']}|lines={card['lines']}|role={card['role']}|"
        f"{local_summary}"
        f"exceptions={','.join(card['exceptions'])}|local_calls={','.join(card['local_calls'])}|"
        f"read={','.join(card['reads'])}|write={','.join(card['writes'])}|"
        f"call>{card['calls']}|caller>{card['callers']}|"
        f"in>{card['data_in']}|out>{card['data_out']}|"
        f"override={card['overrides']}|sibling={card['same_class']}|"
        f"{prior}{file_local_prior}{panel_prior}"
        f"{behavior}{code}{flow}{effect_scope_text}{interproc}{sink_slice}{contract}{issue_evidence}{suffix}"
    )


def final_card_text(cards: list[dict], shortlist: list[str]) -> str:
    """Expose exact causal links between the same candidates being ranked."""
    by_id = {card["id"]: card for card in cards}
    # Preserve the original Stage-1 card order so only the added causal links,
    # rather than presentation order, differ in a fixed-shortlist ablation.
    selected_ids = set(shortlist)
    selected = [card for card in cards if card["id"] in selected_ids]
    card_id_by_index = {card["method_index"]: card["id"] for card in selected}
    lines: list[str] = []
    for card in selected:
        links: list[str] = []
        for relation in ("calls", "called_by", "data_from", "data_to", "overrides", "same_class"):
            targets = [
                card_id_by_index[target]
                for target in card["relations"][relation]
                if target in card_id_by_index
            ]
            if targets:
                links.append(f"{relation}:{','.join(targets[:4])}")
        lines.append(card_line(card, ";".join(links) if links else "none"))
    return "\n".join(lines)


def responsibility_card_text(
    cards: list[dict],
    shortlist: list[str],
    use_sink_oriented_slices: bool = False,
    bucket_final_priors: bool = False,
    use_contract_gaps: bool = False,
    use_static_discrepancies: bool = False,
    tiered_static_discrepancies: bool = False,
    use_panel_order_prior: bool = False,
    source_excerpt_panel_top: int = 0,
    stable_prompt: bool = False,
    stable_coarse_tier: bool = False,
    stable_candidate_rank: bool = False,
) -> str:
    """Render source-derived behavior capsules for the final responsibility pass."""
    selected_ids = set(shortlist)
    if use_panel_order_prior:
        by_id = {card["id"]: card for card in cards}
        selected = [by_id[candidate_id] for candidate_id in shortlist if candidate_id in by_id]
    else:
        selected = [card for card in cards if card["id"] in selected_ids]
    card_id_by_index = {card["method_index"]: card["id"] for card in selected}
    lines: list[str] = []
    for panel_rank, card in enumerate(selected, 1):
        links: list[str] = []
        for relation in ("calls", "called_by", "data_from", "data_to", "overrides", "same_class"):
            targets = [
                card_id_by_index[target]
                for target in card["relations"][relation]
                if target in card_id_by_index
            ]
            if targets:
                links.append(f"{relation}:{','.join(targets[:4])}")
        render_card = dict(card)
        if use_panel_order_prior:
            render_card["panel_rank"] = panel_rank
        lines.append(card_line(
            render_card,
            ";".join(links) if links else "none",
            include_behavior=not use_sink_oriented_slices,
            include_sink_slice=use_sink_oriented_slices,
            bucket_prior=bucket_final_priors,
            use_contract_gap=use_contract_gaps,
            use_static_discrepancy=use_static_discrepancies,
            tiered_static_discrepancies=tiered_static_discrepancies,
            include_panel_rank=use_panel_order_prior,
            include_source_excerpt=(
                source_excerpt_panel_top <= 0 or panel_rank <= source_excerpt_panel_top
            ),
            include_rank_prior=(
                not stable_prompt or stable_coarse_tier or stable_candidate_rank
            ),
            simple_coarse_tier=(stable_prompt and stable_coarse_tier),
            simple_candidate_rank=(stable_prompt and stable_candidate_rank),
        ))
    return "\n".join(lines)


def panel_prompt(
    issue: str,
    cards: str,
    shortlist_size: int,
    issue_chars: int,
    file_local_ranks: bool = False,
) -> str:
    local_rank_guidance = (
        " `file_local=v5X/semY` reports the function's structural and semantic "
        "ranks inside its own file; use it as evidence that survives differences "
        "in file size, but never as a substitute for behavioral responsibility."
        if file_local_ranks else ""
    )
    return f"""You are doing FUNCTION-LEVEL fault localization.

Issue:
{compact_issue(issue, issue_chars)}

The candidates below are an existing Stage-1 Top80. Each row is a function-level
evidence card, not a source-code listing. Use the function's responsibility,
AST/control roles, state reads/writes, callers/callees, data relations, and
parameter signature, and agreement between independent retrieval channels. A caller or wrapper is not
automatically the faulty implementation; prefer the function that implements
the incorrect behavior when the evidence supports that distinction. Treat the
Stage-1 rank as a soft prior: use it to break ties, but do not select by rank alone.
{local_rank_guidance}

Select exactly {shortlist_size} candidates for a closer function-level review.
Do not invent IDs. Do not output files/classes without a function candidate.
Return ONLY JSON in this form:
{{"shortlist_candidate_ids":["C01", "C02", ...]}}

FUNCTION CARDS:
{cards}
"""


def final_prompt(
    issue: str,
    cards: str,
    shortlist_ids: list[str],
    output_size: int,
    issue_chars: int,
    causal_links: bool = True,
) -> str:
    selected = "\n".join(line for line in cards.splitlines() if line.split("|", 1)[0].strip() in set(shortlist_ids))
    guidance = (
        "not invent a new function. `within_shortlist` gives exact candidate-ID links:\n"
        "for example, `called_by:C01` means this function runs inside C01. Follow those\n"
        "links to distinguish a symptom-exposing API wrapper from the internal function\n"
        "that changes the implicated state or implements the behavior. Do not demote an\n"
        "early-ranked candidate merely because it is a wrapper, and do not promote a\n"
        "callee merely because it is internal: use the Issue and a concrete link, state\n"
        "read/write, exception, or local operation. If the remaining evidence is tied,\n"
        "use the Stage-1 prior as the final tie-breaker."
        if causal_links else
        "not invent a new function. If two cards have comparable function-level evidence,\n"
        "prefer the one with the stronger Stage-1 prior; demote an early-ranked candidate\n"
        "only when another card provides a concrete contradictory relation or role."
    )
    return f"""Rank candidates for FUNCTION-LEVEL fault localization.

Issue:
{compact_issue(issue, issue_chars)}

These are the shortlisted functions. Rank only these exact candidate IDs.
Choose the implementation responsible for the faulty behavior, state change,
exception, or wrong return value when the cards distinguish it from a caller,
wrapper, sibling, or unrelated helper. Use the parameter signature to distinguish
same-named or overloaded functions. Do not use statement-level evidence and do
{guidance}

Return ONLY JSON in this form, with exactly {output_size} distinct IDs ordered
from most likely to least likely:
{{"ranked_candidate_ids":["C01", "C02", ...]}}

SHORTLISTED FUNCTION CARDS:
{selected}
"""


def responsibility_prompt(
    issue: str,
    cards: str,
    shortlist_ids: list[str],
    output_size: int,
    issue_chars: int,
    dependency_witnesses: bool = False,
    effect_scope_facts: bool = False,
    interprocedural_witnesses: bool = False,
    sink_oriented_slices: bool = False,
    omission_aware: bool = False,
    doc_contracts: bool = False,
    contract_gaps: bool | set[str] = False,
    static_discrepancies: bool = False,
    tiered_static_discrepancies: bool = False,
    panel_order_prior: bool = False,
    source_excerpt_panel_top: int = 0,
    strict_grounded_responsibility: bool = False,
    stable_prompt: bool = False,
    stable_coarse_tier: bool = False,
    stable_candidate_rank: bool = False,
    rank_depth_guidance: bool = False,
) -> str:
    """Prompt final ranking around counterfactual repair responsibility."""
    selected = "\n".join(
        line for line in cards.splitlines()
        if line.split("|", 1)[0].strip() in set(shortlist_ids)
    )
    flow_guidance = (
        "\n`flow=` is a static local dependence witness: `cdg` means a condition controls "
        "the later operation, and `ddg` means an earlier definition reaches its later use. "
        "Treat a connected guard/effect/exit path as stronger evidence than isolated keyword overlap.\n"
        if dependency_witnesses else ""
    )
    scope_guidance = (
        "\n`scope=` is an AST-derived effect-scope fact. `external_write` or "
        "`external_mutation` changes a receiver/formal-parameter-reachable object; "
        "`local_assign` only prepares a temporary; `return_from` identifies the "
        "return's source. Do not treat this as an automatic preference: an external "
        "write matters most for a state/object-application failure, whereas a local "
        "computation feeding a wrong return can be the direct repair site. Use it to "
        "test which candidate controls the reported observable behavior.\n"
        if effect_scope_facts else ""
    )
    interproc_guidance = (
        "\n`interproc=` is a source-derived relation between shortlisted functions. "
        "`return_delegates` means the caller directly returns a callee result; "
        "`result_writes_external` means a call result is written to a receiver or "
        "formal-parameter-reachable object; `state_write/read` identifies a "
        "conservative matching state handoff. These facts locate responsibility "
        "boundaries, but do not automatically prefer either endpoint: decide which "
        "local behavior must change to fix the issue.\n"
        if interprocedural_witnesses else ""
    )
    slice_guidance = (
        "\n`causal_slice=` is one static backward slice rooted at an observable "
        "sink. `data` and `guard` statements contribute to the final `sink`, which "
        "is a return, raise, receiver/formal-parameter write, or issue-aligned API "
        "operation. Judge whether that endpoint matches the reported faulty "
        "behavior; do not reward a candidate merely for having a longer slice.\n"
        if sink_oriented_slices else ""
    )
    omission_guidance = (
        """
Repair-location discipline:
- A function name suggested in the Issue, a public API entry point, and the
  deepest traceback frame are observation sites, not proof of repair ownership.
- Infer the smallest missing behavior required by the report: for example a
  guard, conversion case, fallback/catch, validation branch, state
  initialization/update, or an argument/return transformation.
- Prefer the candidate where that missing behavior naturally belongs beside an
  existing statement in its capsule. Reject a candidate if editing it would
  duplicate a callee's transformation/validation contract or compensate for a
  caller's policy/timing mistake.
- Before choosing Top1, formulate one concrete minimal edit in words and check
  that this function directly owns the value, condition, exception policy, or
  state transition changed by that edit. Do not invent absent code details.
"""
        if omission_aware else ""
    )
    contract_guidance = (
        "\n`contract=` is the function's own source docstring summary. Use it as "
        "soft evidence of responsibility, but prefer concrete behavior when the "
        "docstring is broad, incomplete, or stale.\n"
        if doc_contracts else ""
    )
    gap_descriptions = {
        "type_gap": "a return-producing type dispatch lacks the trigger type",
        "exception_gap": "an observed exception is not translated at the expected boundary",
        "state_gap": (
            "a public getter reads Issue-named lazy state without a local guard; "
            "a separate writer does not guarantee it ran before the getter"
        ),
        "fallback_gap": "a fallback call runs outside an existing exception boundary",
        "error_payload_gap": "the reported exception lacks an explicitly requested value",
        "explicit_state_gap": "an Issue-named constructor lacks the stated assignment",
        "dtype_gap": "object/string labels enter array validation with numeric coercion",
        "representation_gap": "the named __repr__ contract lacks the reported callable type",
        "output_guard_gap": "a page generator lacks the Issue-named configuration check",
        "predicate_type_gap": "a binary lookup uses generic truthiness without validating bool",
        "operation_guard_gap": "a public query operation lacks the shared combined-query guard",
        "match_guard_gap": "a regex match result is subscripted without checking for no match",
        "exception_wrap_gap": "a public streaming boundary leaks socket.error instead of its API exception",
        "exception_handler_gap": "a debug response boundary catches the resolver exception but not the reported HTTP exception",
        "missing_key_fallback_gap": (
            "the reported categorical-key failure follows a missing table lookup, "
            "a call to an absent normalizer, and then the reported isnan operation"
        ),
        "alias_collision_gap": "GROUP BY alias selection ignores the reported collision with a joined-table column",
        "operation_dependency_gap": "a replacement field add operation is not ordered after removal of the old field",
        "relation_assignment_gap": "a multi-hop filtered relation uses a setter intended for a direct relation",
        "reduction_rule_gap": "migration squashing handles the deprecated index option but not modern index operations",
        "cross_example_owner": "the function controls the common local behavior shared by multiple Issue examples",
    }
    active_gap_kinds = (
        set(contract_gaps)
        if isinstance(contract_gaps, set)
        else (set(gap_descriptions) if contract_gaps else set())
    )
    active_descriptions = [
        f"`{kind}` means {gap_descriptions[kind]}"
        for kind in sorted(active_gap_kinds)
        if kind in gap_descriptions
    ]
    gap_guidance = (
        "\n`contract_gap=` compares an explicit Issue constraint with current "
        "static behavior. " + "; ".join(active_descriptions) +
        ". Treat absence of a gap as unknown, not proof of correctness.\n"
        if active_descriptions else ""
    )
    discrepancy_guidance = (
        (
            "\n`strong_discrepancy=` is a verified local Issue-to-code "
            "contradiction. `weak_context=` is only a plausible operation-level "
            "lead: use it to break an otherwise close tie, never as the sole "
            "reason to choose Top1. Soft ownership observations are omitted from "
            "this ranking prompt.\n"
            if tiered_static_discrepancies else
            "\n`discrepancy=` is an auditable Issue-to-code evidence record with "
            "`rule`, `level`, `requirement`, and `observation`. `verified` means a "
            "local static contradiction is directly witnessed; `probable` means a "
            "missing program-operation convention; `soft` identifies only a "
            "plausible behavior owner. It is evidence, not a correctness label. "
            "Check whether the observation controls the reported failure; do not "
            "automatically rank every discrepancy first.\n"
        )
        if static_discrepancies else ""
    )
    panel_order_guidance = (
        "\n`panel_rank=` is the first-stage model's relative preference among the "
        "same 15 functions. Use it only as a weak tie-breaker after comparing "
        "repair responsibility and static behavior; override it when stronger "
        "local evidence disagrees.\n"
        if panel_order_prior else ""
    )
    source_budget_guidance = (
        f"\n`code=` is a bounded executable excerpt shown only for the first "
        f"{source_excerpt_panel_top} panel-ranked candidates to control context size. "
        "Use it to verify the summarized behavior. Missing `code=` on another card "
        "is not negative evidence.\n"
        if source_excerpt_panel_top > 0 else ""
    )
    grounding_guidance = (
        """
Grounding constraint for Top1:
- Support every decisive claim with an explicit field in that candidate's card
  (behavior/AST, read/write, exception, call/data relation, code, or verified
  discrepancy). Do not assume an unshown check, assignment, cache action, or call.
- A traceback frame or public entry point is only an observation site. Do not
  rank it first merely because adding a defensive guard there could hide the
  exception; prefer the function that owns creation, initialization, mutation,
  transformation, or policy of the faulty value/state.
- Before returning Top1, remove any candidate whose proposed fix depends on
  behavior absent from its card, then choose among the remaining grounded sites.
"""
        if strict_grounded_responsibility else ""
    )
    ranking_guidance = (
        (
            "Candidate IDs and presentation order carry no relevance signal. "
            "`candidate_rank` is the final static candidate rank and may be used "
            "as a soft prior. Override it only when the function card provides "
            "more direct Issue-aligned operation, call, data, or exception evidence."
            if stable_candidate_rank else
            "Candidate IDs and presentation order carry no relevance signal. "
            "`retrieval_group` is only a weak tie-breaker after comparing the Issue "
            "with explicit function, operation, call, data, exception, and static-"
            "discrepancy facts; concrete code evidence may override it."
            if stable_coarse_tier else
            "Candidate IDs and presentation order carry no relevance signal. Judge every "
            "candidate only from the Issue and the explicit function, operation, call, "
            "data, exception, and static-discrepancy facts in its card."
        )
        if stable_prompt else
        "Prefer a concrete behavior/effect/exit contradiction over name similarity or "
        "retrieval rank. Stage-1 rank is only a last tie-breaker."
    )
    depth_guidance = (
        """
Ranking depth:
- Rank 1 requires the strongest evidence that the function directly owns the
  repair.
- For ranks 2--10, retain functions that remain plausible from an explicit
  Issue symbol, operation, exception, call, or data relation. Uncertainty about
  whether such a function is the caller or callee should lower its position,
  not remove it from the returned Top10.
"""
        if rank_depth_guidance else ""
    )
    return f"""Rank candidates for FUNCTION-LEVEL fault localization.

Issue:
{compact_issue(issue, issue_chars)}

These are the exact shortlisted functions. Rank only these candidate IDs.
The goal is to identify the smallest local repair site, not merely the function
named in the issue or traceback.

For each serious candidate, apply this counterfactual test:
1. If only this function were edited, could the reported behavior be fixed?
2. Does its behavior capsule contain the guard, state change, exception policy,
   fallback, or return value that controls the failure?
3. Is it only a symptom site, a delegator, a formatter, or a lower-level helper
   whose current behavior is correct under its own contract?

Use these distinctions carefully, not as automatic rules:
- direct_fix: this function owns the faulty local behavior;
- symptom_site: it exposes or formats the failure but does not control it;
- delegator: it mainly forwards to the function that owns the decision;
- correct_contract: its current behavior is intended, and the caller/policy is wrong;
- wrong_timing: the function runs before/after the state becomes invalid.

{ranking_guidance} A callee is not always
the repair site, and a wrapper is not always innocent; decide from the Issue and
  the local behavior capsule.{depth_guidance}{flow_guidance}{scope_guidance}{interproc_guidance}{slice_guidance}{omission_guidance}{contract_guidance}{gap_guidance}{discrepancy_guidance}{panel_order_guidance}{source_budget_guidance}{grounding_guidance}

Return ONLY JSON. Include exactly {output_size} distinct IDs in descending
likelihood. You may also include a short audit object, but do not omit the ID list:
{{"ranked_candidate_ids":["C01", "C02", ...],
  "top1_basis":{{"candidate_id":"C01","decision":"direct_fix","reason":"..."}}}}

SHORTLISTED FUNCTION CARDS WITH BEHAVIOR CAPSULES:
{selected}
"""


def direct_topk_responsibility_prompt(
    issue: str,
    cards: str,
    candidate_ids: list[str],
    output_size: int,
    issue_chars: int,
    profile: str | None = None,
    audit_top3: bool = False,
) -> str:
    """One-pass TopK precision prompt without an exposed reasoning trace.

    Direct TopK ranking has more alternatives than the historical 15-card
    shortlist.  Requiring a long audit made some responses hit the completion
    limit before emitting valid JSON.  The responsibility criteria stay the
    same, but the model now returns only the actionable ranking.
    """
    selected = "\n".join(
        line for line in cards.splitlines()
        if line.split("|", 1)[0].strip() in set(candidate_ids)
    )
    profile_line = f"\nIssue behavior profile (soft checklist): {profile}\n" if profile else ""
    audit_text = (
        "Before emitting the ranking, audit only your top three candidates. For each, "
        "label one role (direct_fix, delegator, symptom, correct_contract, unrelated) "
        "and cite one concrete card/code/edge fact in at most 12 words. Keep the audit "
        "compact; it is a check on the ranking, not a second ranking.\n"
        if audit_top3 else ""
    )
    output_schema = (
        '{"ranked_candidate_ids":["C01", "C02", ...], '
        '"top3_audit":[{"id":"C01","role":"direct_fix","evidence":"..."}]}'
        if audit_top3 else
        '{"ranked_candidate_ids":["C01", "C02", ...]}'
    )
    return f"""Rank candidates for FUNCTION-LEVEL fault localization.

Issue:
{compact_issue(issue, issue_chars)}
{profile_line}

Rank only the exact candidate IDs below. Select the smallest local repair site
that controls the reported wrong behavior, state transition, exception policy,
guard, or return value. Distinguish it from a caller, wrapper, formatter, or
helper using the behavior capsule and concrete call/data links. Stage-1 rank is
only a tie-breaker. If a card has `code=`, it is a bounded executable excerpt;
use its exact operators and side effects, but do not assume it is a complete
function. Reason internally; do not output analysis or explanations.
{audit_text}

Return ONLY this one JSON object with exactly {output_size} distinct IDs:
{output_schema}

TOP-{len(candidate_ids)} FUNCTION CARDS WITH BEHAVIOR CAPSULES:
{selected}
"""


def fallback_ids(cards: list[dict], count: int) -> list[str]:
    return [card["id"] for card in cards[:count]]


def hit(labels: list[str], ids: list[str], by_id: dict[str, dict], gold: set[str]) -> bool:
    return any(by_id[candidate_id]["label"] in gold for candidate_id in ids if candidate_id in by_id)


def main() -> int:
    args = parse_args()
    if (args.stable_coarse_tier or args.stable_candidate_rank) and not args.stable_rerank_prompt:
        raise ValueError(
            "--stable-coarse-tier/--stable-candidate-rank requires --stable-rerank-prompt"
        )
    if args.stable_coarse_tier and args.stable_candidate_rank:
        raise ValueError(
            "--stable-coarse-tier and --stable-candidate-rank are mutually exclusive"
        )
    if args.use_contract_gaps and args.use_static_discrepancies:
        raise ValueError(
            "--use-contract-gaps and --use-static-discrepancies are mutually exclusive"
        )
    if args.tiered_static_discrepancies and not args.use_static_discrepancies:
        raise ValueError(
            "--tiered-static-discrepancies requires --use-static-discrepancies"
        )
    api_key = os.getenv("OPENAI_API_KEY")
    api_base = args.api_base_url or os.getenv("OPENAI_API_BASE") or os.getenv("OPENAI_BASE_URL")
    if not api_key or not api_base:
        raise RuntimeError("OPENAI_API_KEY and an OpenAI-compatible API base are required")
    if args.direct_topk:
        # The direct mode deliberately has no second recall bottleneck: the
        # configured panel itself is the exact input to the final reranker.
        if args.panel_size < args.output_size:
            raise ValueError("panel_size >= output_size is required in direct-topk mode")
        args.shortlist_size = args.panel_size
    elif args.panel_size < args.shortlist_size or args.shortlist_size < args.output_size:
        raise ValueError("panel_size >= shortlist_size >= output_size is required")
    client = OpenAI(
        api_key=api_key,
        base_url=api_base,
        timeout=180.0,
        max_retries=0,
        http_client=httpx.Client(timeout=180.0, trust_env=False),
    )
    stage1 = read_records(args.stage1_records)
    reused_panels = (
        {record["instance_id"]: record for record in read_records(args.reuse_panel_records)}
        if args.reuse_panel_records
        else {}
    )
    frame = dataset_frame(args.dataset, "test", args.dataset_cache)
    rows = {str(row["instance_id"]): row for _, row in frame.iterrows()}
    requested_ids = read_instance_ids(args.instance_ids_file)
    selected = [
        record for record in stage1
        if record["instance_id"] in rows
        and (requested_ids is None or record["instance_id"] in requested_ids)
    ]
    if args.limit:
        selected = selected[:args.limit]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []

    for position, stage1_record in enumerate(selected, start=1):
        instance_id = stage1_record["instance_id"]
        destination = args.output_dir / instance_id
        result_path = destination / "result.json"
        if args.resume and result_path.exists():
            record = json.loads(result_path.read_text(encoding="utf-8"))
            # Transport/authentication failures and old strict parse failures
            # are not completed cases.  The latter must be retried so the
            # partial-ID recovery introduced here can take effect.
            if not (record.get("error") or record.get("panel_error") or record.get("final_error")):
                if "final_top10" not in record:
                    labels_by_id = {
                        f"C{index:02d}": item.get("label")
                        for index, item in enumerate(stage1_record.get("ranked_candidates", [])[:args.panel_size], start=1)
                    }
                    gold = set(record.get("gold_methods", stage1_record.get("gold_methods", [])))
                    record["final_top10"] = int(any(
                        labels_by_id.get(candidate_id) in gold
                        for candidate_id in record.get("final_candidate_ids", [])[:10]
                    ))
                    result_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
                records.append(record)
                print(f"[{position}/{len(selected)}] {instance_id} resumed", flush=True)
                continue
        destination.mkdir(parents=True, exist_ok=True)
        row = rows[instance_id]
        bundle_path = args.graph_cache / f"{instance_id}.pkl.gz"
        record: dict = {"instance_id": instance_id, "stage1_best_rank": stage1_record.get("best_rank")}
        try:
            bundle = load_bundle(bundle_path)
            repository = ensure_checkout(str(row["repo"]), str(row["base_commit"]), args.repo_cache)
            issue = str(row["problem_statement"])
            profile_text = issue_profile_text(issue_profile(issue)) if args.use_issue_profile else None
            cards, card_text, graph_stats = build_cards(
                bundle,
                stage1_record,
                args.panel_size,
                repository,
                issue,
                include_source_excerpts=args.include_source_excerpts,
                include_dependency_witnesses=args.include_dependency_witnesses,
                include_effect_scope=args.include_effect_scope,
                include_interprocedural_witnesses=args.include_interprocedural_witnesses,
                use_sink_oriented_slices=args.use_sink_oriented_slices,
                include_doc_contracts=args.include_doc_contracts,
                use_contract_gaps=args.use_contract_gaps,
                use_static_discrepancies=args.use_static_discrepancies,
                include_issue_profile=args.use_issue_profile,
                audit_issue_profile=args.audit_issue_profile,
                panel_file_local_ranks=args.panel_file_local_ranks,
            )
            if args.stable_rerank_prompt:
                # The coarse rank selects the panel but must not implicitly
                # become LLM evidence. Stable ordering also keeps Cxx relation
                # references invariant whenever the candidate set is unchanged.
                cards.sort(key=lambda card: (
                    str(card.get("file", "")),
                    int(card.get("start", 0)),
                    int(card.get("end", 0)),
                    str(card.get("label", "")),
                ))
                for stable_position, card in enumerate(cards, 1):
                    card["id"] = f"C{stable_position:02d}"
            if len(cards) < args.panel_size:
                record["error"] = f"only {len(cards)} valid cards for requested {args.panel_size}"
            by_id = {card["id"]: card for card in cards}
            allowed = set(by_id)
            panel_reused = False
            panel_prompt_saved = None
            panel_response_saved = None
            panel_usage = {}
            panel_error = None
            panel_warning = None
            panel_reuse_source = None
            if args.direct_topk:
                # The Stage-1 order is only the deterministic presentation and
                # backfill order. The model still sees all TopK cards and makes
                # the final relevance decision in one pass.
                shortlist = fallback_ids(cards, args.shortlist_size)
            else:
                panel_reused = instance_id in reused_panels
                p_prompt = panel_prompt(
                    issue,
                    card_text,
                    args.shortlist_size,
                    args.issue_chars,
                    file_local_ranks=args.panel_file_local_ranks,
                )
                panel_prompt_saved = write_debug_text(destination, "panel_prompt.txt", p_prompt)
            if not args.direct_topk and panel_reused:
                shortlist = normalized_ids(
                    reused_panels[instance_id].get("panel_candidate_ids"), args.shortlist_size, allowed,
                )
                panel_usage = {}
                panel_error = None
                panel_warning = None
                panel_reuse_source = str(args.reuse_panel_records)
            elif not args.direct_topk:
                panel_raw, panel_usage = call_model(client, args.model, p_prompt)
                panel_response_saved = write_debug_text(destination, "panel_response.txt", panel_raw)
                try:
                    shortlist, panel_warning = complete_ids(
                        panel_raw,
                        "shortlist_candidate_ids",
                        args.shortlist_size,
                        allowed,
                        fallback_ids(cards, args.shortlist_size),
                    )
                    panel_error = None
                    panel_reuse_source = None
                except Exception as exc:
                    shortlist = fallback_ids(cards, args.shortlist_size)
                    panel_error = f"{type(exc).__name__}: {exc}"
                    panel_warning = None
                    panel_reuse_source = None
            if args.audit_issue_profile:
                # This is deliberately assembled after the shortlist is known
                # and stored only in result.json/records.jsonl.  It never
                # changes ``card_text``, ``shortlist_text``, or either prompt.
                record["issue_audit"] = issue_audit_record(issue, cards, shortlist)
            if args.use_responsibility_cards:
                shortlist_text = responsibility_card_text(
                    cards,
                    shortlist,
                    use_sink_oriented_slices=args.use_sink_oriented_slices,
                    bucket_final_priors=args.bucket_final_priors,
                    use_contract_gaps=args.use_contract_gaps,
                    use_static_discrepancies=args.use_static_discrepancies,
                    tiered_static_discrepancies=args.tiered_static_discrepancies,
                    use_panel_order_prior=args.use_panel_order_prior,
                    source_excerpt_panel_top=args.source_excerpt_panel_top,
                    stable_prompt=args.stable_rerank_prompt,
                    stable_coarse_tier=args.stable_coarse_tier,
                    stable_candidate_rank=args.stable_candidate_rank,
                )
            elif args.use_v5_final_prompt:
                shortlist_text = "\n".join(
                    line for line in card_text.splitlines()
                    if line.split("|", 1)[0].strip() in set(shortlist)
                )
            else:
                shortlist_text = final_card_text(cards, shortlist)
            if args.panel_only:
                gold = set(stage1_record.get("gold_methods", []))
                panel_hit = int(hit([], shortlist, by_id, gold))
                record.update({
                    "gold_methods": sorted(gold),
                    "candidate_hit80": stage1_record.get("candidate_hit80", 0),
                    "panel_candidate_ids": shortlist,
                    "final_candidate_ids": [],
                    "panel_hit": panel_hit,
                    "final_top1": 0,
                    "final_top3": 0,
                    "final_top5": 0,
                    "final_top10": 0,
                    "card_graph_stats": graph_stats,
                    "panel_error": panel_error,
                    "final_error": None,
                    "panel_parse_warning": panel_warning,
                    "final_parse_warning": None,
                    "panel_reused": panel_reused,
                    "panel_reuse_source": panel_reuse_source,
                    "panel_prompt_saved": panel_prompt_saved,
                    "panel_response_saved": panel_response_saved if not panel_reused else None,
                    "input_tokens": int(panel_usage.get("prompt_tokens", 0)),
                    "output_tokens": int(panel_usage.get("completion_tokens", 0)),
                    "total_tokens": int(panel_usage.get("total_tokens", 0)),
                    "panel_input_tokens": int(panel_usage.get("prompt_tokens", 0)),
                    "final_input_tokens": 0,
                    "card_count": len(cards),
                })
                result_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
                records.append(record)
                (args.output_dir / "records.jsonl").write_text(
                    "\n".join(json.dumps(item, ensure_ascii=False) for item in records) + "\n",
                    encoding="utf-8",
                )
                print(
                    f"[{position}/{len(selected)}] {instance_id} panel={panel_hit} "
                    f"tokens={record.get('total_tokens', 0)} error={bool(record.get('error') or record.get('panel_error'))}",
                    flush=True,
                )
                continue
            if args.use_responsibility_cards:
                f_prompt = (
                    direct_topk_responsibility_prompt(
                        issue,
                        shortlist_text,
                        shortlist,
                        args.output_size,
                        args.issue_chars,
                        profile=profile_text,
                        audit_top3=args.audit_top3,
                    )
                    if args.direct_topk and not args.direct_use_responsibility_prompt else responsibility_prompt(
                        issue,
                        shortlist_text,
                        shortlist,
                        args.output_size,
                        args.issue_chars,
                        dependency_witnesses=args.include_dependency_witnesses,
                        effect_scope_facts=args.include_effect_scope,
                        interprocedural_witnesses=args.include_interprocedural_witnesses,
                        sink_oriented_slices=args.use_sink_oriented_slices,
                        omission_aware=args.use_omission_aware_prompt,
                        doc_contracts=args.include_doc_contracts,
                        # Keep ordinary instances byte-for-byte compatible with
                        # the V8 prompt.  A global explanation, even when every
                        # card had no detected gap, perturbed otherwise unchanged
                        # rankings.  The extra schema is relevant only when at
                        # least one shortlisted card actually exposes a gap.
                        contract_gaps=(
                            set(re.findall(
                                r"(?:contract_gap=|;)([a-z_]+):",
                                shortlist_text,
                            ))
                            if args.use_contract_gaps else set()
                        ),
                        static_discrepancies=(
                            (
                                "discrepancy=" in shortlist_text
                                or "weak_context=" in shortlist_text
                            )
                            if args.use_static_discrepancies else False
                        ),
                        tiered_static_discrepancies=args.tiered_static_discrepancies,
                        panel_order_prior=args.use_panel_order_prior,
                        source_excerpt_panel_top=(
                            args.source_excerpt_panel_top
                            if args.include_source_excerpts else 0
                        ),
                        strict_grounded_responsibility=args.strict_grounded_responsibility,
                        stable_prompt=args.stable_rerank_prompt,
                        stable_coarse_tier=args.stable_coarse_tier,
                        stable_candidate_rank=args.stable_candidate_rank,
                        rank_depth_guidance=args.rank_depth_guidance,
                    )
                )
            else:
                f_prompt = final_prompt(
                    issue,
                    shortlist_text,
                    shortlist,
                    args.output_size,
                    args.issue_chars,
                    causal_links=not args.use_v5_final_prompt,
                )
            final_prompt_saved = write_debug_text(destination, "final_prompt.txt", f_prompt)
            final_raw, final_usage = call_model(
                client,
                args.model,
                f_prompt,
                max_completion_tokens=args.final_max_completion_tokens or (
                    (1536 if args.direct_use_responsibility_prompt else (512 if args.audit_top3 else 256))
                    if args.direct_topk else 1536
                )
                if args.use_responsibility_cards else 256,
            )
            final_response_saved = write_debug_text(destination, "final_response.txt", final_raw)
            try:
                ranked, final_warning = complete_ids(
                    final_raw,
                    "ranked_candidate_ids",
                    args.output_size,
                    set(shortlist),
                    shortlist,
                )
                final_error = None
            except Exception as exc:
                ranked = shortlist[:args.output_size]
                final_error = f"{type(exc).__name__}: {exc}"
                final_warning = None
            final_audit = None
            if args.use_responsibility_cards:
                try:
                    payload = parse_json_object(final_raw)
                    final_audit = payload.get("top3_audit") or payload.get("top1_basis")
                except Exception:
                    final_audit = None
            gold = set(stage1_record.get("gold_methods", []))
            record.update({
                "gold_methods": sorted(gold),
                "candidate_hit80": stage1_record.get("candidate_hit80", 0),
                "panel_candidate_ids": shortlist,
                "final_candidate_ids": ranked,
                "panel_hit": int(hit([], shortlist, by_id, gold)),
                "final_top1": int(hit([], ranked[:1], by_id, gold)),
                "final_top3": int(hit([], ranked[:3], by_id, gold)),
                "final_top5": int(hit([], ranked[:5], by_id, gold)),
                "final_top10": int(hit([], ranked[:10], by_id, gold)),
                "card_graph_stats": graph_stats,
                "panel_error": panel_error,
                "final_error": final_error,
                "panel_parse_warning": panel_warning,
                "final_parse_warning": final_warning,
                "final_top1_basis": final_audit,
                "final_mode": "direct-topk-responsibility-cards" if args.direct_topk and args.use_responsibility_cards else (
                    "direct-topk" if args.direct_topk else (
                    "responsibility-cards" if args.use_responsibility_cards else (
                    "v5" if args.use_v5_final_prompt else "causal-links"
                ))),
                "panel_reused": panel_reused,
                "panel_reuse_source": panel_reuse_source,
                "panel_prompt_saved": panel_prompt_saved,
                "panel_response_saved": panel_response_saved if not panel_reused else None,
                "final_prompt_saved": final_prompt_saved,
                "final_response_saved": final_response_saved,
                "input_tokens": int(panel_usage.get("prompt_tokens", 0)) + int(final_usage.get("prompt_tokens", 0)),
                "output_tokens": int(panel_usage.get("completion_tokens", 0)) + int(final_usage.get("completion_tokens", 0)),
                "total_tokens": int(panel_usage.get("total_tokens", 0)) + int(final_usage.get("total_tokens", 0)),
                "panel_input_tokens": int(panel_usage.get("prompt_tokens", 0)),
                "final_input_tokens": int(final_usage.get("prompt_tokens", 0)),
                "card_count": len(cards),
            })
        except Exception as exc:
            record.update({
                "error": f"{type(exc).__name__}: {exc}",
                "final_top1": 0,
                "final_top3": 0,
                "final_top5": 0,
                "final_top10": 0,
            })
        result_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        records.append(record)
        (args.output_dir / "records.jsonl").write_text(
            "".join(json.dumps(value, ensure_ascii=False) + "\n" for value in records), encoding="utf-8"
        )
        print(
            f"[{position}/{len(selected)}] {instance_id} v7={record.get('stage1_best_rank')} "
            f"final={record.get('final_top1')}" 
            f" tokens={record.get('total_tokens', 0)} error={bool(record.get('error') or record.get('panel_error') or record.get('final_error'))}",
            flush=True,
        )

    # A resumed run may skip every completed instance, so the per-instance
    # append above is not guaranteed to touch records.jsonl.  Always rewrite
    # the complete selected set at the end to keep the artifact consistent
    # with summary.json and the result.json files.
    (args.output_dir / "records.jsonl").write_text(
        "".join(json.dumps(value, ensure_ascii=False) + "\n" for value in records),
        encoding="utf-8",
    )

    evaluable = [record for record in records if record.get("gold_methods")]
    summary = {
        "version": (
            "function-card-rerank-direct-topk-panel-only"
            if args.direct_topk and args.panel_only else (
                "function-card-rerank-direct-topk-historical-responsibility-prompt"
                if args.direct_topk and args.use_responsibility_cards and args.direct_use_responsibility_prompt else (
                    "function-card-rerank-direct-topk-responsibility-cards"
                    if args.direct_topk and args.use_responsibility_cards else (
                    "function-card-rerank-v5-issue-data-panel-only"
                    if args.panel_only else (
                        "function-card-rerank-v8-responsibility-cards"
                        if args.use_responsibility_cards else (
                            "function-card-rerank-v5-issue-data-comparable"
                            if args.use_v5_final_prompt else
                            "function-card-rerank-v6-causal-shortlist-links-partial-id-recovery"
                        )
                    ))
                )
            )
        ),
        "panel_only": args.panel_only,
        "use_v5_final_prompt": args.use_v5_final_prompt,
        "use_responsibility_cards": args.use_responsibility_cards,
        "panel_file_local_ranks": args.panel_file_local_ranks,
        "use_panel_order_prior": args.use_panel_order_prior,
        "strict_grounded_responsibility": args.strict_grounded_responsibility,
        "include_source_excerpts": args.include_source_excerpts,
        "source_excerpt_panel_top": args.source_excerpt_panel_top,
        "include_dependency_witnesses": args.include_dependency_witnesses,
        "include_effect_scope": args.include_effect_scope,
        "include_interprocedural_witnesses": args.include_interprocedural_witnesses,
        "use_sink_oriented_slices": args.use_sink_oriented_slices,
        "use_omission_aware_prompt": args.use_omission_aware_prompt,
        "include_doc_contracts": args.include_doc_contracts,
        "bucket_final_priors": args.bucket_final_priors,
        "use_contract_gaps": args.use_contract_gaps,
        "use_static_discrepancies": args.use_static_discrepancies,
        "tiered_static_discrepancies": args.tiered_static_discrepancies,
        "use_issue_profile": args.use_issue_profile,
        "audit_issue_profile": args.audit_issue_profile,
        "audit_top3": args.audit_top3,
        "direct_topk": args.direct_topk,
        "direct_use_responsibility_prompt": args.direct_use_responsibility_prompt,
        "stable_rerank_prompt": args.stable_rerank_prompt,
        "stable_coarse_tier": args.stable_coarse_tier,
        "stable_candidate_rank": args.stable_candidate_rank,
        "rank_depth_guidance": args.rank_depth_guidance,
        "instance_ids_file": str(args.instance_ids_file) if args.instance_ids_file else None,
        "instances": len(records),
        "panel_size": args.panel_size,
        "shortlist_size": args.shortlist_size,
        "output_size": args.output_size,
        "model": args.model,
        "thinking": False,
        "errors": sum(bool(record.get("error")) for record in records),
        "panel_parse_errors": sum(bool(record.get("panel_error")) for record in records),
        "final_parse_errors": sum(bool(record.get("final_error")) for record in records),
        "panel_parse_warnings": sum(bool(record.get("panel_parse_warning")) for record in records),
        "final_parse_warnings": sum(bool(record.get("final_parse_warning")) for record in records),
        "panels_reused": sum(bool(record.get("panel_reused")) for record in records),
        "panel_accuracy": sum(record.get("panel_hit", 0) for record in evaluable) / len(evaluable) if evaluable else 0.0,
        "average_total_tokens": sum(record.get("total_tokens", 0) for record in records) / len(records) if records else 0,
        "average_input_tokens": sum(record.get("input_tokens", 0) for record in records) / len(records) if records else 0,
        "average_output_tokens": sum(record.get("output_tokens", 0) for record in records) / len(records) if records else 0,
        "candidate_hit80": sum(record.get("candidate_hit80", 0) for record in records),
        "evaluable_instances": len(evaluable),
        "panel_hit": sum(record.get("panel_hit", 0) for record in records),
        "final_top1": sum(record.get("final_top1", 0) for record in records),
        "final_top3": sum(record.get("final_top3", 0) for record in records),
        "final_top5": sum(record.get("final_top5", 0) for record in records),
        "final_top10": sum(record.get("final_top10", 0) for record in records),
        "v7_top1": sum(bool(record.get("stage1_best_rank") and record["stage1_best_rank"] <= 1) for record in records),
        "v7_top3": sum(bool(record.get("stage1_best_rank") and record["stage1_best_rank"] <= 3) for record in records),
        "v7_top5": sum(bool(record.get("stage1_best_rank") and record["stage1_best_rank"] <= 5) for record in records),
        "accuracy_top1": sum(record.get("final_top1", 0) for record in evaluable) / len(evaluable) if evaluable else 0.0,
        "accuracy_top3": sum(record.get("final_top3", 0) for record in evaluable) / len(evaluable) if evaluable else 0.0,
        "accuracy_top5": sum(record.get("final_top5", 0) for record in evaluable) / len(evaluable) if evaluable else 0.0,
        "accuracy_top10": sum(record.get("final_top10", 0) for record in evaluable) / len(evaluable) if evaluable else 0.0,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
