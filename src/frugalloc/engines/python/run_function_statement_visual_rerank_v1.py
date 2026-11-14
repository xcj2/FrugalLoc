"""Rerank functions using statement-level static evidence and code images.

The output remains function-level.  Statement candidates are internal evidence:
they select and highlight issue-relevant operations inside each shortlisted
function, while blank-free full-function images preserve surrounding code.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import textwrap
import time
import traceback

import httpx
from openai import OpenAI
from PIL import Image, ImageDraw

import run_statement_two_stage_v1 as statement


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--function-records", type=Path, required=True)
    parser.add_argument("--stage1-records", type=Path, required=True)
    parser.add_argument(
        "--base-prompt-dir",
        type=Path,
        help=(
            "Optional completed V8 run directory. When supplied, retain each "
            "instance's final_prompt.txt (Issue + responsibility cards) and "
            "append statement-level visual evidence instead of replacing it."
        ),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--graph-cache", type=Path, default=Path(".cache/frugalloc/graphs"))
    parser.add_argument("--repo-cache", type=Path, default=Path(".cache/frugalloc/repos"))
    parser.add_argument("--dataset-cache", type=Path, default=Path(".cache/frugalloc/datasets"))
    parser.add_argument(
        "--dataset",
        default="SWE-bench/SWE-bench_Lite",
        help="Hugging Face dataset name used to load Issue and repository metadata.",
    )
    parser.add_argument("--model", default="qwen3.7-plus")
    parser.add_argument("--review-contract", choices=("legacy", "stable-v1"), default="legacy",
        help="stable-v1 aligns relation IDs and uses concise schema-constrained review output.")
    parser.add_argument("--api-base-url")
    parser.add_argument("--candidate-source", choices=("panel", "final"), default="panel")
    parser.add_argument("--function-candidate-k", type=int, default=15)
    parser.add_argument("--statement-k", type=int, default=50)
    parser.add_argument("--max-statements-per-function", type=int, default=6)
    parser.add_argument("--output-size", type=int, default=10)
    parser.add_argument("--issue-chars", type=int, default=6000)
    parser.add_argument("--image-width", type=int, default=1800)
    parser.add_argument("--max-image-height", type=int, default=1500)
    parser.add_argument(
        "--visual-mode",
        choices=(
            "full", "compact", "relational", "codeocr-bfr", "codeocr-audit",
            "paper-bfr-audit", "source-context-audit", "structured-codegraph",
        ),
        default="full",
    )
    parser.add_argument(
        "--visual-function-k",
        type=int,
        default=0,
        help="Render only the first K candidates (0 means every candidate).",
    )
    parser.add_argument(
        "--audit-repeats",
        type=int,
        default=1,
        help="Independent visual-audit samples; Top1 is chosen by majority vote.",
    )
    parser.add_argument(
        "--audit-gate",
        choices=("strong", "balanced", "verified"),
        default="strong",
        help=(
            "strong uses only verified local contradictions; balanced also "
            "audits when the preliminary Top1 lacks support from at least two "
            "of the fused, V5, and semantic rank leaders; verified excludes "
            "generic state-producer and rank-disagreement triggers."
        ),
    )
    parser.add_argument(
        "--audit-decision-mode",
        choices=("rank-all", "top1-verify"),
        default="rank-all",
        help=(
            "rank-all asks the visual model to rerank every candidate. "
            "top1-verify permits only a line-grounded keep/override decision "
            "and preserves every other preliminary position."
        ),
    )
    parser.add_argument(
        "--blind-visual-rerank",
        action="store_true",
        help=(
            "Ablation: give the model only the Issue and anonymized code images "
            "for all candidate functions. Candidate IDs and display order are "
            "deterministically randomized so the preliminary rank is hidden; "
            "no V8 cards, rank facts, or audit facts are included."
        ),
    )
    parser.add_argument(
        "--blind-audit-gate",
        choices=("all", "balanced"),
        default="all",
        help=(
            "Controls which instances enter blind visual reranking. `all` "
            "reranks every instance; `balanced` uses the ordinary balanced "
            "static gate but does not reveal its ranks or facts to the model."
        ),
    )
    parser.add_argument(
        "--graph-constraint-rerank",
        action="store_true",
        help=(
            "With --blind-visual-rerank, ask the visual model for optional "
            "pairwise ordering constraints grounded in candidate-to-candidate "
            "call, field-flow, or override edges. Valid constraints are "
            "applied as stable local insertions to the text Top10."
        ),
    )
    parser.add_argument(
        "--joint-multimodal-rerank",
        action="store_true",
        help=(
            "With --blind-visual-rerank and --base-prompt-dir, rerank the "
            "same Top10 from rank-free global static cards plus anonymized "
            "local-code images and candidate dependency edges."
        ),
    )
    parser.add_argument(
        "--text-aligned-joint-prompt",
        action="store_true",
        help=(
            "Prompt variant for joint multimodal reranking that carries the "
            "complete text-stage Top10 order and Top1 rationale into a full "
            "source-context refinement. It does not use a keep/replace decision."
        ),
    )
    parser.add_argument(
        "--text-aligned-joint-prompt-v2",
        action="store_true",
        help=(
            "Comparative text-aligned prompt: treat the text order as a weak "
            "tie-breaker, compare its Top1 with the strongest source-grounded "
            "alternative, and still return the complete Top10."
        ),
    )
    parser.add_argument(
        "--text-aligned-joint-prompt-v3",
        action="store_true",
        help=(
            "Autonomous-adjustment text-aligned prompt: start from the text "
            "ranking, let code evidence justify any number of adjustments, "
            "and return the resulting complete Top10 only as an output format."
        ),
    )
    parser.add_argument(
        "--text-aligned-include-full-cards",
        action="store_true",
        help=(
            "Prompt-only V3 ablation: append the complete responsibility-card "
            "line for each of the same Top10 candidates, preserving all fields "
            "from the text-stage prompt."
        ),
    )
    parser.add_argument(
        "--text-aligned-card-ablation",
        choices=("full", "no-relation-fields", "no-ranking-prior", "no-candidate-rank", "no-behavior"),
        default="full",
        help=(
            "Filter fields only from the complete Top10 function details used "
            "by the text-aligned review. no-relation-fields removes textual "
            "call/override/field-flow/neighborhood fields that are duplicated "
            "by the relation graph; no-ranking-prior removes candidate_rank and "
            "within_shortlist; no-candidate-rank removes only candidate_rank; "
            "no-behavior removes only the derived behavior capsule. "
            "All leave the prompt wording and images unchanged."
        ),
    )
    parser.add_argument(
        "--text-aligned-v3-legacy-decision-reason",
        action="store_true",
        help=(
            "Prompt-only V3 ablation: keep the text-aligned inputs, but use "
            "the legacy joint review's independent smallest-concrete-change "
            "decision tendency and require a top1 required_change field."
        ),
    )
    parser.add_argument(
        "--without-function-text-reranking",
        action="store_true",
        help=(
            "Ablate the Top-30-to-Top-10 language-model text reranker. The "
            "supplied function records must contain the fusion-stage Top-10; "
            "the final review prompt describes that order as a fusion prior "
            "and does not include a text-stage Top-1 rationale."
        ),
    )
    parser.add_argument(
        "--codegraph-prompt-variant",
        choices=(
            "baseline",
            "causal-owner",
            "counterfactual-patch",
            "trace-and-compare",
            "focused-comparison",
            "evidence-checklist",
            "patch-obligation",
            "selective-graph",
            "graph-first",
            "edge-list",
            "concise-rubric",
            "contract-path",
            "contract-path-v2",
        ),
        default="baseline",
        help=(
            "Text-only wording variant for the source-context plus relation-graph "
            "review. The default preserves the existing prompt."
        ),
    )
    parser.add_argument(
        "--structured-codegraph-rerank",
        action="store_true",
        help=(
            "Rerank the complete text Top10 from an explicit statement-level "
            "code graph plus candidate call/override/field-flow relations. "
            "The preliminary text order is retained as a weak prior, not a gate."
        ),
    )
    parser.add_argument(
        "--codegraph-defect-owner",
        action="store_true",
        help=(
            "V10 ablation: use the text order as the only rank prior, ask for "
            "the function that owns the defective state/operation rather than "
            "any possible repair boundary, and expose a value-producing anchor."
        ),
    )
    parser.add_argument(
        "--evidence-preserving-codegraph",
        action="store_true",
        help=(
            "Use structured statement graphs as complementary evidence while "
            "retaining the text Top10 order unless an exact displayed node or "
            "directed edge supports a change. Static function cards are omitted."
        ),
    )
    parser.add_argument(
        "--evidence-preserving-prompt-v2",
        action="store_true",
        help=(
            "Prompt-only ablation for evidence-preserving codegraph: request a "
            "complete final ranking without implying that ranks must change, "
            "and include the anonymized text-stage Top1 rationale."
        ),
    )
    parser.add_argument(
        "--evidence-preserving-prompt-v3",
        action="store_true",
        help=(
            "Balanced prompt-only ablation: keep the complete-ranking wording "
            "and text-stage Top1 rationale, but audit the incumbent and its "
            "strongest challenger under the same patch-ownership criterion."
        ),
    )
    parser.add_argument(
        "--evidence-preserving-prompt-v4",
        action="store_true",
        help=(
            "Evidence-baseline prompt ablation: require displayed source to "
            "rebut the text-stage Top1 rationale, avoid outer-orchestrator and "
            "Issue-proposed-location bias, and still return a complete ranking."
        ),
    )
    parser.add_argument(
        "--omit-candidate-relations",
        action="store_true",
        help=(
            "Ablation: remove every inter-function call, override, field-flow, "
            "and bridge relation from both the prompt and rendered overview. "
            "Within-function source/statement evidence is retained."
        ),
    )
    parser.add_argument(
        "--graph-grounded-top1-verify",
        action="store_true",
        help=(
            "With blind top1-verify, permit a replacement only when it cites "
            "both an exact challenger source line and a candidate-graph path "
            "between the challenger and the current text Top1."
        ),
    )
    parser.add_argument(
        "--graph-assisted-top1-verify",
        action="store_true",
        help=(
            "With blind top1-verify, show candidate-graph relations as "
            "responsibility context while requiring only exact source-line "
            "evidence for a replacement."
        ),
    )
    parser.add_argument("--omit-code-images", action="store_true",
                        help="Omit source-code panels, retain candidate relation topology and text details.")
    parser.add_argument("--compact-functions-per-image", type=int, default=3)
    parser.add_argument("--compact-anchors-per-function", type=int, default=3)
    parser.add_argument("--compact-patch-size", type=int, default=28)
    parser.add_argument(
        "--visual-token-budget",
        type=int,
        default=3600,
        help=(
            "Approximate patch budget for paper-bfr-audit. The renderer aligns "
            "the canvas to compact-patch-size and chooses the largest font that fits."
        ),
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Skip this many ordered instances before applying --limit.",
    )
    parser.add_argument("--instance-ids-file", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument(
        "--cross-function-links",
        action="store_true",
        help="Ablation: append conservative attribute write-to-read links.",
    )
    return parser.parse_args()


def resolve_functions(
    function_record: dict,
    stage1_record: dict,
    source: str,
    limit: int,
    candidate_labels_by_id: dict[str, str | dict] | None = None,
) -> tuple[list[dict], list[str]]:
    key = "panel_candidate_ids" if source == "panel" else "final_candidate_ids"
    candidate_ids = function_record.get(key) or []
    stage1_ranked = stage1_record.get("ranked_candidates") or []
    stage1_by_label = {
        str(item.get("label")): item
        for item in stage1_ranked
        if item.get("label")
    }
    functions: list[dict] = []
    warnings: list[str] = []
    for rank, value in enumerate(candidate_ids[:limit], 1):
        label_descriptor = (candidate_labels_by_id or {}).get(str(value).strip())
        stable_label = (
            str(label_descriptor.get("label") or "")
            if isinstance(label_descriptor, dict) else str(label_descriptor or "")
        )
        stable_start = (
            int(label_descriptor["start"])
            if isinstance(label_descriptor, dict) and label_descriptor.get("start") is not None
            else None
        )
        if stable_label:
            def unique_match(items: list[dict]) -> dict | None:
                if len(items) == 1:
                    return items[0]
                if stable_start is not None:
                    at_start = [
                        item for item in items
                        if int(item.get("start") or -1) == stable_start
                    ]
                    if len(at_start) == 1:
                        return at_start[0]
                return None

            matched = stage1_by_label.get(stable_label)
            if matched is None:
                full_suffix_matches = [
                    item for label, item in stage1_by_label.items()
                    if label.endswith(stable_label)
                ]
                matched = unique_match(full_suffix_matches)
            if matched is None:
                # Compact cards may truncate a long signature.  A truncated
                # path/signature prefix is still safe when it occurs in exactly
                # one Stage-1 label.
                partial_matches = [
                    item for label, item in stage1_by_label.items()
                    if stable_label in label
                ]
                matched = unique_match(partial_matches)
            if matched is None and "/" in stable_label:
                # Some compact cards also left-truncate long paths with an
                # ellipsis.  Match the filename, qualified name, and available
                # signature prefix, but only when that tail is unique.
                stable_tail = stable_label.rsplit("/", 1)[-1].lstrip(".")
                tail_matches = [
                    item for label, item in stage1_by_label.items()
                    if stable_tail in label
                ]
                matched = unique_match(tail_matches)
            if matched is None and "::" in stable_label:
                qualname = stable_label.split("::", 1)[1].split("(", 1)[0]
                qualname_matches = [
                    item for label, item in stage1_by_label.items()
                    if f"::{qualname}(" in label
                ]
                matched = unique_match(qualname_matches)
            if matched is None:
                stable_without_signature = re.sub(
                    r"\([^()]*(?:\([^()]*\)[^()]*)*\)$", "", stable_label
                )
                suffix_matches = [
                    item for label, item in stage1_by_label.items()
                    if re.sub(r"\([^()]*(?:\([^()]*\)[^()]*)*\)$", "", label)
                    .endswith(stable_without_signature)
                ]
                matched = unique_match(suffix_matches)
            if matched is None:
                warnings.append(f"{value} has no Stage-1 label match: {stable_label}")
                continue
            item = dict(matched)
            item["function_rank"] = rank
            item["function_id"] = str(value).strip()
            functions.append(item)
            continue
        match = statement.FUNCTION_ID_RE.match(str(value).strip())
        if not match:
            warnings.append(f"invalid function ID: {value}")
            continue
        position = int(match.group(1)) - 1
        if not 0 <= position < len(stage1_ranked):
            warnings.append(f"{value} has no Stage-1 candidate")
            continue
        item = dict(stage1_ranked[position])
        item["function_rank"] = rank
        item["function_id"] = f"C{position + 1:02d}"
        functions.append(item)
    return functions, warnings


def candidate_labels_from_base_prompt(base_prompt: str) -> dict[str, dict]:
    """Recover signature-qualified labels for the text-stage candidate IDs.

    Function names alone are ambiguous when a file contains multiple historical
    definitions with the same qualified name.  The compact text cards retain a
    separate ``sig`` field, so include its argument list when resolving the
    exact Stage-1 candidate instead of silently dropping ambiguous functions.
    """
    labels: dict[str, dict] = {}
    for line in base_prompt.splitlines():
        match = re.match(r"^(C\d+)\|fn=([^|]+)\|(?:sig=([^|]+)\|)?", line)
        if not match:
            continue
        candidate_id, function_name, signature = match.groups()
        stable_label = function_name
        if signature and "(" in signature:
            stable_label += signature[signature.find("("):]
        location = re.search(r"\|loc=(\d+)-(\d+)\|", line)
        labels[candidate_id] = {
            "label": stable_label,
            "start": int(location.group(1)) if location else None,
            "end": int(location.group(2)) if location else None,
        }
    return labels


def ablate_text_aligned_card_fields(base_prompt: str, mode: str) -> str:
    """Remove selected compact-card fields without changing prompt wording.

    The relation graph already renders cross-candidate calls, overrides, field
    flow, and short-list neighborhoods.  This ablation tests whether repeating
    those facts in the function-detail text distracts from source evidence.
    """
    if mode == "full":
        return base_prompt
    if mode == "no-ranking-prior":
        relation_prefixes = ("candidate_rank=", "within_shortlist=")
    elif mode == "no-candidate-rank":
        relation_prefixes = ("candidate_rank=",)
    elif mode == "no-behavior":
        relation_prefixes = ("behavior=",)
    elif mode == "no-relation-fields":
        relation_prefixes = (
            "call>", "caller>", "in>", "out>", "override=", "sibling=",
            "within_shortlist=",
        )
    else:
        raise ValueError(f"unsupported text-aligned card ablation: {mode}")
    rewritten: list[str] = []
    for line in base_prompt.splitlines():
        if not re.match(r"^C\d+\|", line):
            rewritten.append(line)
            continue
        fields = line.split("|")
        rewritten.append("|".join(
            field for field in fields
            if not field.startswith(relation_prefixes)
        ))
    return "\n".join(rewritten)


def function_evidence_lines(functions: list[dict], candidates: list[object]) -> str:
    grouped: dict[str, list[object]] = defaultdict(list)
    for candidate in candidates:
        grouped[candidate.function_id].append(candidate)
    lines: list[str] = []
    for function in functions:
        function_id = str(function["function_id"])
        evidence = sorted(
            grouped.get(function_id, []),
            key=lambda item: (item.coarse_rank, item.start, item.id),
        )
        anchors = []
        for item in evidence[:6]:
            dependence = []
            if item.backward_ids:
                dependence.append("back")
            if item.forward_ids:
                dependence.append("forward")
            code = str(item.text).strip()
            roles = []
            if item.kind in {"If", "While", "For", "Assert", "IfExp"}:
                roles.append("guard")
            if item.definitions or re.search(r"(^|\s)(setattr|delattr)\s*\(", code):
                roles.append("write")
            if item.kind in {"Return", "Yield", "YieldFrom"}:
                roles.append("return")
            if item.kind in {"Raise", "Try", "ExceptHandler"}:
                roles.append("exception")
            if "Call" in item.kind or re.search(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*\s*\(", code):
                roles.append("call")
            anchors.append(
                f"{item.id}@L{item.start}:{item.kind}"
                f"[role={'+'.join(roles) or 'operation'};"
                f"defs={','.join(item.definitions[:3]) or '-'};"
                f"uses={','.join(item.uses[:3]) or '-'};"
                f"dep={'+'.join(dependence) or '-'};score={item.static_score:.3f}]"
            )
        lines.append(
            f"{function_id}|panel_rank={function['function_rank']}|"
            f"fn={function.get('label', function.get('qualname', '-'))}|"
            f"highlighted_statements={' ; '.join(anchors) or '-'}"
        )
    return "\n".join(lines)


def cross_function_statement_links(
    all_candidates: list[object],
    selected_candidates: list[object],
    limit: int = 40,
) -> str:
    """Render conservative field producer-to-consumer links across functions.

    Local variable names are deliberately excluded: the same short name in two
    functions is not a data-flow edge.  Attribute definitions such as
    ``self.ordering_parts`` are stable enough to expose a source-derived class
    state handoff without inventing dynamic runtime flow.
    """
    selected_ids = {id(item) for item in selected_candidates}
    writers: dict[str, list[object]] = defaultdict(list)
    readers: dict[str, list[object]] = defaultdict(list)
    for item in all_candidates:
        for symbol in item.definitions:
            if "." in symbol:
                writers[str(symbol)].append(item)
        for symbol in item.uses:
            if "." in symbol:
                readers[str(symbol)].append(item)
    links: list[tuple[tuple[int, int, int, str], str]] = []
    seen: set[tuple[str, str, str]] = set()
    for symbol in sorted(set(writers) & set(readers)):
        for writer in writers[symbol]:
            for reader in readers[symbol]:
                if writer.function_id == reader.function_id:
                    continue
                key = (writer.function_id, reader.function_id, symbol)
                if key in seen:
                    continue
                seen.add(key)
                priority = (
                    0 if id(writer) in selected_ids and id(reader) in selected_ids else 1,
                    writer.function_rank + reader.function_rank,
                    min(writer.coarse_rank or 999, reader.coarse_rank or 999),
                    symbol,
                )
                links.append((
                    priority,
                    f"{writer.function_id}:{writer.id}@L{writer.start} "
                    f"--writes {symbol}--> "
                    f"{reader.function_id}:{reader.id}@L{reader.start}",
                ))
    links.sort(key=lambda item: item[0])
    return "\n".join(text for _, text in links[:limit]) or "none"


def build_prompt(
    issue: str,
    functions: list[dict],
    candidates: list[object],
    output_size: int,
) -> str:
    allowed = ", ".join(str(function["function_id"]) for function in functions)
    evidence = function_evidence_lines(functions, candidates)
    return f"""You are performing FUNCTION-LEVEL fault localization.

The images provide statement-informed code evidence for the shortlisted
functions. Each image is a compact full-function rendering with blank lines,
docstrings, and pure comments omitted. `>` markers encode indentation depth.
Yellow rows are issue-relevant executable statements
selected using lexical evidence, Issue line anchors, local backward/forward
dependence slices, and statement roles. Non-highlighted lines remain ordinary
context and may still be important.

Rank FUNCTIONS, not statements. Use highlighted statements to verify which
function owns the faulty guard, state update, call argument, exception policy,
or return computation.

Apply this repair-responsibility test consistently to every candidate:
1. Reconstruct the incorrect value/state path from producer or missing update
   to the observed failure.
2. Prefer the earliest function that can correct that path with a local change.
3. Treat a traceback frame, public wrapper, renderer, or consumer as a symptom
   site when it only reads, forwards, displays, or crashes on already-bad state.
4. Prefer a symptom site only when its own missing guard or transformation is
   the behavior that should be repaired.
5. Use panel rank only as weak prior evidence; concrete code behavior wins.

Do not invent behavior absent from the displayed code. The statement score is
for selecting visual anchors, not a probability that its function is faulty.

Return exactly {output_size} distinct function IDs in descending likelihood as
JSON and nothing else:
{{"ranked_candidate_ids":["C01","C02"],
  "top1_basis":{{"candidate_id":"C01","statement_ids":["S001"],"reason":"..."}}}}

ISSUE:
{issue}

ALLOWED FUNCTION IDS: {allowed}

STATEMENT-LEVEL STATIC INDEX BY FUNCTION:
{evidence}
"""


def build_blind_visual_rerank_prompt(
    issue: str,
    anonymous_ids: list[str],
    output_size: int,
) -> str:
    """Build the rank-blind visual-only ablation prompt.

    The model receives the Issue and source images only.  In particular, this
    prompt intentionally excludes preliminary ranks, retrieval scores, function
    cards, source-derived discrepancy facts, and repair-responsibility rules.
    """
    allowed = ", ".join(anonymous_ids)
    return f"""Locate the faulty FUNCTION for the Issue below.

The attached images show anonymized candidate functions from the repository.
Each candidate appears exactly once. Candidate identifiers and image order do
not encode any previous ranking. Blank lines, docstrings, and pure comments are
omitted. Yellow marks Issue-related executable code; blue marks nearby control
or data context. <GAP> means unrelated source rows were omitted, so never infer
that behavior is absent merely because it is not displayed.

Use only the Issue and the displayed source code. Rank the candidate functions
by how directly their own code can cause the reported failure. Do not assume
that an earlier image position or a smaller candidate number is more likely.

Return exactly {output_size} distinct IDs as JSON and nothing else:
{{"ranked_candidate_ids":["F01","F02"],
  "top1_basis":{{"candidate_id":"F01","evidence_lines":["F01:L123"],"reason":"..."}}}}

ISSUE:
{issue}

ALLOWED ANONYMOUS IDS: {allowed}
"""


def build_blind_top1_verification_prompt(
    issue: str,
    anonymous_ids: list[str],
    incumbent_id: str,
    relations: list[dict] | None = None,
    require_graph_path: bool = False,
) -> str:
    """Ask for an anonymous, image-grounded keep-or-replace decision.

    The incumbent's anonymous ID is the only information carried over from
    the text ranking. Neither the remaining order nor any retrieval/static
    score, responsibility card, gate fact, or candidate label is exposed.
    """
    allowed = ", ".join(anonymous_ids)
    relations = relations or []
    graph_guidance = (
        """
The candidate graph below is extracted from the repository. CALLS and
OVERRIDES follow the arrow direction. WRITES_TO_READER connects a field writer
to a candidate reader. An edge describes structure, not fault probability.

REPLACE is allowed only when the challenger has BOTH:
1. an exact visible source line that directly supports the required change; and
2. a cited path in this candidate graph connecting it with the current choice.
List the path's relation IDs in `relation_ids`. If either part is missing, KEEP.

CANDIDATE GRAPH:
""" + dependency_relation_lines(relations) + "\n"
        if relations and require_graph_path else
        """
The candidate graph below is extracted from the repository. Use it to trace
caller/callee, override, and field-flow responsibility, but do not treat an
edge as a fault label. The graph is incomplete: absence of an edge is not a
reason to keep the current choice. A replacement still requires an exact
challenger source line. Cite relevant relation IDs when they support the
decision; `relation_ids` may be empty when the visible local operation alone
is decisive.

CANDIDATE GRAPH:
""" + dependency_relation_lines(relations) + "\n"
        if relations else
        "\nNo candidate-graph path is available, so KEEP the current text choice.\n"
    )
    decision_guidance = (
        f"KEEP {incumbent_id} unless one"
        if require_graph_path else
        f"Compare {incumbent_id} against every candidate. KEEP it when no"
    )
    return f"""Verify the current function-level fault location for the Issue below.

The attached images show all anonymized candidate functions. Each candidate
appears exactly once. Candidate identifiers and image order do not encode the
text ranking. The current text-based choice is {incumbent_id}; no other part of
the text ranking is shown.

Blank lines, docstrings, and pure comments are omitted. Yellow marks
Issue-related executable code; blue marks nearby control or data context.
<GAP> means unrelated source rows were omitted, so absence from an image is
not evidence that an operation is absent from the function.

Use only the Issue, displayed source code, and candidate graph. {decision_guidance}
other candidate contains a more direct source-level cause of the reported
failure; otherwise REPLACE it. A replacement must cite at least one exact challenger line as
Fxx:Lnnn and explain how that operation violates a concrete Issue requirement.
Do not replace the incumbent merely because another function has a more
descriptive name, is longer, or appears earlier in the images.

Return one JSON object and nothing else.
Keep example:
{{"decision":"keep","candidate_id":"{incumbent_id}",
  "issue_requirement":"...","evidence_lines":[],"relation_ids":[],"reason":"..."}}
Replace example:
{{"decision":"replace","candidate_id":"F01",
  "issue_requirement":"...","evidence_lines":["F01:L123"],
  "relation_ids":["R01"],"reason":"..."}}

{graph_guidance}

ISSUE:
{issue}

CURRENT TEXT CHOICE: {incumbent_id}
ALLOWED ANONYMOUS IDS: {allowed}
"""


def candidate_dependency_relations(
    functions: list[dict],
    bundle: object,
    repository: Path | None = None,
    limit: int = 30,
    include_call_bridges: bool = False,
) -> list[dict]:
    """Extract directed, label-free relations among candidate functions."""
    graph = bundle.repository_graph
    method_to_id = {
        int(item["method_index"]): str(item["function_id"])
        for item in functions
        if isinstance(item.get("method_index"), int)
    }
    method_short_name = {
        method_index: str(bundle.methods[method_index].qualname).rsplit(".", 1)[-1]
        for method_index in method_to_id
    }
    relations: set[tuple[str, str, str, str]] = set()
    for relation_type in ("calls", "overrides"):
        label = "CALLS" if relation_type == "calls" else "OVERRIDES"
        for source, target in graph.edges.get(relation_type, []):
            if source in method_to_id and target in method_to_id and source != target:
                relations.add((
                    label,
                    method_to_id[source],
                    method_to_id[target],
                    "",
                ))

    # Complete candidate-local calls that the repository graph misses because
    # the receiver type is unresolved.  Only a call name that maps to exactly
    # one shortlisted method is accepted; ambiguous names are deliberately
    # ignored rather than guessed.
    if repository is not None:
        existing_call_pairs = {
            (source, target)
            for kind, source, target, _detail in relations
            if kind == "CALLS"
        }
        candidate_by_name: dict[str, list[int]] = defaultdict(list)
        for method_index, short_name in method_short_name.items():
            candidate_by_name[short_name].append(method_index)
        for source_index in sorted(method_to_id):
            method = bundle.methods[source_index]
            try:
                tree, _source, _lines = statement.parse_source_tree(repository, method.file)
            except OSError:
                continue
            method_nodes = [
                node for node in ast.walk(tree)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and int(getattr(node, "lineno", -1)) == int(method.start)
            ]
            if not method_nodes:
                continue
            called_names: set[str] = set()
            for node in ast.walk(method_nodes[0]):
                if not isinstance(node, ast.Call):
                    continue
                if isinstance(node.func, ast.Attribute):
                    called_names.add(node.func.attr)
                elif isinstance(node.func, ast.Name):
                    called_names.add(node.func.id)
            for called_name in sorted(called_names):
                targets = candidate_by_name.get(called_name, [])
                if len(targets) != 1 or targets[0] == source_index:
                    continue
                source_id = method_to_id[source_index]
                target_id = method_to_id[targets[0]]
                if (source_id, target_id) in existing_call_pairs:
                    continue
                relations.add((
                    "CALLS_RESOLVED",
                    source_id,
                    target_id,
                    "",
                ))

    writers: dict[int, set[int]] = defaultdict(set)
    readers: dict[int, set[int]] = defaultdict(set)
    for source, target in graph.edges.get("writes_field", []):
        if source in method_to_id:
            writers[int(target)].add(int(source))
    for source, target in graph.edges.get("reads_field", []):
        if source in method_to_id:
            readers[int(target)].add(int(source))
    fields_by_pair: dict[tuple[int, int], set[str]] = defaultdict(set)
    for field_node in sorted(set(writers) & set(readers)):
        field_label = str(graph.node_labels[field_node]) if field_node < len(graph.node_labels) else "field"
        field_label = field_label.rsplit("::", 1)[-1]
        for writer in sorted(writers[field_node]):
            # Constructor initialization fans out to almost every instance
            # method and overwhelms the relation view without identifying a
            # runtime producer.  Keep runtime writes only.
            if method_short_name.get(writer) == "__init__":
                continue
            for reader in sorted(readers[field_node] - {writer}):
                fields_by_pair[(writer, reader)].add(field_label)
    for (writer, reader), field_labels in sorted(fields_by_pair.items()):
        compact_fields = sorted(field_labels)
        detail = ", ".join(compact_fields[:3])
        if len(compact_fields) > 3:
            detail += f", +{len(compact_fields) - 3}"
        relations.add((
            "WRITES_TO_READER",
            method_to_id[writer],
            method_to_id[reader],
            detail,
        ))

    # A direct Top10-only graph can look disconnected even when two candidates
    # are connected through one repository method.  Preserve one-intermediary
    # call paths as context; the intermediary is not itself a rankable item.
    if include_call_bridges:
        call_adjacency: dict[int, set[int]] = defaultdict(set)
        for source, target in graph.edges.get("calls", []):
            call_adjacency[int(source)].add(int(target))
        candidate_nodes = set(method_to_id)
        bridge_paths: list[tuple[str, str, str, str]] = []
        for source_node in sorted(candidate_nodes):
            for bridge in sorted(set(call_adjacency.get(source_node, ())) - candidate_nodes):
                for target_node in sorted(set(call_adjacency.get(bridge, ())) & candidate_nodes):
                    if target_node == source_node:
                        continue
                    bridge_label = (
                        str(graph.node_labels[bridge]).rsplit("::", 1)[-1]
                        if bridge < len(graph.node_labels) else "intermediate method"
                    )
                    bridge_paths.append((
                        "CALLS_VIA",
                        method_to_id[source_node],
                        method_to_id[target_node],
                        bridge_label,
                    ))
        for value in sorted(bridge_paths)[:10]:
            relations.add(value)

    ordered = sorted(relations, key=lambda item: (item[0], item[1], item[2], item[3]))
    result: list[dict] = []
    for position, (kind, source, target, detail) in enumerate(ordered[:max(1, limit)], 1):
        result.append({
            "relation_id": f"R{position:02d}",
            "type": kind,
            "source": source,
            "target": target,
            "detail": detail,
        })
    return result


def render_candidate_relation_overview(
    anonymous_ids: list[str],
    relations: list[dict],
    output: Path,
    patch_size: int = 28,
    candidate_labels: dict[str, str] | None = None,
) -> Path:
    """Render inter-function program relations as a compact visual graph."""
    output.mkdir(parents=True, exist_ok=True)
    rows = max(1, (len(relations) + 1) // 2)
    width = patch_size * 48
    # Reserve space for the two-row candidate index before the relation grid.
    # The previous one-column formula clipped the final row after switching the
    # relation layout to two columns.
    height = patch_size * max(20, 9 + rows * 2)
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title_font = statement.load_font(21, bold=True)
    font = statement.load_font(17, bold=True)
    small = statement.load_font(14)
    draw.text((22, 14), "Inter-function program relations", fill="#1f2933", font=title_font)
    draw.text((22, 48), "All Top10 candidates remain rankable; gray bridge names are context only.", fill="#5b6570", font=small)
    candidate_labels = candidate_labels or {}
    chip_width = (width - 66) // 5
    chip_height = 40
    chip_gap = 5
    for position, candidate_id in enumerate(anonymous_ids):
        row, column = divmod(position, 5)
        chip_x = 22 + column * (chip_width + chip_gap)
        chip_y = 78 + row * 48
        label = str(candidate_labels.get(candidate_id, ""))
        short_label = label.rsplit("::", 1)[-1].split("(", 1)[0]
        if len(short_label) > 25:
            short_label = "…" + short_label[-24:]
        draw.rounded_rectangle(
            (chip_x, chip_y, chip_x + chip_width, chip_y + chip_height),
            radius=7, fill="#eef4ff", outline="#4779bd", width=2,
        )
        draw.text((chip_x + 10, chip_y + 8), candidate_id, fill="#2f63a6", font=font)
        if short_label:
            draw.text((chip_x + 57, chip_y + 10), short_label, fill="#34495e", font=small)
    chip_rows = max(1, (len(anonymous_ids) + 4) // 5)
    y = 78 + chip_rows * 48 + 34
    draw.text((22, y - 26), "Observed directed relations", fill="#1f2933", font=font)
    colors = {
        "CALLS": "#3f77b5", "CALLS_RESOLVED": "#3f77b5",
        "CALLS_VIA": "#3f77b5",
        "OVERRIDES": "#8a55b6", "WRITES_TO_READER": "#3f8f5a",
    }
    captions = {
        "CALLS": "calls", "CALLS_RESOLVED": "resolved call",
        "CALLS_VIA": "calls via",
        "OVERRIDES": "overrides", "WRITES_TO_READER": "field flow",
    }
    if not relations:
        draw.text((22, y), "No direct or one-bridge relation among these candidates.", fill="#6b7280", font=font)
    for relation_index, relation in enumerate(relations):
        column_x = (relation_index % 2) * 660
        relation_y = y + (relation_index // 2) * 52
        kind = str(relation.get("type", "CALLS"))
        color = colors.get(kind, "#687386")
        source = str(relation.get("source", "?"))
        target = str(relation.get("target", "?"))
        detail = str(relation.get("detail", ""))
        draw.rounded_rectangle((column_x + 30, relation_y, column_x + 130, relation_y + 38), radius=7, fill="#f8fbff", outline=color, width=2)
        draw.text((column_x + 55, relation_y + 7), source, fill=color, font=font)
        draw.line((column_x + 132, relation_y + 19, column_x + 490, relation_y + 19), fill=color, width=3)
        draw.polygon([(column_x + 490, relation_y + 19), (column_x + 480, relation_y + 13), (column_x + 480, relation_y + 25)], fill=color)
        label = captions.get(kind, kind.lower())
        if detail:
            compact_detail = detail if len(detail) <= 34 else detail[:31] + "…"
            label += f"  {compact_detail}"
        draw.text((column_x + 155, relation_y - 2), label, fill=color, font=small)
        draw.rounded_rectangle((column_x + 500, relation_y, column_x + 600, relation_y + 38), radius=7, fill="#f8fbff", outline=color, width=2)
        draw.text((column_x + 525, relation_y + 7), target, fill=color, font=font)
        draw.text((column_x + 630, relation_y + 7), str(relation.get("relation_id", "")), fill="#6b7280", font=small)
    y += rows * 52
    used_height = patch_size * max(1, (y + 18 + patch_size - 1) // patch_size)
    if used_height < height:
        image = image.crop((0, 0, width, used_height))
    path = output / "candidate_relation_overview.png"
    image.save(path, format="PNG", optimize=True)
    return path


def render_candidate_relation_topology(
    anonymous_ids: list[str],
    relations: list[dict],
    output: Path,
    candidate_labels: dict[str, str] | None = None,
) -> Path:
    """Render the Top10 relations as a left-to-right node-edge topology."""
    dot_executable = shutil.which("dot")
    if not dot_executable:
        raise RuntimeError(
            "Graphviz `dot` is required for the text-aligned relation topology"
        )
    output.mkdir(parents=True, exist_ok=True)
    candidate_labels = candidate_labels or {}

    def dot_escape(value: str) -> str:
        return value.replace("\\", "\\\\").replace('"', '\\"')

    def short_function_label(value: str) -> str:
        short = value.rsplit("::", 1)[-1].split("(", 1)[0]
        if len(short) > 40:
            short = "…" + short[-39:]
        wrapped = textwrap.wrap(
            short, width=25, break_long_words=True, break_on_hyphens=False
        ) or [short]
        return "\\n".join(wrapped[:3])

    captions = {
        "CALLS": "CALLS",
        "CALLS_RESOLVED": "RESOLVED CALL",
        "CALLS_VIA": "CALLS VIA",
        "OVERRIDES": "OVERRIDES",
        "WRITES_TO_READER": "FIELD FLOW",
    }
    lines = [
        "digraph CandidateRelations {",
        '  graph [rankdir=LR, bgcolor="white", pad="0.30", nodesep="0.55", '
        'ranksep="0.85", splines=polyline, outputorder=edgesfirst, dpi=96];',
        '  node [shape=box, style="rounded,filled", fillcolor="#fbfbfc", '
        'color="#d5d9df", penwidth=1.2, fontname="Arial", fontsize=15, '
        'fontcolor="#252a31", margin="0.20,0.13"];',
        '  edge [color="#5f6670", penwidth=1.15, arrowsize=0.78, '
        'fontname="Arial", fontsize=12, fontcolor="#343a42"];',
    ]
    for candidate_id in anonymous_ids:
        label = short_function_label(str(candidate_labels.get(candidate_id, "")))
        label_parts = [candidate_id, *label.split("\\n")] if label else [candidate_id]
        rendered = "\\n".join(dot_escape(part) for part in label_parts)
        lines.append(f'  "{dot_escape(candidate_id)}" [label="{rendered}"];')
    for relation in relations:
        source = dot_escape(str(relation.get("source", "?")))
        target = dot_escape(str(relation.get("target", "?")))
        relation_id = str(relation.get("relation_id", ""))
        kind = str(relation.get("type", "CALLS"))
        caption = captions.get(kind, kind.replace("_", " "))
        edge_label = dot_escape(f"{relation_id} {caption}".strip())
        lines.append(f'  "{source}" -> "{target}" [label="{edge_label}"];')
    lines.append("}")

    path = output / "candidate_relation_topology.png"
    process = subprocess.run(
        [dot_executable, "-Tpng", "-o", str(path)],
        input="\n".join(lines),
        text=True,
        capture_output=True,
        check=False,
    )
    if process.returncode != 0 or not path.exists():
        raise RuntimeError(
            "Graphviz relation topology failed: "
            + (process.stderr.strip() or f"exit code {process.returncode}")
        )
    return path


def dependency_relation_lines(relations: list[dict]) -> str:
    lines: list[str] = []
    for relation in relations:
        detail = f" [{relation['detail']}]" if relation.get("detail") else ""
        lines.append(
            f"{relation['relation_id']}: {relation['source']} "
            f"--{relation['type']}--> {relation['target']}{detail}"
        )
    return "\n".join(lines) or "none"


def build_graph_constraint_prompt(
    issue: str,
    anonymous_ids: list[str],
    relations: list[dict],
) -> str:
    """Build an independent visual prompt that returns a partial order."""
    allowed = ", ".join(anonymous_ids)
    return f"""Inspect the candidate functions for the Issue below.

The images show every candidate exactly once using anonymous IDs. Candidate
IDs and image order do not encode the text ranking. Blank lines, docstrings,
and pure comments are omitted. Yellow marks Issue-related executable code;
blue marks nearby control or data context. <GAP> means omitted source and is
never evidence that an operation is absent.

The static dependency edges below were extracted from the repository. They
describe program structure, not fault labels. CALLS and OVERRIDES follow their
arrow direction. WRITES_TO_READER points from a function that writes a field
to another candidate that reads the same field.

Identify only candidate pairs for which the displayed code supports a concrete
local repair in one candidate. A relation edge supplies execution context but
never creates priority by itself: callers do not automatically outrank callees,
writers do not automatically outrank readers, and base methods do not
automatically outrank overrides. Prefer the candidate whose OWN visible
operation, condition, argument, transformation, assignment, or complete
signature can be changed locally to satisfy the Issue while preserving the
other candidate's contract.

A plain call line cannot prove that the caller lacks a guard. Promote a caller
over its callee only when the displayed call contains the concrete wrong
argument or option. A downstream exception, renderer, getter, or consumer is
not faulty merely because it exposes the failure. Equally, do not move blame
upstream when a specialized callee's own transformation is what mishandles its
documented input. Never infer a missing operation from <GAP>; absence evidence
is permitted only in a complete displayed function signature.

Do not produce a complete ranking. It is valid to return no constraints. Every
constraint must cite at least one exact source line from BOTH candidates and
one or more Rxx edges that form a path between them. `required_change` must
state the concrete local edit needed in the preferred candidate. If no such
edit is supported by visible code, return no constraint.

Return JSON only:
{{"constraints":[
  {{"prefer":"F03","over":"F08",
    "evidence_lines":["F03:L120","F08:L843"],
    "relation_ids":["R02"],"required_change":"...","reason":"..."}}
]}}

ISSUE:
{issue}

ALLOWED ANONYMOUS IDS: {allowed}

STATIC DEPENDENCY EDGES:
{dependency_relation_lines(relations)}
"""


def anonymous_global_cards(
    base_prompt: str,
    anonymous_to_real: dict[str, str],
    include_candidate_rank: bool = True,
) -> str:
    """Select Top10 static cards and align them with anonymous image IDs.

    The previous model rerank is hidden inside the cards.  The coarse static
    candidate rank remains an explicit prior rather than being disguised as a
    code-graph fact.
    """
    real_to_anonymous = {
        real_id: anonymous_id for anonymous_id, real_id in anonymous_to_real.items()
    }
    cards: dict[str, str] = {}
    for line in base_prompt.splitlines():
        match = re.match(r"^(C\d+)\|(.*)$", line)
        if not match or match.group(1) not in real_to_anonymous:
            continue
        anonymous_id = real_to_anonymous[match.group(1)]
        value = f"{anonymous_id}|{match.group(2)}"
        # Preliminary retrieval ranks and the previous shortlist order are
        # intentionally hidden. Local behavior is supplied by the images.
        value = re.sub(r"\|prior=.*?(?=\|behavior=|\|within_shortlist=|$)", "", value)
        value = re.sub(r"\s*\|\s*agree=[^|]*", "", value)
        value = re.sub(r"\|behavior=.*?(?=\|within_shortlist=|$)", "", value)
        value = re.sub(r"\|within_shortlist=.*$", "", value)
        value = re.sub(r"\|strong_discrepancy=.*?(?=\|exceptions=|\|local_calls=|$)", "", value)
        if not include_candidate_rank:
            value = re.sub(r"\|candidate_rank=[^|]*", "", value)
        cards[anonymous_id] = value.rstrip(" |")
    return "\n".join(cards[value] for value in sorted(cards))


def anonymous_complete_responsibility_cards(
    base_prompt: str,
    anonymous_to_real: dict[str, str],
) -> str:
    """Return the complete Top10 card lines with anonymous candidate IDs."""
    real_to_anonymous = {
        real_id: anonymous_id for anonymous_id, real_id in anonymous_to_real.items()
    }
    cards: dict[str, str] = {}
    for line in base_prompt.splitlines():
        match = re.match(r"^(C\d+)\|(.*)$", line)
        if not match or match.group(1) not in real_to_anonymous:
            continue
        anonymous_id = real_to_anonymous[match.group(1)]
        cards[anonymous_id] = f"{anonymous_id}|{match.group(2)}"
    missing = sorted(set(anonymous_to_real) - set(cards))
    if missing:
        raise ValueError(f"missing complete responsibility cards for: {missing}")
    return "\n".join(cards[value] for value in sorted(cards))


def build_joint_multimodal_prompt(
    issue: str,
    base_prompt: str,
    anonymous_to_real: dict[str, str],
    relations: list[dict],
    output_size: int,
) -> str:
    """Combine global text facts and local visual source in one final rerank."""
    allowed = sorted(anonymous_to_real)
    return f"""Perform the final FUNCTION-level reranking for the Issue below.

Every candidate has two complementary representations:
1. GLOBAL STATIC CARD: function signature, structural role, symbols, exceptions,
   calls, callers, and field reads/writes extracted from the repository.
2. LOCAL CODE IMAGE: the candidate's complete signature and Issue-relevant
   executable code with exact line numbers and nearby control/data context.

Candidate IDs, card order, and image order do not encode the preliminary text
ranking. Yellow image rows are Issue-related operations; blue rows are nearby
context. <GAP> means unrelated source was omitted and cannot prove absence.
The listed dependency edges are program structure, not fault labels.

Use cards to determine system responsibility and images to verify concrete
implementation. Do not prefer a caller, callee, writer, reader, override, or
exception site merely because of that role. Prefer the function whose own
visible code admits the smallest concrete change that satisfies the Issue.
A plain call line cannot prove a missing caller guard, and a visible exception
does not by itself prove that its function caused the invalid state.

Return exactly {output_size} distinct IDs in descending repair likelihood.
The Top1 basis must cite exact image lines and state a concrete local change.
Return JSON only:
{{"ranked_candidate_ids":["F01","F02"],
  "top1_basis":{{"candidate_id":"F01",
    "evidence_lines":["F01:L123"],"required_change":"...","reason":"..."}}}}

ISSUE:
{issue}

ALLOWED ANONYMOUS IDS: {', '.join(allowed)}

GLOBAL STATIC CARDS:
{anonymous_global_cards(base_prompt, anonymous_to_real)}

CANDIDATE DEPENDENCY EDGES:
{dependency_relation_lines(relations)}
"""


def build_text_aligned_joint_prompt(
    issue: str,
    base_prompt: str,
    anonymous_to_real: dict[str, str],
    preliminary_order: list[str],
    relations: list[dict],
    output_size: int,
    text_top1_reason: str,
    comparative_v2: bool = False,
    autonomous_v3: bool = False,
    omit_relations: bool = False,
    include_full_cards: bool = False,
    legacy_decision_reason: bool = False,
    codegraph_prompt_variant: str = "baseline",
    omit_code_images: bool = False,
) -> str:
    """Refine the current text ranking with source context for the same Top10."""
    allowed = sorted(anonymous_to_real)
    incumbent = preliminary_order[0]
    if omit_code_images or omit_relations:
        return build_single_input_review_prompt(
            issue, base_prompt, anonymous_to_real, preliminary_order,
            relations, output_size, text_top1_reason,
            omit_code_images=omit_code_images, include_full_cards=include_full_cards,
        )
    relation_wording = "" if omit_relations else (
        "A separate relation-topology image shows directed calls, overrides, "
        "and field flow among the ten candidates. These are structural facts "
        "rather than fault labels. If a relation affects the ranking, refer to "
        "its visible R-number in the explanation."
        if relations else
        "No inter-function relation overview is supplied; do not invent one."
    )
    full_card_guidance = "" if not include_full_cards else (
        "The complete responsibility cards for all ten candidates are also "
        "included below. They preserve the text stage's repository-derived "
        "signature, role, operation, call/read-write, behavior, rank, and "
        "within-shortlist fields. Treat these cards as candidate-wide context, "
        "not as fault labels; use the displayed source to verify any decisive "
        "implementation claim.\n\n"
    )
    full_card_section = "" if not include_full_cards else (
        "\nCOMPLETE RESPONSIBILITY CARDS:\n"
        + anonymous_complete_responsibility_cards(base_prompt, anonymous_to_real)
        + "\n"
    )
    variant_guidance = {
        "baseline": "",
        "causal-owner": """\nADDITIONAL CAUSAL-OWNER CHECK:\nFor the current text Top1 and its two strongest challengers, compare three things\nbefore deciding the order: (1) the exact Issue symptom, (2) the candidate's\nrole in the directed execution/data path, and (3) the displayed statement that\nwould have to change. Distinguish the function that establishes the incorrect\nvalue, state, or condition from a function that only transforms, forwards,\nrenders, reports, or consumes it. This is a comparison aid, not a fixed rule:\na helper or downstream function may still be Top1 when its own line is the\ndirect defect mechanism. Move a candidate only when its source line together\nwith the visible directed path makes the required patch more direct than the\nincumbent. If the evidence is tied, keep the preliminary relative order.\n""",
        "counterfactual-patch": """\nADDITIONAL COUNTERFACTUAL PATCH TEST:\nFor each of the current Top3 candidates, ask internally: If only this function\nwere changed, using the smallest concrete edit supported by the displayed\nlines, would the reported behavior be fixed? Classify the answer as yes, no, or\nuncertain, and prefer a candidate with a direct yes over no or uncertain. A\ncaller, callee, helper, wrapper, or renderer can still be the answer when its\nown code contains the required edit; do not reject it based on its role. When\nseveral candidates pass the test, prefer the one that does not require changing\nanother candidate and use the preliminary order as the tie-breaker. Never treat\n<GAP> or an omitted statement as evidence that an operation is absent.\n""",
        "trace-and-compare": """\nADDITIONAL DIRECTED-TRACE CHECK:\nTreat the Issue as a control/data-flow trace. Starting from the reported\nsymptom, use the visible arrows to trace backwards through the candidates and\nidentify where the problematic value, state, condition, or transformation is\nfirst established; then trace forwards to the observed effect. Compare this\ntrace for the current Top1 and its two strongest challengers. Use graph edges\nto establish reachability and order, but use exact source lines to decide which\noperation is actually wrong. Do not promote a candidate solely because it is\nnear the symptom or has a name match; do not demote it solely because it is a\nhelper or downstream function. If the graph does not distinguish the options,\nuse the source evidence and preliminary order.\n""",
    }.get(codegraph_prompt_variant, "")
    if codegraph_prompt_variant == "edge-list" and relations:
        variant_guidance += (
            "\nREADABLE EDGE LIST (the same edges drawn in the relation image):\n"
            + dependency_relation_lines(relations)
            + "\nUse the arrows in this list and in the image only to connect source "
            "operations; an edge without a matching source operation is not a "
            "reason to change the ranking.\n"
        )
    if autonomous_v3:
        if legacy_decision_reason:
            if codegraph_prompt_variant == "focused-comparison":
                adjustment_policy = f"""Independently re-evaluate the {output_size} candidates using the combined
evidence. Use the text order as a starting hypothesis, but do not preserve its
Top1 without checking the displayed implementation. First compare the current
Top1 with its two strongest challengers. For each of these three candidates,
identify the Issue-specific behavior, the exact displayed operation that could
explain it, and the visible directed relations that connect it to the symptom.
Choose the candidate whose own code explains the reported behavior with the
fewest unsupported assumptions and the most direct local change. A helper,
caller, callee, wrapper, or downstream function is valid when its displayed
line is the actual Issue mechanism; no role is an automatic promotion or
demotion. Use the arrows to check reachability and order, not as fault labels.
After choosing among the leading three, retain the preliminary order for the
remaining candidates unless their displayed code gives a clear stronger case."""
            elif codegraph_prompt_variant == "evidence-checklist":
                adjustment_policy = f"""Independently re-evaluate the {output_size} candidates using the combined
evidence. Treat the preliminary order as a hypothesis. For the current Top1
and the next two candidates, apply this same three-question check: (1) does the
displayed line implement the exact Issue behavior, (2) would changing only
this function change the observed behavior along the actual call/override
path, and (3) is the conclusion supported by a visible source line and, when
available, a directed relation? Choose the candidate with the clearest direct
answers, not the one with the most conspicuous local code. A caller, callee,
helper, wrapper, base class, subclass, or renderer can be correct when its own
implementation is the defective mechanism; its role alone never promotes or
demotes it. Use the graph to check reachability and dispatch, not as a fault
label. Keep the preliminary order for the remaining candidates unless their
source gives a clear stronger case."""
            elif codegraph_prompt_variant == "patch-obligation":
                adjustment_policy = f"""Independently re-evaluate the {output_size} candidates using the combined
evidence. First reduce the Issue to one concrete patch obligation: the exact
behavior, value, state, condition, argument, or transformation that must
change. Then compare the current Top1 with its two strongest challengers by
asking for each one: does its displayed code implement that obligation, would
editing only this function affect the reported behavior, and do the visible
directed edges place it on the relevant path? Rank the candidate with the most
direct answers. A helper, caller, callee, wrapper, base class, subclass, or
renderer can be the correct owner; role and text rank are only tie-breakers,
never automatic evidence. Keep the preliminary order for the remaining
candidates unless their source provides a clearly stronger patch obligation."""
            elif codegraph_prompt_variant == "selective-graph":
                adjustment_policy = f"""Independently audit the current text ranking, but treat it as a strong
starting prior. Compare the current Top1 with its two strongest challengers
using the same three positive tests for each candidate: (1) an exact displayed
operation matches the Issue behavior, (2) changing only this function could
change that behavior, and (3) the directed graph places the function on the
relevant execution or data path. Move a challenger above the incumbent only
when it has clearly stronger positive evidence (at least two tests, including a
source-line match) or when the incumbent is contradicted by its displayed
implementation. A caller, callee, helper, wrapper, base class, subclass, or
renderer may win when its own line is the direct mechanism; role alone is never
positive evidence. If the evidence is tied, incomplete, or based only on graph
proximity, keep the preliminary order. Preserve the preliminary order for
candidates outside this leading comparison unless their source gives a clear,
independent reason to move them."""
            elif codegraph_prompt_variant == "graph-first":
                adjustment_policy = f"""Re-rank the {output_size} candidates from the combined source and graph
evidence. Use the preliminary text order as a useful hypothesis, not as a
constraint. First trace the Issue symptom to the exact operation that creates,
changes, or fails to handle the relevant value or state. Then use the directed
edges to connect that operation to the observed caller, consumer, or failure
surface. Compare the current Top1 with the strongest alternatives and move a
candidate when its source line plus directed path gives a more direct and
testable repair explanation. A caller, callee, helper, wrapper, base class,
subclass, or renderer can be the best candidate when its own implementation is
the mechanism that must change; do not apply role-based promotion or demotion.
Do not use edge count, centrality, visual prominence, or a name match alone.
After resolving the leading candidates, use the same evidence for the rest and
use the preliminary relative order only when the evidence is genuinely tied."""
            elif codegraph_prompt_variant == "concise-rubric":
                adjustment_policy = f"""Audit the text order with the source images and the directed relation graph.
Use the text order as the starting hypothesis. For the current Top1 and its two
strongest challengers, compare three evidence items for each candidate:
 A. Does an exact displayed operation implement the Issue behavior?
 B. Do the directed calls, overrides, or field-flow arrows connect it to the
    relevant execution/data path?
 C. Could a local edit in this function plausibly fix the behavior?
Move a challenger above the current Top1 only when it is clearly stronger on
the combined evidence, with a direct source-line match plus at least one of B
or C. A function's role (caller, callee, helper, wrapper, base, subclass, or
renderer) is not a score by itself. If no challenger wins this comparison,
keep the text Top1. For the remaining candidates, preserve their text order
unless the same evidence gives a clear reason to change it."""
            elif codegraph_prompt_variant == "contract-path":
                adjustment_policy = f"""Re-evaluate the {output_size} candidates by tracing the Issue's public
behavior through the visible implementation and directed graph. Start with the
current text Top1 and its two strongest alternatives. Identify the API or
entrypoint named by the Issue, follow the arrows through calls, overrides, and
field flow, and locate the first operation where the observed behavior can
diverge from the expected behavior. Prefer that candidate when its displayed
source contains the wrong operation, argument, state update, or missing
handling. If a caller passes the wrong value to an otherwise-correct callee,
prefer the caller; if the callee transforms the value incorrectly, prefer the
callee; if a function only exposes or renders an already-invalid state, do not
choose it without a source-level defect. Use the graph to establish this path,
not to reward centrality or edge count. Change the text order only when the
source and path provide a clearer mechanism than the incumbent; otherwise keep
the incumbent and use the text order as the tie-breaker for the remainder."""
            elif codegraph_prompt_variant == "contract-path-v2":
                adjustment_policy = f"""Audit the {output_size} candidates along the Issue-to-code path, using the
text ranking as a prior. Compare the current Top1 with its two strongest
challengers and identify the exact operation that violates the expected
behavior. Use directed calls, overrides, and field-flow arrows to connect the
operation to the reported entrypoint and effect. Prefer a challenger only when
its displayed line is an explicit mismatch (wrong condition, argument,
transformation, state write, return, or missing handling) and the graph places
that line on the relevant path. A caller may replace a callee only when its
own displayed call supplies the wrong argument or option; a callee may replace
a caller when its own transformation is explicitly wrong. Do not infer a bug
from a generic call, a widget/adapter assignment, graph proximity, or a role
label. If the current Top1 directly implements the Issue behavior and no
challenger shows a stronger explicit mismatch, retain it. Preserve the text
order for the remaining candidates unless the same source-plus-path evidence
clearly justifies a change."""
            else:
                adjustment_policy = f"""Independently re-evaluate all {output_size} candidates using the combined
evidence. The preliminary text order is context, not the default answer and
not a reason to preserve any position. Use the complete responsibility cards
to determine system responsibility and the source-context images to verify the
concrete implementation. Prefer the function whose own visible code admits the
smallest concrete change that satisfies the Issue.

Do not prefer a caller, callee, writer, reader, override, wrapper, generic
helper, traceback frame, exception site, downstream consumer, or visually
salient candidate merely because of that role. A plain call line cannot prove
a missing caller guard, and a visible exception does not by itself prove that
its function caused the invalid state."""
            rationale_policy = """Treat the recorded rationale as context rather than a required conclusion.
The final Top1 basis must cite exact displayed source lines, state the concrete
local edit needed in `required_change`, and explain why that edit satisfies the
Issue. Do not merely explain whether the preliminary Top1 was kept or moved."""
            basis_example = f'''{{"ranked_candidate_ids":["F03","F01"],
  "top1_basis":{{"candidate_id":"F03",
    "evidence_lines":["F03:L120"],"required_change":"...","reason":"..."}}}}'''
        else:
            adjustment_policy = """Start from the preliminary text order and make whatever ranking adjustments
you judge warranted by the displayed code. You may leave the order unchanged,
adjust one position, or adjust several positions. A change is not required,
and the preliminary order is not immutable. Use your judgment to combine the
text evidence with the code evidence rather than following a fixed
adjustment rule.

When considering an adjustment, do not promote a function merely because it
is a caller, callee, wrapper, generic helper, traceback frame, exception site,
downstream consumer, or visually salient candidate. Prefer the function whose
own displayed implementation most directly contains the incorrect condition,
state update, argument, transformation, return, or missing handling that the
Issue requires changing. If the displayed code does not add meaningful
evidence between candidates, the preliminary order remains a reasonable
ordering."""
            rationale_policy = """Treat the rationale as useful context, not as a required conclusion. Base the
final Top1 explanation on exact displayed source lines and explain how the code
evidence supports keeping or adjusting the leading candidate."""
            basis_example = f'''{{"ranked_candidate_ids":["F03","F01"],
  "top1_basis":{{"candidate_id":"F03",
    "evidence_lines":["F03:L120"],"reason":"..."}}}}'''
        return f"""Review the current text-stage FUNCTION ranking for the Issue below.

The preliminary order was produced from the Issue and compact
function-responsibility evidence. The attached source-context code images add
implementation evidence for the same {output_size} shortlisted functions.

{full_card_guidance}{adjustment_policy}
{variant_guidance}

Each candidate's source appears exactly once across the attached source-context images.
Yellow lines are Issue-related anchors; blue lines are nearby control/data
context. <GAP> means unrelated source was omitted, so omitted behavior is
unknown rather than absent. Candidate IDs and image order are anonymized and
must not be treated as ranking signals. {relation_wording}

The current text Top1 is {incumbent}. Its recorded text-stage rationale is:
{text_top1_reason or '[No text-stage Top1 rationale was recorded.]'}

{rationale_policy}

For machine-readable output, return the resulting complete order containing
all {output_size} distinct IDs exactly once. This output format does not mean
that every candidate must be reranked or moved. Return JSON only:
{basis_example}

ISSUE:
{issue}

ALLOWED ANONYMOUS IDS:
{', '.join(allowed)}

PRELIMINARY TEXT ORDER:
{', '.join(preliminary_order)}
{full_card_section}
"""
    ranking_policy = (
        f"""Review every candidate and return all {output_size} IDs exactly once.
Evaluate the visible implementations before using the preliminary order. The
order and its Top1 rationale are useful hypotheses, but they are not the
default answer and are not implementation evidence. Use the preliminary order
only as a weak tie-breaker after comparing the source evidence.

For Top1, explicitly compare the recorded text Top1 with the strongest
alternative candidate. Promote the alternative when its displayed lines give
a more direct Issue-specific causal mechanism or patch obligation. The
alternative does not have to prove that every statement in the recorded
rationale is false: a rationale can be plausible yet identify a downstream,
generic, or less direct repair site. Conversely, retain the text Top1 when the
alternatives show only proximity, calls, generic responsibility, or a failure
surface rather than a more specific defect mechanism.

Rank the remaining candidates by the same source-grounded comparison. If the
displayed evidence genuinely leaves two candidates tied, use their preliminary
relative order as the tie-breaker."""
        if comparative_v2 else
        f"""Review every candidate and return all {output_size} IDs exactly once. A complete
ranking is required, but it does not imply that positions must change or that
the preliminary order must be preserved. Use the preliminary order as genuine
prior evidence. Change relative positions when exact displayed source lines
show that another function more directly owns the incorrect condition, state
update, argument, transformation, return, or missing handling that a correct
patch must address. Where the source does not distinguish candidates, retain
their preliminary relative order."""
    )
    rationale_policy = (
        "Treat this as one unverified proposal. In the final Top1 explanation, "
        "cite exact displayed lines and state why the selected function is a "
        "more direct patch owner than the recorded text Top1, or why no "
        "alternative has stronger implementation evidence."
        if comparative_v2 else
        "Use that rationale as a concrete hypothesis to check against the "
        "images, not as an unquestionable answer. The final Top1 explanation "
        "must cite exact displayed source lines and explain how they support "
        "the chosen function relative to the recorded text-stage rationale."
    )
    return f"""Refine the text-stage FUNCTION ranking for the Issue below.

The preliminary order was produced by the current text reranker from the Issue
and compact function-responsibility evidence. The source-context images show
the implementations of the same {output_size} shortlisted functions. Reconcile
these two evidence layers and return one complete final ranking.

{ranking_policy}

Do not promote a function merely because it is a caller, callee, wrapper,
generic helper, traceback frame, exception site, downstream consumer, or a
visually salient candidate. Conversely, do not protect the preliminary Top1
when its recorded rationale conflicts with the displayed implementation. Judge
all candidates by the same question: whose own implementation contains the
Issue-relevant behavior that must change for the minimal correct patch?

Each candidate's source appears exactly once across the attached source-context images.
Yellow lines are Issue-related anchors; blue lines are nearby control/data
context. <GAP> means unrelated source was omitted, so omitted behavior is
unknown rather than absent. Candidate IDs and image order are anonymized and
must not be treated as ranking signals. {relation_wording}

The current text Top1 is {incumbent}. Its recorded text-stage rationale is:
{text_top1_reason or '[No text-stage Top1 rationale was recorded.]'}

{rationale_policy}

Return exactly {output_size} distinct IDs and JSON only:
{{"ranked_candidate_ids":["F03","F01"],
  "top1_basis":{{"candidate_id":"F03",
    "evidence_lines":["F03:L120"],"reason":"..."}}}}

ISSUE:
{issue}

ALLOWED ANONYMOUS IDS:
{', '.join(allowed)}

PRELIMINARY TEXT ORDER:
{', '.join(preliminary_order)}
"""


def build_fusion_top10_joint_prompt(
    issue: str,
    base_prompt: str,
    anonymous_to_real: dict[str, str],
    preliminary_order: list[str],
    relations: list[dict],
    output_size: int,
    include_full_cards: bool = False,
    codegraph_prompt_variant: str = "baseline",
) -> str:
    """Review fusion Top-10 candidates without using text-reranker output.

    This prompt is intentionally separate from ``build_text_aligned_joint_prompt``:
    it must not describe the preliminary order as model-reranked or expose a
    text-stage rationale that does not exist in this ablation.
    """
    allowed = sorted(anonymous_to_real)
    incumbent = preliminary_order[0]
    relation_wording = (
        "A separate relation-topology image shows directed calls, overrides, "
        "and field flow among the ten candidates. Use these arrows to establish "
        "execution and data paths, not as fault labels."
        if relations else
        "No inter-function relation overview is available; do not invent edges."
    )
    full_card_guidance = "" if not include_full_cards else (
        "Complete function details for all ten candidates are included below. "
        "They contain repository-derived signatures, operations, behavior, "
        "relations, and fusion ranks. Treat them as context rather than fault "
        "labels, and verify decisive claims against the displayed source.\n\n"
    )
    full_card_section = "" if not include_full_cards else (
        "\nCOMPLETE FUNCTION DETAILS:\n"
        + anonymous_complete_responsibility_cards(base_prompt, anonymous_to_real)
        + "\n"
    )
    if codegraph_prompt_variant == "contract-path":
        review_policy = f"""Re-evaluate all {output_size} candidates by tracing the Issue's public
behavior through the visible implementation and directed graph. Start with the
fusion-stage Top1 and its two strongest alternatives. Identify the API or
entrypoint named by the Issue, follow calls, overrides, and field flow, and
locate the first operation where observed behavior can diverge from expected
behavior. Prefer the candidate whose displayed source contains the wrong
operation, argument, state update, transformation, return, or missing handling.
Use the fusion order only as a tie-breaker when source and path evidence do not
distinguish the candidates."""
    else:
        review_policy = f"""Independently compare all {output_size} candidates using their displayed
source, function details, and directed relations. Prefer the function whose own
implementation contains the most direct Issue-specific patch obligation. Use
the fusion order only as a tie-breaker when the evidence is genuinely tied."""
    return f"""Review the FUNCTION candidates selected by semantic--structural fusion.

The preliminary Top-10 below is the direct semantic--structural fusion order.
It is supplied as a ranking prior and has no accompanying repair rationale.
The attached source-context images and relation topology provide the evidence
for this final review.

{full_card_guidance}{review_policy}

Each candidate's source appears exactly once across the source-context images.
Yellow lines are Issue-related anchors; blue lines are nearby control/data
context. <GAP> means unrelated source was omitted, so omitted behavior is
unknown rather than absent. Candidate IDs and image order are anonymized and
must not be treated as ranking signals. {relation_wording}

The current fusion-stage Top1 is {incumbent}. It is an unverified retrieval
prior, not a model-generated repair explanation.

Return the complete order containing all {output_size} distinct IDs exactly
once. For Top1, cite exact displayed source lines and state the smallest
concrete required change. Return JSON only:
{{"ranked_candidate_ids":["F03","F01"],
  "top1_basis":{{"candidate_id":"F03","evidence_lines":["F03:L120"],
  "required_change":"...","reason":"..."}}}}

ISSUE:
{issue}

ALLOWED ANONYMOUS IDS:
{', '.join(allowed)}

PRELIMINARY FUSION ORDER:
{', '.join(preliminary_order)}
{full_card_section}
"""


def build_single_input_review_prompt(
    issue, base_prompt, anonymous_to_real, preliminary_order, relations,
    output_size, text_top1_reason, *, omit_code_images, include_full_cards,
):
    """Contract-path review with instructions restricted to the available input."""
    if omit_code_images:
        evidence_description = (
            "The candidate function details below provide textual implementation evidence. "
            + ("The attached relation-topology image shows directed calls, overrides, "
               "and field flow among the candidates. Refer to visible R-numbers when "
               "a relation supports your explanation."
               if relations else "There are no statically resolved relations among these candidates; no relation image is attached.")
        )
        trace_instruction = (
            "Identify the API or entrypoint named by the Issue, follow the available "
            "calls, overrides, and field-flow arrows, and use the function details to "
            "locate the first operation where observed behavior can diverge from expected behavior. "
            "Prefer that candidate when its supplied details support a wrong operation, "
            "argument, state update, or missing handling."
        )
        policy = (
            "Use the graph to establish this path, not to reward centrality or edge count. "
            "Change the text order only when the supplied details and path provide a clearer "
            "mechanism than the incumbent; otherwise keep the incumbent and use the text "
            "order as the tie-breaker for the remainder."
        )
        citation = (
            "Explain the concrete change using the supplied function details and available "
            "relations. Do not invent source-line numbers or implementation statements. "
            "Leave evidence_lines empty when no source-line evidence is supplied."
        )
        visual_guidance = "Candidate IDs and graph layout must not be treated as ranking signals."
        lines_example = "[]"
    else:
        evidence_description = (
            "The attached source-code images add implementation evidence for the same "
            "shortlisted functions. The candidate function details are included below."
        )
        trace_instruction = (
            "Identify the API or entrypoint named by the Issue and compare the displayed "
            "implementations to locate an operation where observed behavior can diverge "
            "from expected behavior. Prefer that candidate when its displayed source "
            "contains the wrong operation, argument, state update, or missing handling."
        )
        policy = (
            "Change the text order only when the displayed source and supplied function "
            "details provide a clearer mechanism than the incumbent; otherwise keep the "
            "incumbent and use the text order as the tie-breaker for the remainder."
        )
        citation = "Cite exact displayed source lines and explain the concrete change they support."
        visual_guidance = (
            "Yellow lines are Issue-related anchors; blue lines are nearby control/data "
            "context. <GAP> means unrelated source was omitted, so omitted behavior is "
            "unknown rather than absent. Candidate IDs and image order must not be "
            "treated as ranking signals."
        )
        lines_example = '["F03:L120"]'
    cards = anonymous_complete_responsibility_cards(base_prompt, anonymous_to_real) if include_full_cards else ""
    return f"""Review the current text-stage FUNCTION ranking for the Issue below.

The preliminary order was produced from the Issue and compact function evidence.
{evidence_description}

Re-evaluate the {output_size} candidates by tracing the Issue's public behavior
through the available evidence. Start with the current text Top1 and its two
strongest alternatives. {trace_instruction}
If a caller passes the wrong value to an otherwise-correct callee, prefer the
caller; if the callee transforms the value incorrectly, prefer the callee; if
a function only exposes or renders an already-invalid state, do not choose it
without evidence of a defect in its own implementation. {policy}

{visual_guidance}
The current text Top1 is {preliminary_order[0]}. Its recorded rationale is:
{text_top1_reason or '[No text-stage rationale was recorded.]'}
Treat the rationale as a hypothesis to check. {citation}

Return all {output_size} distinct IDs exactly once, as JSON only:
{{"ranked_candidate_ids":["F03","F01"],"top1_basis":{{"candidate_id":"F03",
"evidence_lines":{lines_example},"reason":"..."}}}}

ISSUE:
{issue}

ALLOWED ANONYMOUS IDS:
{', '.join(sorted(anonymous_to_real))}

PRELIMINARY TEXT ORDER:
{', '.join(preliminary_order)}

FUNCTION DETAILS:
{cards}
"""


def build_structured_codegraph_prompt(
    issue: str,
    base_prompt: str,
    anonymous_to_real: dict[str, str],
    preliminary_order: list[str],
    relations: list[dict],
    output_size: int,
    defect_owner_mode: bool = False,
) -> str:
    """Ask for a complete Top10 rerank grounded in explicit code graphs."""
    allowed = sorted(anonymous_to_real)
    if defect_owner_mode:
        return f"""Rerank the shortlisted FUNCTIONS for the Issue below.

The preliminary text order is the only ranking prior. The images and static
cards add implementation facts, not another rank. Change the preliminary order
only when displayed code gives concrete evidence that a different function is
more likely to OWN the defective state or operation.

Find the function most likely to contain the defect that produced the reported
behavior. Do not choose a function merely because a repair could also be placed
there. In particular:
- prefer the function that constructs the invalid value, argument, state, or
  transformation over a caller that only forwards it;
- prefer the function whose own condition or update is wrong over a parser,
  renderer, getter, exception site, or consumer that only reveals the failure;
- select a caller only when its displayed call supplies the wrong argument or
  option, and select a callee only when its displayed implementation mishandles
  a valid input;
- an omitted statement is unknown, not evidence that an operation is absent.

Yellow nodes are Issue-related anchors. Some cards also retain a structurally
related value-producing statement so that data origin can be compared with its
consumers. D, C, and F denote data dependence, control dependence, and control
flow. The relation overview shows calls, overrides, and field flow; these edges
describe responsibility but are not fault labels.

This is a complete Top{output_size} refinement. Preserve the preliminary
relative order where the displayed evidence does not distinguish candidates.
For the first three functions, cite at least one displayed statement node and
state whether it produces the defective state, transforms it, forwards it, or
only exposes it. Return JSON only:
{{"ranked_candidate_ids":["F03","F01"],
  "top_evidence":[
    {{"candidate_id":"F03","statement_nodes":["F03:S2"],
      "role":"producer|transformer|caller|consumer|exception-site",
      "reason":"..."}}
  ]}}

ISSUE:
{issue}

ALLOWED ANONYMOUS IDS: {', '.join(allowed)}

PRELIMINARY TEXT ORDER (the only rank prior):
{', '.join(preliminary_order)}

GLOBAL STATIC CARDS (rank-free repository facts):
{anonymous_global_cards(base_prompt, anonymous_to_real, include_candidate_rank=False)}

MACHINE-READABLE RELATIONS (same facts as the overview image):
{dependency_relation_lines(relations)}
"""


def build_evidence_preserving_codegraph_prompt(
    issue: str,
    anonymous_to_real: dict[str, str],
    preliminary_order: list[str],
    relations: list[dict],
    output_size: int,
    visual_mode: str = "structured-codegraph",
    text_top1_reason: str = "",
    conservative_wording: bool = False,
    balanced_wording: bool = False,
    evidence_baseline_wording: bool = False,
) -> str:
    """Use implementation graphs without repeating the text-stage cards."""
    allowed = sorted(anonymous_to_real)
    incumbent = preliminary_order[0]
    has_relations = bool(relations)
    if visual_mode == "source-context-audit":
        representation = """Each function image keeps its signature and Issue-relevant source lines with
base-code line numbers and indentation. Yellow lines are Issue-related anchors;
blue lines are nearby control/data context."""
        if has_relations:
            representation += """ The separate overview image shows calls,
overrides, and field flow among the ten candidates."""
        citation_rule = "cite at least one exact source line from the challenger"
        evidence_example = '"evidence_lines":["F03:L120"]'
        if has_relations:
            evidence_example += ',"relation_ids":["R04"]'
    else:
        representation = """Each function image contains statement nodes with base-code line numbers.
Yellow nodes are Issue-related anchors. D, C, and F are data-dependence,
control-dependence, and control-flow edges."""
        if has_relations:
            representation += """ The overview contains calls, overrides, and
field flow among the ten candidates."""
        citation_rule = "cite at least one exact statement node from the challenger"
        evidence_example = '"statement_nodes":["F03:S2"]'
        if has_relations:
            evidence_example += ',"relation_ids":["R04"]'
    change_basis = (
        "a displayed statement or directed candidate relation"
        if has_relations else "the displayed implementation of that function"
    )
    replacement_basis = (
        f"{citation_rule} and explain the directed data/control/call path that makes it more responsible"
        if has_relations else f"{citation_rule} and explain the concrete implementation mismatch"
    )
    relation_section = (
        f"\nDIRECTED CANDIDATE RELATIONS:\n{dependency_relation_lines(relations)}\n"
        if has_relations else ""
    )
    fine_evidence = (
        "exact source statements and directed program relations"
        if has_relations else "exact source statements from each candidate function"
    )
    if evidence_baseline_wording:
        ranking_instruction = f"""Return a complete final ranking containing all {output_size} candidates.
Providing a complete ranking does not imply that any position must change.
Use the preliminary order as an evidence-bearing baseline. Move a function
above another only when {change_basis} directly contradicts the existing
rationale or identifies a more specific statement whose semantics must change.
Compare"""
        top1_context = f"""The current text Top1 is {incumbent}. The text stage selected it for this reason:
{text_top1_reason or '[No text-stage Top1 rationale was recorded.]'}

Treat this rationale as an evidence-bearing hypothesis. If Top1 changes,
explicitly identify which claim in that rationale is contradicted by the
displayed implementation, then {replacement_basis}. Prefer the smallest
function containing the incorrect semantic rule that the minimal patch must
change. Merely owning an outer branch, dispatch, call, query assembly, or
downstream consumption does not establish patch ownership and does not
automatically outrank an inner helper. Conversely, a generic helper does not
outrank its caller unless its displayed statement is itself wrong under the
shown context.

Do not invent unshown call guards, preconditions, state, or data flow. Treat a
repair location proposed in the Issue as a hypothesis, not as evidence. Do not
prefer a candidate merely because it is visually salient or contains the final
exception, traceback line, or downstream malformed output. Preserve Top1 when
the displayed evidence does not directly rebut its recorded rationale."""
    elif balanced_wording:
        ranking_instruction = f"""Return a complete final ranking containing all {output_size} candidates.
Providing a complete ranking does not imply that any position must change.
Use the preliminary order as a prior, not as the default answer. Move a
function above another when {change_basis} gives stronger patch-ownership
evidence. Compare"""
        top1_context = f"""The current text Top1 is {incumbent}. The text stage selected it for this reason:
{text_top1_reason or '[No text-stage Top1 rationale was recorded.]'}

Treat this rationale as a hypothesis to audit against the displayed source,
not as privileged evidence. Compare the current Top1 and its strongest
challenger using the same criterion: which function owns the implementation
decision, state mutation, missing handling, or call argument that the minimal
correct patch must change? Change Top1 when the displayed source provides
stronger patch-ownership evidence for another candidate; preserve it when the
source does not meaningfully distinguish them. If Top1 changes,
{replacement_basis}.

Do not prefer a candidate merely because it is the preliminary Top1. Do not
prefer another candidate merely because it contains the final exception,
traceback line, downstream operation, generic helper, or a visually salient
statement."""
    elif conservative_wording:
        ranking_instruction = f"""Return a complete final ranking containing all {output_size} candidates.
Providing a complete ranking does not imply that any position must change.
Treat the preliminary order as the default. Move a function above another only
when {change_basis} gives a concrete reason. Compare"""
        top1_context = f"""The current text Top1 is {incumbent}. The text stage selected it for this reason:
{text_top1_reason or '[No text-stage Top1 rationale was recorded.]'}

Treat that rationale as relevant prior evidence, not as an unquestionable fact.
If another function replaces Top1, {replacement_basis}, and explain why the
displayed implementation evidence contradicts or outweighs the text-stage
reason. Do not replace Top1 merely because another candidate contains the final
exception, traceback line, downstream operation, or a more visually salient
statement. Do not replace Top1 on speculation."""
    else:
        ranking_instruction = f"""Rerank all {output_size} candidates, but move a function above another only
when {change_basis} gives a concrete reason. Compare"""
        top1_context = f"""The current text Top1 is {incumbent}. If another function replaces it,
{replacement_basis}. Do not replace Top1 on
speculation."""
    return f"""Refine the FUNCTION ranking for the Issue using the displayed code graphs.

The preliminary order was produced from Issue text and compact static function
information. Treat it as the starting order. The images now provide different,
finer evidence: {fine_evidence}.

{representation} These marks are program facts, not fault labels; omitted code
is unknown rather than absent.

{ranking_instruction}
where the Issue-related value or decision is produced, transformed, forwarded,
and observed. Prefer the function whose displayed condition, assignment, call
argument, return, or exception handling conflicts with the requested behavior.
Do not promote a wrapper, getter, traceback frame, or high-degree graph node
merely because it is visible. When the graph does not distinguish candidates,
preserve their preliminary relative order.

{top1_context}
Return exactly {output_size} distinct IDs and JSON only:
{{"ranked_candidate_ids":["F03","F01"],
  "top1_basis":{{"candidate_id":"F03",
    {evidence_example},
    "reason":"..."}}}}

ISSUE:
{issue}

ALLOWED ANONYMOUS IDS: {', '.join(allowed)}

PRELIMINARY TEXT ORDER:
{', '.join(preliminary_order)}
{relation_section}
"""
    return f"""Rerank the shortlisted FUNCTIONS for the Issue below.

The preliminary order was produced from textual and static function relevance.
Use it as a prior. Change it only when the graph exposes more direct repair
evidence. The images add finer implementation evidence:
- each function card is a statement graph with exact base-code line numbers;
- yellow nodes are Issue-relevant statement anchors;
- red Issue-path/symbol/TRACE marks come only from explicit report text and
  indicate an observed location, not the correct repair function;
- D, C, and F arrows are data-dependence, control-dependence, and control-flow;
- the relation overview shows calls, overrides, and field flow among functions;
- a gray one-bridge method is context only and is not a candidate.

This is a full Top10 refinement, not a Top1 verifier. Any position may change,
but do not move a function merely because it has more edges or more highlighted
nodes. Prefer functions whose own displayed statements contain the condition,
state update, call argument, transformation, return, or exception handling that
would need to change to satisfy the Issue. Use directed relations only to trace
where that operation is produced or consumed.

Choose a repair boundary, not merely the deepest function that emits the wrong
value. Prefer the candidate whose visible parameters, local variables, and
object state already provide the context needed for a small guard, state update,
or call-argument change. Rank a deeper helper lower when it lacks that context
and fixing it would require adding parameters or plumbing state through several
calls. Conversely, keep the callee higher when it already owns both the faulty
operation and the information needed to correct it. If a helper deliberately
signals an exceptional case, consider whether the displayed caller is the
appropriate place to handle that case without changing the helper's contract.

Distinguish the operation that violates the requested behavior from a parser,
exception, renderer, or consumer that merely exposes the failure. A traceback
line is not automatically the repair site. When an Issue describes a sequence
of actions, prioritize the function executing the action that actually fails,
not an earlier setup or rollback action. Check language semantics literally;
do not invent properties that are contradicted by the displayed condition.
Do not infer that two similarly named functions call each other when the
relation overview contains no such path. A reordering must be justified by a
displayed mismatch, not by phrases such as "might", "likely", or "could".

Return exactly {output_size} distinct IDs. For the first three functions, cite
at least one displayed statement node (for example F03:S2) and briefly state
the relevant operation. Return JSON only:
{{"ranked_candidate_ids":["F03","F01"],
  "top_evidence":[
    {{"candidate_id":"F03","statement_nodes":["F03:S2"],"reason":"..."}}
  ]}}

ISSUE:
{issue}

ALLOWED ANONYMOUS IDS: {', '.join(allowed)}

PRELIMINARY TEXT ORDER (weak prior):
{', '.join(preliminary_order)}

GLOBAL STATIC CARDS (repository facts; candidate_rank is the coarse static prior):
{anonymous_global_cards(base_prompt, anonymous_to_real)}

MACHINE-READABLE RELATIONS (same facts as the overview image):
{dependency_relation_lines(relations)}
"""


def anonymize_functions_for_blind_visual(
    instance_id: str,
    functions: list[dict],
) -> tuple[list[dict], dict[str, str]]:
    """Hide candidate rank without using gold labels or random process state."""
    ordered = sorted(
        functions,
        key=lambda item: hashlib.sha256(
            f"{instance_id}|{item.get('function_id')}|blind-visual-v1".encode("utf-8")
        ).hexdigest(),
    )
    anonymous: list[dict] = []
    anonymous_to_real: dict[str, str] = {}
    for position, item in enumerate(ordered, 1):
        anonymous_id = f"F{position:02d}"
        clone = dict(item)
        clone["function_id"] = anonymous_id
        # Give every function the same prior during statement selection.  The
        # display order is assigned only after selection, so neither highlights
        # nor source coverage depend on the preliminary V8 rank.
        clone["function_rank"] = 1
        anonymous.append(clone)
        anonymous_to_real[anonymous_id] = str(item["function_id"])
    return anonymous, anonymous_to_real


def augment_base_prompt(
    base_prompt: str,
    functions: list[dict],
    all_candidates: list[object],
    candidates: list[object],
    output_size: int,
    include_cross_links: bool = False,
    visual_mode: str = "full",
) -> str:
    """Keep the frozen V8 evidence and add code-grounded statement evidence."""
    allowed = ", ".join(str(function["function_id"]) for function in functions)
    evidence = function_evidence_lines(functions, candidates)
    cross_section = ""
    if include_cross_links:
        cross_links = cross_function_statement_links(all_candidates, candidates)
        cross_section = f"""

CROSS-FUNCTION STATEMENT LINKS (source-derived attribute write -> read):
{cross_links}
"""
    if visual_mode in {"compact", "relational"}:
        relation_note = (
            "Purple rows identify source-derived candidate relationships such "
            "as calls and attribute write-to-read handoffs. "
            if visual_mode == "relational" else ""
        )
        return f"""{base_prompt.rstrip()}

ADDITIONAL COMPACT CODE EVIDENCE:
The attached images contain task-conditioned source slices for the same 15
functions, packed three functions per image.  Each function keeps its signature,
up to three Issue-relevant statement anchors, the closest enclosing control
headers, and one local incoming/outgoing dependence statement where available.
Yellow rows are anchors; blue rows are control/dependence context; `>` encodes
indentation; `...` means unrelated source rows were omitted.
{relation_note}

The images are additional source facts for the responsibility criteria already
defined above.  They do not introduce a new ranking rule or replace the
function cards.  Rank FUNCTIONS, not statements.

Return only JSON with exactly {output_size} distinct IDs chosen from: {allowed}
{{"ranked_candidate_ids":["C01","C02"],
  "top1_basis":{{"candidate_id":"C01","statement_ids":["S001"],"reason":"..."}}}}
"""

    return f"""{base_prompt.rstrip()}

ADDITIONAL STATEMENT-LEVEL CODE EVIDENCE:
The attached images are compact full-function renderings for the same
shortlisted functions. Blank lines, docstrings, and pure comments are omitted.
`>` markers encode indentation. Yellow rows are candidate statements selected
from Issue lexical overlap, explicit line anchors, local backward/forward
dependence slices, and statement roles. Non-highlighted code remains context.

Use this evidence to refine the existing responsibility cards, not to replace
them. In particular, trace an incorrect value or state from the function that
produces it (or omits a required update) to the function where the symptom is
observed. A traceback frame or consumer is the repair site only when its own
guard, conversion, exception policy, call argument, or return computation is
wrong. The statement score selects visual anchors; it is not fault probability.

STATEMENT INDEX BY FUNCTION:
{evidence}
{cross_section}

Rank FUNCTIONS, not statements. Return only JSON with exactly {output_size}
distinct IDs chosen from: {allowed}
{{"ranked_candidate_ids":["C01","C02"],
  "top1_basis":{{"candidate_id":"C01","statement_ids":["S001"],"reason":"..."}}}}
"""


def augment_codeocr_bfr_prompt(
    base_prompt: str,
    functions: list[dict],
    output_size: int,
) -> str:
    """Replace duplicated local behavior capsules with visual source code."""
    allowed = ", ".join(str(function["function_id"]) for function in functions)
    selected = {str(function["function_id"]) for function in functions}
    rewritten: list[str] = []
    card_pattern = re.compile(r"^(C\d+)\|.*$")
    behavior_pattern = re.compile(r"\|behavior=.*?(?=\|within_shortlist=|$)")
    for line in base_prompt.splitlines():
        match = card_pattern.match(line)
        if match and match.group(1) in selected:
            line = behavior_pattern.sub("|local_code=see highlighted image block", line)
        rewritten.append(line)
    compact_base = "\n".join(rewritten).rstrip()
    return f"""{compact_base}

VISUAL LOCAL-CODE EVIDENCE:
For every shortlisted function card, its selected local source code is shown
in the attached images under the same candidate ID.  This replaces the removed
`behavior=` capsule; do not treat it as an additional vote.

The code sheets use syntax highlighting and a blank-free layout. Yellow rows
are Issue-conditioned executable operations. Blue rows are the nearest static
control/data context or function exit. `>` explicitly preserves indentation;
`...` only removes unrelated rows. Use the actual operator, argument, guard,
write, exception, and return shown in code to verify repair responsibility.

Keep the global call/read/write facts in the text cards and the local code in
the images as complementary evidence. Rank functions, not highlighted lines.
Return only JSON with exactly {output_size} distinct IDs from: {allowed}
{{"ranked_candidate_ids":["C01","C02"],
  "top1_basis":{{"candidate_id":"C01","decision":"direct_fix","reason":"..."}}}}
"""


def build_codeocr_audit_prompt(
    issue: str,
    base_prompt: str,
    functions: list[dict],
    visual_function_k: int,
    contrast_facts: list[str] | None = None,
    visible_ids: list[str] | None = None,
) -> str:
    """Build a conservative visual audit over an already ranked Top10."""
    allowed = [str(function["function_id"]) for function in functions]
    card_by_id: dict[str, str] = {}
    for line in base_prompt.splitlines():
        match = re.match(r"^(C\d+)\|", line)
        if match and match.group(1) in set(allowed):
            card_by_id[match.group(1)] = line
    cards = "\n".join(card_by_id[value] for value in allowed if value in card_by_id)
    frozen_order = ", ".join(allowed)
    shown_values = visible_ids or allowed[:max(1, visual_function_k)]
    shown = ", ".join(value for value in shown_values if value in set(allowed))
    facts = "\n".join(f"- {value}" for value in (contrast_facts or [])) or "- none"
    return f"""You are performing a conservative VISUAL AUDIT of an existing
function-level fault-localization ranking.

ISSUE:
{issue}

The text responsibility reranker produced this preliminary Top10 order:
{frozen_order}

The attached blank-free, syntax-highlighted code image shows local source for
only these leading candidates: {shown}. Candidate IDs in the image match the
cards below. Yellow marks a statically selected Issue-related operation; blue
marks its nearest control/data context or exit. `>` preserves indentation.

Default action: preserve the preliminary order. Move another candidate above
the current Top1 only when its displayed code gives a concrete local repair
contradiction, such as the wrong operator/argument/value, an incorrect state
write, or a missing/incorrect guard that it owns.

Do NOT override merely because a candidate is the traceback frame, raises the
visible exception, constructs an object, or emits the final SQL/output. Do not
rank a dispatcher above a handler merely because it routes the operation. If
dispatch is correct and the displayed handler contains the specific faulty
transformation, the handler must outrank that dispatcher; otherwise preserve
their preliminary order.
Use textual cards for global responsibility and image code for local facts.

SOURCE-DERIVED CONTRAST FACTS (strong structural differences only):
{facts}

When a paired-operand asymmetry fact matches an Issue about nested or
asymmetric operands, it is a concrete local contradiction. The candidate that
contains that asymmetric write must outrank a dispatcher whose displayed code
only selects the correct operator and contains no competing contradiction.
If an active mapped-handler fact additionally shows that call-produced values
reach that handler, evaluate the handler's fallback on those derived values;
do not dismiss it from the surface types of the original Issue operands.
When an Issue explicitly identifies a `self.field` definition as malformed and
the contrast facts show one candidate writes that field while others only read
it, the writer must outrank those readers when its displayed definition can be
locally corrected and the readers merely apply the stored value correctly. A
consumer being the line where the bad value has an effect is not a competing
contradiction.
When a non-Top1 candidate has an Issue-matched `verified static discrepancy`
and the current Top1 has no strong discrepancy, prefer the verified candidate
unless the Top1 code shows a different, more direct contradiction.

Return exactly 10 distinct IDs, all and only from the preliminary Top10, as
JSON and nothing else:
{{"ranked_candidate_ids":["C01","C02"],
  "top1_basis":{{"candidate_id":"C01","decision":"keep_or_override","reason":"..."}}}}

TOP10 FUNCTION CARDS:
{cards}
"""


def contrast_fact_candidate_ids(contrast_facts: list[str], allowed: set[str]) -> list[str]:
    """Return candidates explicitly named as the subject of a static fact."""
    result: list[str] = []
    for fact in contrast_facts:
        match = re.match(r"\s*(C\d+)\b", fact)
        if match and match.group(1) in allowed and match.group(1) not in result:
            result.append(match.group(1))
        if fact.startswith("ranking-evidence conflict:"):
            for value in re.findall(r"\bC\d+\b", fact):
                if value in allowed and value not in result:
                    result.append(value)
    return result


def build_top1_verification_prompt(
    issue: str,
    base_prompt: str,
    functions: list[dict],
    contrast_facts: list[str],
    visible_ids: list[str],
) -> str:
    """Build a line-grounded verifier instead of a second full reranker."""
    allowed = [str(function["function_id"]) for function in functions]
    allowed_set = set(allowed)
    preliminary = allowed[0]
    shown = [value for value in visible_ids if value in allowed_set]
    challengers = [
        value for value in contrast_fact_candidate_ids(contrast_facts, allowed_set)
        if value != preliminary and value in set(shown)
    ]
    card_by_id: dict[str, str] = {}
    for line in base_prompt.splitlines():
        match = re.match(r"^(C\d+)\|", line)
        if not match or match.group(1) not in set(shown):
            continue
        # Exact rank-channel values and within-shortlist neighborhoods are
        # retrieval priors, not visual proof.  Omitting them keeps the verifier
        # focused on source facts and avoids asking it to redo coarse ranking.
        compact = re.sub(r"\|prior=.*?(?=\|behavior=)", "", line)
        compact = re.sub(r"\|within_shortlist=.*$", "", compact)
        card_by_id[match.group(1)] = compact
    cards = "\n".join(card_by_id[value] for value in shown if value in card_by_id)
    facts = "\n".join(f"- {value}" for value in contrast_facts)
    challenger_text = ", ".join(challengers) or "none"
    fact_guidance = ""
    if (
        any("paired-operand asymmetry" in value for value in contrast_facts)
        and any("active mapped-handler path" in value for value in contrast_facts)
    ):
        fact_guidance = """
The paired-operand and mapped-handler facts together establish a complete
causal path: recursive call results reach the displayed handler fallback. If
one fallback preserves its derived operand but the symmetric fallback replaces
the other derived operand with a literal, that handler line is the local faulty
transformation. Do not move blame back to a dispatcher that passes both derived
values to the mapped handler unchanged.
"""
    return f"""You are verifying the current Top1 of a function-level fault-localization result.

ISSUE:
{issue}

CURRENT TOP1: {preliminary}
AUTHORIZED CHALLENGERS: {challenger_text}

The image contains source rows for the current Top1 and the authorized
challenger(s). Yellow marks an Issue-selected operation and blue marks nearby
control/data context. <GAP> means source was omitted. Omitted source is UNKNOWN:
never use a gap to claim that a parameter, guard, call, or branch is absent.
Multiline function declarations are shown in full.

AUDIT SELECTION FACTS:
{facts}

Facts describing a discrepancy, state flow, or mapped call are deterministic
source-analysis results. Use them to establish relations that a cropped image
cannot show. A `verified static discrepancy` is a high-confidence repair
hypothesis, but an override must still cite the relevant image line. A
`ranking-evidence conflict` is different: it only selects candidates for
inspection and is never evidence that any candidate is faulty. Do not reject
a mapped reachability fact by looking only at the surface type in the Issue
when the fact states that a recursive call supplies a derived value.
{fact_guidance}

This is a verifier, not a new reranker. Keep {preliminary} unless one authorized
challenger has a concrete source-level contradiction that directly explains
the Issue. An override requires all of the following:
1. The challenger is listed under AUTHORIZED CHALLENGERS.
2. At least one exact challenger line from the image is cited as Cxx:Lnnn.
3. The cited operation, value, argument, guard, or declaration conflicts with
   a specific Issue requirement.
4. The explanation gives a direct causal link to the observed failure.

Do not prefer a function merely because it writes a field, is a public API,
is a handler rather than a dispatcher, or is supported by a retrieval rank.
Those roles matter only when the cited source line itself contains the defect.
Do not invent a verified discrepancy or infer missing behavior from <GAP>.
Treat any repair location proposed in the Issue as a hypothesis, not as ground
truth. Prefer the smallest function whose own decision or transformation must
change. A general callee that correctly implements its contract should not
outrank the caller that supplies an unsafe option for a condition the caller
owns; conversely, a shared callee that itself performs the invalid scalar
operation should outrank one of its many callers.

Return only one JSON object. For example, a keep decision is:
{{"decision":"keep","candidate_id":"{preliminary}",
  "issue_requirement":"...","evidence_lines":[],
  "reason":"the displayed challenger line does not prove a more direct defect"}}

VISIBLE FUNCTION CARDS:
{cards}
"""


def parse_top1_verdict(
    raw: str,
    preliminary_order: list[str],
    functions: list[dict],
    visible_ids: list[str],
    contrast_facts: list[str],
) -> tuple[list[str], dict]:
    """Validate an override and otherwise preserve the preliminary order."""
    payload = statement.parse_json_object(raw)
    decision = str(payload.get("decision", "")).strip().lower()
    candidate = statement.normalize_id(
        payload.get("candidate_id"), "C", set(preliminary_order)
    )
    if decision not in {"keep", "override"} or not candidate:
        raise ValueError("invalid keep/override decision")
    preliminary = preliminary_order[0]
    basis = {
        "candidate_id": candidate,
        "decision": decision,
        "issue_requirement": payload.get("issue_requirement"),
        "evidence_lines": payload.get("evidence_lines"),
        "reason": payload.get("reason"),
    }
    if decision == "keep":
        if candidate != preliminary:
            raise ValueError("keep decision must name the preliminary Top1")
        return preliminary_order, basis

    authorized = set(contrast_fact_candidate_ids(contrast_facts, set(preliminary_order)))
    if candidate == preliminary or candidate not in authorized or candidate not in set(visible_ids):
        raise ValueError("override candidate is not an authorized visible challenger")
    evidence = payload.get("evidence_lines")
    if not isinstance(evidence, list) or not evidence:
        raise ValueError("override requires evidence_lines")
    referenced_lines: list[int] = []
    for value in evidence:
        match = re.fullmatch(rf"{re.escape(candidate)}:L(\d+)", str(value).strip(), re.I)
        if match:
            referenced_lines.append(int(match.group(1)))
    function_by_id = {str(item["function_id"]): item for item in functions}
    function = function_by_id[candidate]
    start = int(function.get("start", 0) or 0)
    end = int(function.get("end", 0) or 0)
    if not referenced_lines or not any(start <= line <= end for line in referenced_lines):
        raise ValueError("override lacks a valid challenger source-line citation")
    return [candidate, *[value for value in preliminary_order if value != candidate]], basis


def verify_top1_with_model(
    client: OpenAI,
    model: str,
    prompt: str,
    images: list[Path],
    preliminary_order: list[str],
    functions: list[dict],
    visible_ids: list[str],
    contrast_facts: list[str],
) -> tuple[list[str], dict, str, dict]:
    content: list[dict] = [{"type": "text", "text": prompt}]
    content.extend({
        "type": "image_url",
        "image_url": {"url": statement.data_url(path), "detail": "high"},
    } for path in images)
    last_error: Exception | None = None
    aggregate: dict[str, int] = {}
    for attempt in range(1, 4):
        raw, usage = statement.call_text_model(
            client, model, content, max_completion_tokens=768,
        )
        for key, value in usage.items():
            if isinstance(value, (int, float)):
                aggregate[key] = aggregate.get(key, 0) + int(value)
        try:
            ranked, basis = parse_top1_verdict(
                raw, preliminary_order, functions, visible_ids, contrast_facts,
            )
            return ranked, basis, raw, aggregate
        except Exception as exc:
            last_error = exc
            if attempt < 3:
                content = content + [{
                    "type": "text",
                    "text": "FORMAT RETRY: return the required JSON only. An override must cite an exact authorized challenger line as Cxx:Lnnn.",
                }]
                time.sleep(attempt)
    raise RuntimeError(str(last_error))


def parse_blind_top1_verdict(
    raw: str,
    preliminary_order: list[str],
    functions: list[dict],
    relations: list[dict] | None = None,
    require_graph_path: bool = False,
) -> tuple[list[str], dict]:
    """Validate a blind visual keep/replace verdict.

    ``preliminary_order`` contains anonymous IDs in the original text order.
    Only the incumbent ID is disclosed to the model. A valid replacement is
    promoted to Top1 while all other relative positions are preserved.
    """
    payload = statement.parse_json_object(raw)
    decision = str(payload.get("decision", "")).strip().lower()
    match = re.match(
        r"^F\s*0*(\d+)\s*$",
        str(payload.get("candidate_id", "")).strip(),
        re.IGNORECASE,
    )
    candidate = f"F{int(match.group(1)):02d}" if match else None
    if candidate not in set(preliminary_order):
        candidate = None
    if decision not in {"keep", "replace"} or not candidate:
        raise ValueError("invalid keep/replace decision")
    incumbent = preliminary_order[0]
    basis = {
        "candidate_id": candidate,
        "decision": decision,
        "issue_requirement": payload.get("issue_requirement"),
        "evidence_lines": payload.get("evidence_lines"),
        "relation_ids": payload.get("relation_ids"),
        "reason": payload.get("reason"),
    }
    if decision == "keep":
        if candidate != incumbent:
            raise ValueError("keep decision must name the current text choice")
        return preliminary_order, basis

    if candidate == incumbent:
        raise ValueError("replace decision must name a challenger")
    evidence = payload.get("evidence_lines")
    if not isinstance(evidence, list) or not evidence:
        raise ValueError("replacement requires evidence_lines")
    referenced_lines: list[int] = []
    for value in evidence:
        match = re.fullmatch(rf"{re.escape(candidate)}:L(\d+)", str(value).strip(), re.I)
        if match:
            referenced_lines.append(int(match.group(1)))
    function_by_id = {str(item["function_id"]): item for item in functions}
    function = function_by_id[candidate]
    start = int(function.get("start", 0) or 0)
    end = int(function.get("end", 0) or 0)
    if not referenced_lines or not any(start <= line <= end for line in referenced_lines):
        raise ValueError("replacement lacks a valid challenger source-line citation")
    requirement = str(payload.get("issue_requirement", "")).strip()
    reason = str(payload.get("reason", "")).strip()
    if not requirement or not reason:
        raise ValueError("replacement requires an Issue requirement and causal reason")
    relations = relations or []
    if relations and require_graph_path:
        cited = payload.get("relation_ids")
        if not isinstance(cited, list) or not cited:
            raise ValueError("replacement requires relation_ids")
        by_relation_id = {
            str(item.get("relation_id")): item for item in relations
        }
        selected_relations = [
            by_relation_id[str(value)] for value in cited
            if str(value) in by_relation_id
        ]
        if not selected_relations:
            raise ValueError("replacement lacks a valid candidate-graph relation")
        adjacency: dict[str, set[str]] = defaultdict(set)
        for item in selected_relations:
            source = str(item.get("source"))
            target = str(item.get("target"))
            adjacency[source].add(target)
            adjacency[target].add(source)
        frontier = [candidate]
        visited = {candidate}
        while frontier:
            current = frontier.pop()
            for neighbor in adjacency.get(current, set()):
                if neighbor not in visited:
                    visited.add(neighbor)
                    frontier.append(neighbor)
        if incumbent not in visited:
            raise ValueError("cited relations do not connect challenger to incumbent")
    return [candidate, *[value for value in preliminary_order if value != candidate]], basis


def verify_blind_top1_with_model(
    client: OpenAI,
    model: str,
    prompt: str,
    images: list[Path],
    preliminary_order: list[str],
    functions: list[dict],
    relations: list[dict] | None = None,
    require_graph_path: bool = False,
) -> tuple[list[str], dict, str, dict]:
    content: list[dict] = [{"type": "text", "text": prompt}]
    content.extend({
        "type": "image_url",
        "image_url": {"url": statement.data_url(path), "detail": "high"},
    } for path in images)
    last_error: Exception | None = None
    aggregate: dict[str, int] = {}
    for attempt in range(1, 4):
        raw, usage = statement.call_text_model(
            client, model, content, max_completion_tokens=768,
        )
        for key, value in usage.items():
            if isinstance(value, (int, float)):
                aggregate[key] = aggregate.get(key, 0) + int(value)
        try:
            ranked, basis = parse_blind_top1_verdict(
                raw, preliminary_order, functions, relations, require_graph_path,
            )
            return ranked, basis, raw, aggregate
        except Exception as exc:
            last_error = exc
            if attempt < 3:
                content = content + [{
                    "type": "text",
                    "text": (
                        "FORMAT RETRY: return the required JSON only. KEEP must "
                        "name the current Fxx. REPLACE must name another Fxx and "
                        "cite an exact challenger source line as Fxx:Lnnn."
                    ),
                }]
                time.sleep(attempt)
    raise RuntimeError(str(last_error))


def _anonymous_id(value: object, allowed: set[str]) -> str | None:
    match = re.match(r"^F\s*0*(\d+)\s*$", str(value).strip(), re.IGNORECASE)
    candidate = f"F{int(match.group(1)):02d}" if match else None
    return candidate if candidate in allowed else None


def _relation_path_connects(
    source: str,
    target: str,
    relation_ids: list[str],
    relations_by_id: dict[str, dict],
) -> bool:
    adjacency: dict[str, set[str]] = defaultdict(set)
    for relation_id in relation_ids:
        relation = relations_by_id.get(relation_id)
        if not relation:
            return False
        left = str(relation["source"])
        right = str(relation["target"])
        adjacency[left].add(right)
        adjacency[right].add(left)
    queue = [source]
    visited = {source}
    while queue:
        current = queue.pop(0)
        if current == target:
            return True
        for neighbor in sorted(adjacency.get(current, ())):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)
    return False


def parse_graph_constraints(
    raw: str,
    preliminary_order: list[str],
    functions: list[dict],
    relations: list[dict],
) -> tuple[list[str], dict]:
    """Validate graph-grounded pair constraints and apply stable insertions."""
    payload = statement.parse_json_object(raw)
    values = payload.get("constraints")
    if not isinstance(values, list):
        raise ValueError("constraints is not a list")
    allowed = set(preliminary_order)
    function_by_id = {str(item["function_id"]): item for item in functions}
    relations_by_id = {str(item["relation_id"]): item for item in relations}
    accepted: list[dict] = []
    rejected: list[dict] = []
    precedence: dict[str, set[str]] = defaultdict(set)

    def reaches(start: str, goal: str) -> bool:
        queue = [start]
        visited = {start}
        while queue:
            current = queue.pop(0)
            if current == goal:
                return True
            for neighbor in precedence.get(current, ()):
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)
        return False

    for value in values:
        if not isinstance(value, dict):
            rejected.append({"value": value, "reason": "not an object"})
            continue
        prefer = _anonymous_id(value.get("prefer"), allowed)
        over = _anonymous_id(value.get("over"), allowed)
        relation_ids = value.get("relation_ids")
        evidence_lines = value.get("evidence_lines")
        required_change = str(value.get("required_change", "")).strip()
        reason = str(value.get("reason", "")).strip()
        if not prefer or not over or prefer == over:
            rejected.append({"value": value, "reason": "invalid candidate pair"})
            continue
        if not isinstance(relation_ids, list) or not relation_ids:
            rejected.append({"value": value, "reason": "missing relation path"})
            continue
        normalized_relations = [str(item).strip().upper() for item in relation_ids]
        if not _relation_path_connects(prefer, over, normalized_relations, relations_by_id):
            rejected.append({"value": value, "reason": "relation path does not connect pair"})
            continue
        if not isinstance(evidence_lines, list) or not required_change or not reason:
            rejected.append({"value": value, "reason": "missing evidence, local change, or reason"})
            continue
        cited: dict[str, list[int]] = defaultdict(list)
        for item in evidence_lines:
            match = re.fullmatch(r"(F\d+):L(\d+)", str(item).strip(), re.IGNORECASE)
            if match:
                candidate = _anonymous_id(match.group(1), allowed)
                if candidate:
                    cited[candidate].append(int(match.group(2)))
        valid_lines = True
        for candidate in (prefer, over):
            function = function_by_id[candidate]
            start = int(function.get("start", 0) or 0)
            end = int(function.get("end", 0) or 0)
            if not any(start <= line <= end for line in cited.get(candidate, [])):
                valid_lines = False
        if not valid_lines:
            rejected.append({"value": value, "reason": "both candidates need valid cited lines"})
            continue
        if reaches(over, prefer):
            rejected.append({"value": value, "reason": "constraint creates a cycle"})
            continue
        precedence[prefer].add(over)
        accepted.append({
            "prefer": prefer,
            "over": over,
            "evidence_lines": list(evidence_lines),
            "relation_ids": normalized_relations,
            "required_change": required_change,
            "reason": reason,
        })

    ranked = list(preliminary_order)
    # A validated A > B relation performs the smallest possible edit: move A
    # immediately before B. Every unrelated candidate keeps its relative order.
    for constraint in accepted:
        prefer = constraint["prefer"]
        over = constraint["over"]
        if ranked.index(prefer) > ranked.index(over):
            ranked.remove(prefer)
            ranked.insert(ranked.index(over), prefer)
    return ranked, {
        "accepted_constraints": accepted,
        "rejected_constraints": rejected,
        "model_constraint_count": len(values),
    }


def rerank_with_graph_constraints(
    client: OpenAI,
    model: str,
    prompt: str,
    images: list[Path],
    preliminary_order: list[str],
    functions: list[dict],
    relations: list[dict],
) -> tuple[list[str], dict, str, dict]:
    content: list[dict] = [{"type": "text", "text": prompt}]
    content.extend({
        "type": "image_url",
        "image_url": {"url": statement.data_url(path), "detail": "high"},
    } for path in images)
    raw, usage = statement.call_text_model(
        client, model, content, max_completion_tokens=1280,
    )
    ranked, basis = parse_graph_constraints(
        raw, preliminary_order, functions, relations,
    )
    return ranked, basis, raw, usage


def balanced_ranking_conflict(
    functions: list[dict],
) -> tuple[str | None, list[str]]:
    """Return a label-free majority-disagreement fact and its rank leaders."""
    if not functions:
        return None, []

    def rank_value(function: dict, key: str) -> int:
        try:
            return int(function.get(key, 10**9))
        except (TypeError, ValueError):
            return 10**9

    preliminary = str(functions[0]["function_id"])
    fused = "C01"
    v5 = str(min(functions, key=lambda item: rank_value(item, "file_local_v5_rank"))["function_id"])
    semantic = str(min(functions, key=lambda item: rank_value(item, "file_local_semantic_rank"))["function_id"])
    leaders = list(dict.fromkeys((fused, v5, semantic)))
    votes = sum(preliminary == value for value in (fused, v5, semantic))
    if votes >= 2:
        return None, leaders
    fact = (
        "ranking-evidence conflict: preliminary Top1 "
        f"{preliminary}; fused coarse leader {fused}; V5 leader {v5}; "
        f"Issue-semantic leader {semantic}. The disagreement only triggers "
        "local-code review and is not evidence that any leader is faulty."
    )
    return fact, leaders


def paired_operand_asymmetry_facts(
    functions: list[dict],
    bundle: object,
    repository: Path,
    visible_k: int,
) -> list[str]:
    """Detect asymmetric fallbacks in paired left/right operand branches.

    This deliberately narrow checker reports only a high-precision structural
    contrast: one side copies its corresponding operand while the symmetric
    side writes a literal.  It does not infer that the contrast is necessarily
    a bug; the Issue and visual source decide relevance.
    """
    facts: list[str] = []
    for function in functions[:max(1, visible_k)]:
        method_index = function.get("method_index")
        if not isinstance(method_index, int) or not 0 <= method_index < len(bundle.methods):
            continue
        method = bundle.methods[method_index]
        try:
            source = (repository / method.file).read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(source)
        except (OSError, SyntaxError, ValueError):
            continue
        nodes = [
            node for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and int(getattr(node, "lineno", -1)) == int(method.start)
        ]
        if not nodes:
            continue
        operand_ifs: dict[str, ast.If] = {}
        for node in ast.walk(nodes[0]):
            if not isinstance(node, ast.If):
                continue
            test = node.test
            if not (
                isinstance(test, ast.Call)
                and isinstance(test.func, ast.Name)
                and test.func.id == "isinstance"
                and test.args
                and isinstance(test.args[0], ast.Name)
                and test.args[0].id in {"left", "right"}
            ):
                continue
            operand_ifs[test.args[0].id] = node
        if set(operand_ifs) != {"left", "right"}:
            continue

        def fallback_summary(node: ast.If, operand: str) -> tuple[str, int] | None:
            for child in ast.walk(ast.Module(body=node.orelse, type_ignores=[])):
                if not isinstance(child, (ast.Assign, ast.AnnAssign)):
                    continue
                value = child.value
                if isinstance(value, ast.Name) and value.id == operand:
                    return f"copies `{operand}`", int(getattr(child, "lineno", node.lineno))
                if isinstance(value, ast.Constant) and isinstance(value.value, (int, float, bool, str)):
                    return f"writes literal `{value.value!r}`", int(getattr(child, "lineno", node.lineno))
            return None

        left = fallback_summary(operand_ifs["left"], "left")
        right = fallback_summary(operand_ifs["right"], "right")
        if not left or not right or left[0] == right[0]:
            continue
        kinds = {"copies" if value[0].startswith("copies") else "literal" for value in (left, right)}
        if kinds != {"copies", "literal"}:
            continue
        facts.append(
            f"{function['function_id']} paired-operand asymmetry: "
            f"left fallback {left[0]} at L{left[1]}, while right fallback "
            f"{right[0]} at L{right[1]}. When the Issue concerns asymmetric "
            f"or nested operands, this mismatched transformation is a concrete "
            f"local contradiction rather than a generic ranking hint."
        )
    return facts


def mapped_handler_activation_facts(
    issue: str,
    functions: list[dict],
    bundle: object,
    repository: Path,
    visible_k: int,
    asymmetry_facts: list[str],
) -> list[str]:
    """Explain when an Issue-named operator activates an asymmetric handler.

    The fact is emitted only when source establishes all three links: a literal
    operator-to-handler mapping, a dispatcher call through that mapping, and
    dispatcher arguments produced by function calls.  This prevents the model
    from dismissing a handler branch merely because the Issue's surface-level
    operands are objects while the interprocedural inputs are derived values.
    """
    asymmetric_ids = {
        match.group(1)
        for fact in asymmetry_facts
        if (match := re.match(r"^(C\d+) paired-operand asymmetry:", fact))
    }
    if not asymmetric_ids:
        return []
    issue_ops = [op for op in ("**", "&", "|", "+", "-", "*", "/") if op in issue]
    if not issue_ops:
        return []

    facts: list[str] = []
    for function in functions[:max(1, visible_k)]:
        candidate_id = str(function.get("function_id", ""))
        if candidate_id not in asymmetric_ids:
            continue
        method_index = function.get("method_index")
        if not isinstance(method_index, int) or not 0 <= method_index < len(bundle.methods):
            continue
        method = bundle.methods[method_index]
        try:
            source = (repository / method.file).read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(source)
        except (OSError, SyntaxError, ValueError):
            continue
        handler_nodes = [
            node for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and int(getattr(node, "lineno", -1)) == int(method.start)
        ]
        if not handler_nodes:
            continue
        handler_name = handler_nodes[0].name

        mappings: list[tuple[str, str]] = []
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Assign, ast.AnnAssign)):
                continue
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if not targets or not isinstance(targets[0], ast.Name) or not isinstance(node.value, ast.Dict):
                continue
            mapping_name = targets[0].id
            for key, value in zip(node.value.keys, node.value.values):
                if (
                    isinstance(key, ast.Constant)
                    and isinstance(key.value, str)
                    and key.value in issue_ops
                    and isinstance(value, ast.Name)
                    and value.id == handler_name
                ):
                    mappings.append((mapping_name, key.value))

        for mapping_name, operator in mappings:
            for dispatcher in ast.walk(tree):
                if not isinstance(dispatcher, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                producers: dict[str, str] = {}
                for child in ast.walk(dispatcher):
                    if not isinstance(child, ast.Assign) or len(child.targets) != 1:
                        continue
                    target = child.targets[0]
                    if isinstance(target, ast.Name) and isinstance(child.value, ast.Call):
                        try:
                            producers[target.id] = ast.unparse(child.value.func)
                        except Exception:
                            producers[target.id] = "call"
                for child in ast.walk(dispatcher):
                    if not isinstance(child, ast.Return) or not isinstance(child.value, ast.Call):
                        continue
                    call = child.value
                    subscript = call.func
                    if not (
                        isinstance(subscript, ast.Subscript)
                        and isinstance(subscript.value, ast.Name)
                        and subscript.value.id == mapping_name
                        and len(call.args) >= 2
                        and all(isinstance(arg, ast.Name) for arg in call.args[:2])
                    ):
                        continue
                    left_name, right_name = call.args[0].id, call.args[1].id
                    if left_name not in producers or right_name not in producers:
                        continue
                    facts.append(
                        f"{candidate_id} active mapped-handler path: Issue operator `{operator}` "
                        f"maps `{mapping_name}[{operator!r}]` to `{handler_name}`; dispatcher "
                        f"`{dispatcher.name}` passes call-produced `{left_name}` and "
                        f"`{right_name}` into it. Therefore the handler's non-object fallback "
                        f"is reachable for nested composition even when surface operands are objects."
                    )
                    break
                if facts and facts[-1].startswith(f"{candidate_id} active mapped-handler path:"):
                    break
            if facts and facts[-1].startswith(f"{candidate_id} active mapped-handler path:"):
                break
    return facts


def issue_named_state_flow_facts(
    issue: str,
    functions: list[dict],
    bundle: object,
    repository: Path,
    visible_k: int,
) -> list[str]:
    """Find the unique producer of a self.field explicitly named by the Issue."""
    attributes = set(re.findall(r"\bself\.([A-Za-z_]\w*)\b", issue))
    if not attributes:
        return []
    accesses: dict[str, dict[str, list[tuple[str, int]]]] = {
        name: {"write": [], "read": []} for name in attributes
    }
    for function in functions[:max(1, visible_k)]:
        method_index = function.get("method_index")
        if not isinstance(method_index, int) or not 0 <= method_index < len(bundle.methods):
            continue
        method = bundle.methods[method_index]
        try:
            source = (repository / method.file).read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(source)
        except (OSError, SyntaxError, ValueError):
            continue
        nodes = [
            node for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and int(getattr(node, "lineno", -1)) == int(method.start)
        ]
        if not nodes:
            continue
        for node in ast.walk(nodes[0]):
            if not (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "self"
                and node.attr in attributes
            ):
                continue
            mode = "write" if isinstance(node.ctx, (ast.Store, ast.Del)) else "read"
            accesses[node.attr][mode].append(
                (str(function["function_id"]), int(getattr(node, "lineno", method.start)))
            )
    facts: list[str] = []
    for name in sorted(attributes):
        writers = sorted(set(accesses[name]["write"]))
        readers = sorted(set(accesses[name]["read"]))
        writer_ids = {value for value, _line in writers}
        reader_ids = {value for value, _line in readers} - writer_ids
        if len(writer_ids) != 1 or not reader_ids:
            continue
        writer_id = next(iter(writer_ids))
        writer_line = min(line for value, line in writers if value == writer_id)
        reader_text = ", ".join(sorted(reader_ids))
        facts.append(
            f"issue-named state producer: {writer_id} writes `self.{name}` at "
            f"L{writer_line}; {reader_text} read it. The Issue explicitly names "
            f"`self.{name}`, so compare its definition with its consumers."
        )
    return facts


def verified_card_discrepancy_facts(
    base_prompt: str,
    functions: list[dict],
    visible_k: int,
    issue: str,
) -> list[str]:
    """Expose strong discrepancies only for Issue-anchored candidates.

    A local missing branch is not a verified repair-site contradiction unless
    the Issue identifies that function/API.  Without this provenance check a
    generic helper can look locally incomplete for the reported input type and
    incorrectly displace the actual entry point.  Other audit rules (for
    example mapped-handler reachability) establish their own explicit path and
    are unaffected.
    """
    allowed = [str(function["function_id"]) for function in functions[:max(1, visible_k)]]
    cards: dict[str, str] = {}
    for line in base_prompt.splitlines():
        match = re.match(r"^(C\d+)\|", line)
        if match and match.group(1) in set(allowed):
            cards[match.group(1)] = line
    if not allowed or "strong_discrepancy=" in cards.get(allowed[0], ""):
        return []
    facts: list[str] = []
    for candidate_id in allowed[1:]:
        line = cards.get(candidate_id, "")
        match = re.search(
            r"strong_discrepancy=(.*?level=verified.*?)(?=\|exceptions=|\|local_calls=|$)",
            line,
        )
        if not match:
            continue
        function = next(
            (item for item in functions if str(item.get("function_id")) == candidate_id),
            None,
        )
        label = str((function or {}).get("label") or "")
        qualname = label.split("::", 1)[-1].split("(", 1)[0]
        leaf = qualname.rsplit(".", 1)[-1]
        owner_leaf = ".".join(qualname.split(".")[-2:])
        named = bool(
            (owner_leaf and re.search(rf"(?<!\w){re.escape(owner_leaf)}(?!\w)", issue))
            or (leaf and len(leaf) >= 4 and re.search(rf"(?<!\w){re.escape(leaf)}(?!\w)", issue))
        )
        fact = match.group(1).strip()
        rule_match = re.search(r"(?:^|;)rule=([^;|]+)", fact)
        rule = rule_match.group(1) if rule_match else ""
        # Missing-type/null-guard patterns are intrinsically open-world: a
        # helper may correctly reject the type because an upstream API owns
        # conversion. Require Issue/API provenance for those rules. In
        # contrast, a concrete namespace collision, operation order, state
        # assignment, or representation formatter is locally attributable.
        provenance_required = {
            "TYPE_DISPATCH",
            "GUARD_TYPE",
            "GUARD_NULL",
        }
        if rule in provenance_required and not named:
            continue
        facts.append(
            f"{candidate_id} has a verified static discrepancy while current "
            f"Top1 {allowed[0]} has none: {fact}"
        )
    return facts


def parse_function_ids(raw: str, expected: int, allowed: set[str]) -> tuple[list[str], dict | None]:
    payload = statement.parse_json_object(raw)
    values = payload.get("ranked_candidate_ids")
    if not isinstance(values, list):
        raise ValueError("ranked_candidate_ids is not a list")
    prefix = "F" if allowed and all(value.startswith("F") for value in allowed) else "C"
    result: list[str] = []
    for value in values:
        if prefix == "F":
            match = re.match(r"^F\s*0*(\d+)\s*$", str(value).strip(), re.IGNORECASE)
            candidate = f"F{int(match.group(1)):02d}" if match else None
            if candidate not in allowed:
                candidate = None
        else:
            candidate = statement.normalize_id(value, prefix, allowed)
        if candidate and candidate not in result:
            result.append(candidate)
    if not result:
        raise ValueError("model returned no valid function IDs")
    # Completing an omitted tail deterministically is safer than spending two
    # additional multimodal calls on a harmless formatting lapse.  The model's
    # expressed order is preserved and only unseen candidates are appended.
    for candidate in sorted(allowed):
        if candidate not in result:
            result.append(candidate)
        if len(result) == expected:
            break
    if len(result) != expected:
        raise ValueError(f"expected {expected} function IDs, got {result}")
    basis = payload.get("top1_basis")
    return result, basis if isinstance(basis, dict) else None


def rank_functions(
    client: OpenAI,
    model: str,
    prompt: str,
    images: list[Path],
    expected: int,
    allowed: set[str],
) -> tuple[list[str], dict | None, str, dict]:
    content: list[dict] = [{"type": "text", "text": prompt}]
    content.extend({
        "type": "image_url",
        "image_url": {"url": statement.data_url(path), "detail": "high"},
    } for path in images)
    usage_total: dict[str, int] = {}
    last_error: Exception | None = None
    for attempt in range(1, 4):
        raw, usage = statement.call_text_model(
            client, model, content, max_completion_tokens=max(1024, expected * 128)
        )
        for key, value in usage.items():
            if isinstance(value, (int, float)):
                usage_total[key] = usage_total.get(key, 0) + int(value)
        try:
            ranked, basis = parse_function_ids(raw, expected, allowed)
            return ranked, basis, raw, usage_total
        except Exception as exc:
            last_error = exc
            if attempt < 3:
                content = [*content, {
                    "type": "text",
                    "text": "FORMAT RETRY: output only the requested JSON with exact allowed function IDs.",
                }]
                time.sleep(attempt)
    raise RuntimeError(str(last_error))


def function_hits(
    ranked_ids: list[str], functions_by_id: dict[str, dict], gold: set[str]
) -> dict[str, int]:
    labels = [functions_by_id[value].get("label") for value in ranked_ids if value in functions_by_id]
    return {
        f"top{cutoff}": int(bool(set(labels[:cutoff]) & gold))
        for cutoff in (1, 3, 5, 10)
    }


def repeated_visual_audit(
    client: OpenAI,
    model: str,
    prompt: str,
    images: list[Path],
    expected: int,
    allowed: set[str],
    preliminary: list[str],
    repeats: int,
) -> tuple[list[str], dict | None, str, dict, list[list[str]]]:
    """Run sparse audit self-consistency and aggregate without hidden scores."""
    rankings: list[list[str]] = []
    bases: list[dict | None] = []
    raw_parts: list[str] = []
    usage_total: dict[str, int] = defaultdict(int)
    for repeat in range(max(1, repeats)):
        ranked, basis, raw, usage = rank_functions(
            client, model, prompt, images, expected, allowed,
        )
        rankings.append(ranked)
        bases.append(basis)
        raw_parts.append(f"AUDIT RUN {repeat + 1}\n{raw}")
        for key, value in usage.items():
            if isinstance(value, (int, float)):
                usage_total[key] += int(value)

    top_votes = Counter(ranking[0] for ranking in rankings if ranking)
    position = {candidate_id: index for index, candidate_id in enumerate(preliminary)}
    rrf = defaultdict(float)
    for ranking in rankings:
        for rank, candidate_id in enumerate(ranking, 1):
            rrf[candidate_id] += 1.0 / (10 + rank)
    winner = min(
        allowed,
        key=lambda candidate_id: (
            -top_votes.get(candidate_id, 0),
            -rrf.get(candidate_id, 0.0),
            position.get(candidate_id, 10_000),
            candidate_id,
        ),
    )
    remaining = sorted(
        allowed - {winner},
        key=lambda candidate_id: (
            -rrf.get(candidate_id, 0.0),
            position.get(candidate_id, 10_000),
            candidate_id,
        ),
    )
    final = [winner, *remaining]
    basis = next(
        (value for ranking, value in zip(rankings, bases) if ranking and ranking[0] == winner and value),
        None,
    )
    return final, basis, "\n\n".join(raw_parts), dict(usage_total), rankings


def main() -> int:
    args = parse_args()
    if args.omit_code_images and args.omit_candidate_relations:
        raise ValueError("Use the text-stage output for the both-inputs-removed ablation.")
    if (args.omit_code_images or args.omit_candidate_relations) and not (
        args.text_aligned_joint_prompt_v3 and args.codegraph_prompt_variant == "contract-path"
        and args.visual_mode == "source-context-audit"
    ):
        raise ValueError("Single-input ablations require source-context-audit and contract-path v3.")
    text_aligned_prompt = (
        args.text_aligned_joint_prompt
        or args.text_aligned_joint_prompt_v2
        or args.text_aligned_joint_prompt_v3
    )
    if args.graph_constraint_rerank and not args.blind_visual_rerank:
        raise ValueError("--graph-constraint-rerank requires --blind-visual-rerank")
    if args.joint_multimodal_rerank and not args.blind_visual_rerank:
        raise ValueError("--joint-multimodal-rerank requires --blind-visual-rerank")
    if args.joint_multimodal_rerank and not args.base_prompt_dir:
        raise ValueError("--joint-multimodal-rerank requires --base-prompt-dir")
    if text_aligned_prompt and not args.joint_multimodal_rerank:
        raise ValueError(
            "text-aligned joint prompts require --joint-multimodal-rerank"
        )
    if text_aligned_prompt and args.visual_mode != "source-context-audit":
        raise ValueError(
            "text-aligned joint prompts require --visual-mode source-context-audit"
        )
    if sum((
        args.text_aligned_joint_prompt,
        args.text_aligned_joint_prompt_v2,
        args.text_aligned_joint_prompt_v3,
    )) > 1:
        raise ValueError("text-aligned joint prompt variants are mutually exclusive")
    if (
        args.text_aligned_include_full_cards
        and not args.text_aligned_joint_prompt_v3
    ):
        raise ValueError(
            "--text-aligned-include-full-cards requires "
            "--text-aligned-joint-prompt-v3"
        )
    if args.joint_multimodal_rerank and args.graph_constraint_rerank:
        raise ValueError("joint multimodal and graph-constraint modes are exclusive")
    if args.structured_codegraph_rerank and not args.blind_visual_rerank:
        raise ValueError("--structured-codegraph-rerank requires --blind-visual-rerank")
    if args.structured_codegraph_rerank and args.visual_mode != "structured-codegraph":
        raise ValueError(
            "--structured-codegraph-rerank requires --visual-mode structured-codegraph"
        )
    if args.evidence_preserving_codegraph and not args.blind_visual_rerank:
        raise ValueError("--evidence-preserving-codegraph requires --blind-visual-rerank")
    if args.evidence_preserving_codegraph and args.visual_mode not in {
        "structured-codegraph", "source-context-audit"
    }:
        raise ValueError(
            "--evidence-preserving-codegraph requires structured-codegraph "
            "or source-context-audit visual mode"
        )
    if args.evidence_preserving_codegraph and not args.base_prompt_dir:
        raise ValueError("--evidence-preserving-codegraph requires --base-prompt-dir")
    if args.evidence_preserving_prompt_v2 and not args.evidence_preserving_codegraph:
        raise ValueError(
            "--evidence-preserving-prompt-v2 requires --evidence-preserving-codegraph"
        )
    if args.evidence_preserving_prompt_v3 and not args.evidence_preserving_codegraph:
        raise ValueError(
            "--evidence-preserving-prompt-v3 requires --evidence-preserving-codegraph"
        )
    if args.evidence_preserving_prompt_v4 and not args.evidence_preserving_codegraph:
        raise ValueError(
            "--evidence-preserving-prompt-v4 requires --evidence-preserving-codegraph"
        )
    if sum(
        bool(value) for value in (
            args.evidence_preserving_prompt_v2,
            args.evidence_preserving_prompt_v3,
            args.evidence_preserving_prompt_v4,
        )
    ) > 1:
        raise ValueError("evidence-preserving prompt V2, V3, and V4 are exclusive")
    if args.evidence_preserving_codegraph and (
        args.joint_multimodal_rerank or args.structured_codegraph_rerank
    ):
        raise ValueError("evidence-preserving codegraph is an exclusive rerank mode")
    if args.graph_grounded_top1_verify and not (
        args.blind_visual_rerank and args.audit_decision_mode == "top1-verify"
    ):
        raise ValueError(
            "--graph-grounded-top1-verify requires --blind-visual-rerank "
            "and --audit-decision-mode top1-verify"
        )
    function_rows = statement.read_jsonl(args.function_records)
    function_records = {row["instance_id"]: row for row in function_rows}
    stage1_records = {
        row["instance_id"]: row for row in statement.read_jsonl(args.stage1_records)
    }
    frame = statement.dataset_frame(args.dataset, "test", args.dataset_cache)
    dataset_rows = {str(row["instance_id"]): row for _, row in frame.iterrows()}
    requested = statement.read_instance_ids(args.instance_ids_file)
    instance_ids = [
        row["instance_id"] for row in function_rows
        if row["instance_id"] in stage1_records and row["instance_id"] in dataset_rows
    ]
    if requested is not None:
        instance_ids = [value for value in instance_ids if value in requested]
    if args.offset:
        instance_ids = instance_ids[args.offset:]
    if args.limit:
        instance_ids = instance_ids[:args.limit]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    client = None
    if not args.render_only:
        api_key = os.getenv("OPENAI_API_KEY")
        api_base = args.api_base_url or os.getenv("OPENAI_API_BASE") or os.getenv("OPENAI_BASE_URL")
        if not api_key or not api_base:
            raise RuntimeError("OPENAI_API_KEY and API base are required")
        client = OpenAI(
            api_key=api_key,
            base_url=api_base,
            timeout=180.0,
            max_retries=0,
            http_client=httpx.Client(timeout=180.0, trust_env=False),
        )

    records: list[dict] = []
    for position, instance_id in enumerate(instance_ids, 1):
        destination = args.output_dir / instance_id
        result_path = destination / "result.json"
        if args.resume and result_path.exists():
            saved = json.loads(result_path.read_text(encoding="utf-8"))
            if (
                not saved.get("error")
                and not saved.get("final_error")
                and (args.render_only or saved.get("ranked_candidate_ids"))
            ):
                records.append(saved)
                print(f"[{position}/{len(instance_ids)}] {instance_id} resumed", flush=True)
                continue
        destination.mkdir(parents=True, exist_ok=True)
        record: dict = {"instance_id": instance_id, "model": args.model}
        try:
            function_record = function_records[instance_id]
            stage1_record = stage1_records[instance_id]
            row = dataset_rows[instance_id]
            bundle = statement.load_bundle(args.graph_cache / f"{instance_id}.pkl.gz")
            repository = statement.ensure_checkout(
                str(row["repo"]), str(row["base_commit"]), args.repo_cache
            )
            functions, warnings = resolve_functions(
                function_record, stage1_record, args.candidate_source,
                args.function_candidate_k,
                candidate_labels_by_id=(
                    candidate_labels_from_base_prompt(
                        (args.base_prompt_dir / instance_id / "final_prompt.txt")
                        .read_text(encoding="utf-8", errors="replace")
                    )
                    if args.base_prompt_dir
                    and (args.base_prompt_dir / instance_id / "final_prompt.txt").exists()
                    else None
                ),
            )
            if text_aligned_prompt and len(functions) != args.function_candidate_k:
                raise ValueError(
                    "text-aligned source-context reranking requires exactly "
                    f"{args.function_candidate_k} functions, resolved {len(functions)}: "
                    + "; ".join(warnings)
                )
            model_functions = functions
            anonymous_to_real: dict[str, str] = {}
            if args.blind_visual_rerank:
                model_functions, anonymous_to_real = anonymize_functions_for_blind_visual(
                    instance_id, functions,
                )
            dependency_relations: list[dict] = []
            if (
                args.graph_constraint_rerank
                or args.joint_multimodal_rerank
                or args.structured_codegraph_rerank
                or args.evidence_preserving_codegraph
                or args.graph_grounded_top1_verify
                or args.graph_assisted_top1_verify
            ) and not args.omit_candidate_relations:
                dependency_relations = candidate_dependency_relations(
                    model_functions, bundle, repository=repository,
                    include_call_bridges=args.structured_codegraph_rerank,
                )
            contrast_facts: list[str] = []
            audit_visible_ids = [
                str(item["function_id"])
                for item in model_functions[
                    :max(1, args.visual_function_k or len(model_functions))
                ]
            ]
            audit_skipped = False
            if args.blind_visual_rerank:
                # The visual model always sees every anonymous Top10 candidate.
                # A balanced gate, when requested, is evaluated on the original
                # static records but its ranks/facts are retained only for the
                # experiment audit and are never included in the blind prompt.
                audit_visible_ids = [str(item["function_id"]) for item in model_functions]
                if args.blind_audit_gate == "balanced":
                    base_prompt_text = ""
                    if args.base_prompt_dir:
                        early_prompt_path = args.base_prompt_dir / instance_id / "final_prompt.txt"
                        if early_prompt_path.exists():
                            base_prompt_text = early_prompt_path.read_text(encoding="utf-8")
                    gate_limit = args.visual_function_k or len(functions)
                    paired_facts = paired_operand_asymmetry_facts(
                        functions, bundle, repository, gate_limit,
                    )
                    mapped_facts = mapped_handler_activation_facts(
                        str(row["problem_statement"]), functions, bundle,
                        repository, gate_limit, paired_facts,
                    )
                    state_facts = issue_named_state_flow_facts(
                        str(row["problem_statement"]), functions, bundle,
                        repository, gate_limit,
                    )
                    verified_facts = verified_card_discrepancy_facts(
                        base_prompt_text, functions, gate_limit,
                        str(row["problem_statement"]),
                    )
                    contrast_facts = [
                        *paired_facts, *mapped_facts, *verified_facts, *state_facts,
                    ]
                    ranking_fact, _ = balanced_ranking_conflict(functions)
                    if ranking_fact:
                        contrast_facts.append(ranking_fact)
                    audit_skipped = not contrast_facts
            elif args.visual_mode in {"codeocr-audit", "paper-bfr-audit", "source-context-audit"}:
                base_prompt_text = ""
                if args.base_prompt_dir:
                    early_prompt_path = args.base_prompt_dir / instance_id / "final_prompt.txt"
                    if early_prompt_path.exists():
                        base_prompt_text = early_prompt_path.read_text(encoding="utf-8")
                paired_facts = paired_operand_asymmetry_facts(
                    functions,
                    bundle,
                    repository,
                    args.visual_function_k or len(functions),
                )
                mapped_facts = mapped_handler_activation_facts(
                    str(row["problem_statement"]),
                    functions,
                    bundle,
                    repository,
                    args.visual_function_k or len(functions),
                    paired_facts,
                )
                state_facts = issue_named_state_flow_facts(
                    str(row["problem_statement"]),
                    functions,
                    bundle,
                    repository,
                    args.visual_function_k or len(functions),
                )
                verified_facts = verified_card_discrepancy_facts(
                    base_prompt_text,
                    functions,
                    args.visual_function_k or len(functions),
                    str(row["problem_statement"]),
                )
                contrast_facts = [*paired_facts, *mapped_facts, *verified_facts]
                if args.audit_gate != "verified":
                    contrast_facts.extend(state_facts)
                if args.audit_gate == "balanced":
                    ranking_fact, ranking_leaders = balanced_ranking_conflict(functions)
                    if ranking_fact:
                        contrast_facts.append(ranking_fact)
                    allowed_ids = {str(item["function_id"]) for item in functions}
                    preferred = [
                        str(functions[0]["function_id"]),
                        *[value for value in ranking_leaders if value in allowed_ids],
                        *audit_visible_ids,
                    ]
                    audit_visible_ids = list(dict.fromkeys(preferred))[
                        :max(1, args.visual_function_k or len(functions))
                    ]
                elif args.audit_gate == "verified":
                    allowed_ids = {str(item["function_id"]) for item in functions}
                    fact_ids = contrast_fact_candidate_ids(contrast_facts, allowed_ids)
                    # A verifier needs the incumbent and fact-backed
                    # challengers, not five extra rank leaders.  Extra
                    # candidates add visual/textual noise without being
                    # authorized to replace Top1.
                    preferred = [str(functions[0]["function_id"]), *fact_ids]
                    audit_visible_ids = list(dict.fromkeys(preferred))[
                        :max(1, args.visual_function_k or len(functions))
                    ]
                    # A fact about the existing Top1 is not an alternative
                    # repair location and therefore cannot authorize an audit.
                    audit_skipped = not any(
                        value != str(functions[0]["function_id"])
                        for value in fact_ids
                    )
                if args.audit_gate != "verified":
                    audit_skipped = not contrast_facts
            if audit_skipped:
                all_statements, selected_statements = [], []
            else:
                all_statements, selected_statements = statement.build_statement_candidates(
                    bundle, repository, model_functions, str(row["problem_statement"]),
                    args.statement_k, args.max_statements_per_function,
                )
                if args.blind_visual_rerank:
                    # Statement selection above used an equal function prior.
                    # Assign only the hash-derived anonymous display order now.
                    display_rank = {
                        str(item["function_id"]): position
                        for position, item in enumerate(model_functions, 1)
                    }
                    for candidate in all_statements:
                        candidate.function_rank = display_rank[str(candidate.function_id)]
            visual_statements = all_statements
            if args.visual_function_k > 0:
                visual_statements = [
                    item for item in all_statements
                    if str(item.function_id) in set(audit_visible_ids)
                ]
            if audit_skipped:
                images = []
            elif args.visual_mode == "paper-bfr-audit":
                images = statement.render_paper_bfr_function_panels(
                    visual_statements,
                    bundle,
                    repository,
                    destination / "images",
                    functions_per_image=args.compact_functions_per_image,
                    anchors_per_function=args.compact_anchors_per_function,
                    patch_size=args.compact_patch_size,
                    visual_token_budget=args.visual_token_budget,
                    complete_signatures=(
                        args.audit_decision_mode == "top1-verify"
                        or args.blind_visual_rerank
                    ),
                )
            elif args.visual_mode == "source-context-audit":
                images = [] if args.omit_code_images else statement.render_source_context_function_panels(
                    visual_statements,
                    bundle,
                    repository,
                    destination / "images",
                    functions_per_image=args.compact_functions_per_image,
                    anchors_per_function=args.compact_anchors_per_function,
                    patch_size=args.compact_patch_size,
                    visual_token_budget=args.visual_token_budget,
                )
                if (
                    args.evidence_preserving_codegraph
                    or text_aligned_prompt
                ) and dependency_relations:
                    relation_renderer = (
                        render_candidate_relation_topology
                        if text_aligned_prompt
                        else render_candidate_relation_overview
                    )
                    images = [
                        relation_renderer(
                            [str(item["function_id"]) for item in model_functions],
                            dependency_relations,
                            destination / "images",
                            candidate_labels={
                                str(item["function_id"]): str(item.get("label", ""))
                                for item in model_functions
                            },
                            **(
                                {"patch_size": args.compact_patch_size}
                                if relation_renderer is render_candidate_relation_overview
                                else {}
                            ),
                        ),
                        *images,
                    ]
            elif args.visual_mode == "structured-codegraph":
                images = statement.render_structured_code_graph_panels(
                    visual_statements,
                    bundle,
                    repository,
                    destination / "images",
                    issue=str(row["problem_statement"]),
                    functions_per_image=args.compact_functions_per_image,
                    anchors_per_function=args.compact_anchors_per_function,
                    patch_size=args.compact_patch_size,
                    visual_token_budget=args.visual_token_budget,
                    defect_owner_anchors=args.codegraph_defect_owner,
                )
                if dependency_relations:
                    images = [
                        render_candidate_relation_overview(
                            [str(item["function_id"]) for item in model_functions],
                            dependency_relations,
                            destination / "images",
                            patch_size=args.compact_patch_size,
                            candidate_labels={
                                str(item["function_id"]): str(item.get("label", ""))
                                for item in model_functions
                            },
                        ),
                        *images,
                    ]
            elif args.visual_mode in {"codeocr-bfr", "codeocr-audit"}:
                images = statement.render_codeocr_bfr_function_panels(
                    visual_statements,
                    bundle,
                    repository,
                    destination / "images",
                    functions_per_image=args.compact_functions_per_image,
                    anchors_per_function=args.compact_anchors_per_function,
                    patch_size=args.compact_patch_size,
                )
            elif args.visual_mode in {"compact", "relational"}:
                images = statement.render_compact_function_panels(
                    all_statements,
                    bundle,
                    repository,
                    destination / "images",
                    functions_per_image=args.compact_functions_per_image,
                    anchors_per_function=args.compact_anchors_per_function,
                    patch_size=args.compact_patch_size,
                    relation_aware=args.visual_mode == "relational",
                    issue=str(row["problem_statement"]),
                )
            else:
                images = statement.render_panels(
                    selected_statements, bundle, repository, destination / "images",
                    args.image_width, args.max_image_height,
                )
            output_size = min(args.output_size, len(functions))
            if args.blind_visual_rerank:
                real_to_anonymous = {
                    real_id: anonymous_id
                    for anonymous_id, real_id in anonymous_to_real.items()
                }
                incumbent_anonymous_id = real_to_anonymous[str(functions[0]["function_id"])]
                preliminary_anonymous_order = [
                    real_to_anonymous[str(item["function_id"])] for item in functions
                    if str(item["function_id"]) in real_to_anonymous
                ]
                if args.evidence_preserving_codegraph:
                    text_top1_reason = ""
                    if (
                        args.evidence_preserving_prompt_v2
                        or args.evidence_preserving_prompt_v3
                        or args.evidence_preserving_prompt_v4
                    ):
                        basis = function_record.get("final_top1_basis") or {}
                        text_top1_reason = str(basis.get("reason") or "").strip()
                        real_to_anonymous = {
                            real_id: anonymous_id
                            for anonymous_id, real_id in anonymous_to_real.items()
                        }
                        for real_id, anonymous_id in sorted(
                            real_to_anonymous.items(), key=lambda item: -len(item[0])
                        ):
                            text_top1_reason = re.sub(
                                rf"\b{re.escape(real_id)}\b",
                                anonymous_id,
                                text_top1_reason,
                            )
                    prompt = build_evidence_preserving_codegraph_prompt(
                        str(row["problem_statement"])[:args.issue_chars],
                        anonymous_to_real,
                        preliminary_anonymous_order,
                        dependency_relations,
                        output_size,
                        visual_mode=args.visual_mode,
                        text_top1_reason=text_top1_reason,
                        conservative_wording=args.evidence_preserving_prompt_v2,
                        balanced_wording=args.evidence_preserving_prompt_v3,
                        evidence_baseline_wording=args.evidence_preserving_prompt_v4,
                    )
                elif args.structured_codegraph_rerank:
                    base_prompt_path = args.base_prompt_dir / instance_id / "final_prompt.txt"
                    if not base_prompt_path.exists():
                        raise FileNotFoundError(f"missing text prompt: {base_prompt_path}")
                    prompt = build_structured_codegraph_prompt(
                        str(row["problem_statement"])[:args.issue_chars],
                        base_prompt_path.read_text(encoding="utf-8"),
                        anonymous_to_real,
                        preliminary_anonymous_order,
                        dependency_relations,
                        output_size,
                        defect_owner_mode=args.codegraph_defect_owner,
                    )
                elif args.joint_multimodal_rerank:
                    base_prompt_path = args.base_prompt_dir / instance_id / "final_prompt.txt"
                    if not base_prompt_path.exists():
                        raise FileNotFoundError(f"missing text prompt: {base_prompt_path}")
                    if text_aligned_prompt:
                        basis = function_record.get("final_top1_basis") or {}
                        text_top1_reason = str(basis.get("reason") or "").strip()
                        for real_id, anonymous_id in sorted(
                            real_to_anonymous.items(), key=lambda item: -len(item[0])
                        ):
                            text_top1_reason = re.sub(
                                rf"\b{re.escape(real_id)}\b",
                                anonymous_id,
                                text_top1_reason,
                            )
                        prompt_base = ablate_text_aligned_card_fields(
                            base_prompt_path.read_text(encoding="utf-8"),
                            args.text_aligned_card_ablation,
                        )
                        if args.without_function_text_reranking:
                            prompt = build_fusion_top10_joint_prompt(
                                str(row["problem_statement"])[:args.issue_chars],
                                prompt_base,
                                anonymous_to_real,
                                preliminary_anonymous_order,
                                dependency_relations,
                                output_size,
                                include_full_cards=args.text_aligned_include_full_cards,
                                codegraph_prompt_variant=args.codegraph_prompt_variant,
                            )
                        else:
                            prompt = build_text_aligned_joint_prompt(
                                str(row["problem_statement"])[:args.issue_chars],
                                prompt_base,
                                anonymous_to_real,
                                preliminary_anonymous_order,
                                dependency_relations,
                                output_size,
                                text_top1_reason,
                                comparative_v2=args.text_aligned_joint_prompt_v2,
                                autonomous_v3=args.text_aligned_joint_prompt_v3,
                                omit_relations=args.omit_candidate_relations,
                                omit_code_images=args.omit_code_images,
                                include_full_cards=args.text_aligned_include_full_cards,
                                legacy_decision_reason=args.text_aligned_v3_legacy_decision_reason,
                                codegraph_prompt_variant=args.codegraph_prompt_variant,
                            )
                    else:
                        prompt = build_joint_multimodal_prompt(
                            str(row["problem_statement"])[:args.issue_chars],
                            base_prompt_path.read_text(encoding="utf-8"),
                            anonymous_to_real,
                            dependency_relations,
                            output_size,
                        )
                elif args.graph_constraint_rerank:
                    prompt = build_graph_constraint_prompt(
                        str(row["problem_statement"])[:args.issue_chars],
                        [str(item["function_id"]) for item in model_functions],
                        dependency_relations,
                    )
                elif args.audit_decision_mode == "top1-verify":
                    prompt = build_blind_top1_verification_prompt(
                        str(row["problem_statement"])[:args.issue_chars],
                        [str(item["function_id"]) for item in model_functions],
                        incumbent_anonymous_id,
                        dependency_relations if (
                            args.graph_grounded_top1_verify
                            or args.graph_assisted_top1_verify
                        ) else None,
                        require_graph_path=args.graph_grounded_top1_verify,
                    )
                else:
                    prompt = build_blind_visual_rerank_prompt(
                        str(row["problem_statement"])[:args.issue_chars],
                        [str(item["function_id"]) for item in model_functions],
                        output_size,
                    )
            elif args.base_prompt_dir:
                base_prompt_path = args.base_prompt_dir / instance_id / "final_prompt.txt"
                if not base_prompt_path.exists():
                    raise FileNotFoundError(f"missing V8 prompt: {base_prompt_path}")
                if args.visual_mode in {"codeocr-audit", "paper-bfr-audit", "source-context-audit"}:
                    if args.audit_decision_mode == "top1-verify":
                        prompt = build_top1_verification_prompt(
                            str(row["problem_statement"])[:args.issue_chars],
                            base_prompt_path.read_text(encoding="utf-8"),
                            functions,
                            contrast_facts,
                            audit_visible_ids,
                        )
                    else:
                        prompt = build_codeocr_audit_prompt(
                            str(row["problem_statement"])[:args.issue_chars],
                            base_prompt_path.read_text(encoding="utf-8"),
                            functions,
                            args.visual_function_k or len(functions),
                            contrast_facts,
                            audit_visible_ids,
                        )
                elif args.visual_mode == "codeocr-bfr":
                    prompt = augment_codeocr_bfr_prompt(
                        base_prompt_path.read_text(encoding="utf-8"),
                        functions,
                        output_size,
                    )
                else:
                    prompt = augment_base_prompt(
                        base_prompt_path.read_text(encoding="utf-8"),
                        functions,
                        all_statements,
                        selected_statements,
                        output_size,
                        args.cross_function_links,
                        args.visual_mode,
                    )
            else:
                prompt = build_prompt(
                    str(row["problem_statement"])[:args.issue_chars],
                    functions, selected_statements, output_size,
                )
            if args.review_contract == "stable-v1":
                if not (args.blind_visual_rerank and text_aligned_prompt and args.base_prompt_dir
                        and args.text_aligned_include_full_cards and args.audit_decision_mode == "rank-all"
                        and not args.graph_constraint_rerank):
                    raise ValueError("stable-v1 requires anonymized rank-all text-aligned review, complete cards, and saved base prompts")
                from stable_review_contract import build_stable_prompt, SYSTEM_PROMPT
                reference = (args.base_prompt_dir / instance_id / "final_prompt.txt").read_text(encoding="utf-8")
                relation_ids = [item["relation_id"] for item in dependency_relations if item.get("relation_id")]
                prompt, contract_audit = build_stable_prompt(prompt, anonymous_to_real, reference, relation_ids)
                (destination / "review_system_prompt.txt").write_text(SYSTEM_PROMPT, encoding="utf-8")
                (destination / "review_contract_audit.json").write_text(json.dumps(contract_audit, ensure_ascii=False, indent=2), encoding="utf-8")
            (destination / "function_visual_prompt.txt").write_text(prompt, encoding="utf-8")
            ranked_ids = [str(item["function_id"]) for item in functions[:output_size]]
            basis = None
            raw = None
            usage: dict = {}
            audit_rankings: list[list[str]] = []
            error = None
            if not args.render_only and client is not None and output_size and not audit_skipped:
                try:
                    if args.blind_visual_rerank:
                        if args.graph_constraint_rerank:
                            real_to_anonymous = {
                                real_id: anonymous_id
                                for anonymous_id, real_id in anonymous_to_real.items()
                            }
                            preliminary_anonymous_order = [
                                real_to_anonymous[value] for value in ranked_ids
                            ]
                            anonymous_ranked, basis, raw, usage = rerank_with_graph_constraints(
                                client,
                                args.model,
                                prompt,
                                images,
                                preliminary_anonymous_order,
                                model_functions,
                                dependency_relations,
                            )
                        elif args.audit_decision_mode == "top1-verify":
                            real_to_anonymous = {
                                real_id: anonymous_id
                                for anonymous_id, real_id in anonymous_to_real.items()
                            }
                            preliminary_anonymous_order = [
                                real_to_anonymous[value] for value in ranked_ids
                            ]
                            anonymous_ranked, basis, raw, usage = verify_blind_top1_with_model(
                                client,
                                args.model,
                                prompt,
                                images,
                                preliminary_anonymous_order,
                                model_functions,
                                dependency_relations if (
                                    args.graph_grounded_top1_verify
                                    or args.graph_assisted_top1_verify
                                ) else None,
                                require_graph_path=args.graph_grounded_top1_verify,
                            )
                        else:
                            review_ranker = rank_functions
                            if args.review_contract == "stable-v1":
                                from stable_review_contract import rank_functions_structured
                                review_ranker = rank_functions_structured
                            anonymous_ranked, basis, raw, usage = review_ranker(
                                client,
                                args.model,
                                prompt,
                                images,
                                output_size,
                                set(anonymous_to_real),
                            )
                        ranked_ids = [anonymous_to_real[value] for value in anonymous_ranked]
                        if isinstance(basis, dict) and basis.get("candidate_id") in anonymous_to_real:
                            basis = dict(basis)
                            basis["anonymous_candidate_id"] = basis["candidate_id"]
                            basis["candidate_id"] = anonymous_to_real[basis["candidate_id"]]
                        audit_rankings = [ranked_ids]
                    elif args.visual_mode in {"codeocr-audit", "paper-bfr-audit"}:
                        if args.audit_decision_mode == "top1-verify":
                            ranked_ids, basis, raw, usage = verify_top1_with_model(
                                client,
                                args.model,
                                prompt,
                                images,
                                ranked_ids,
                                functions,
                                audit_visible_ids,
                                contrast_facts,
                            )
                            audit_rankings = [ranked_ids]
                        else:
                            ranked_ids, basis, raw, usage, audit_rankings = repeated_visual_audit(
                                client,
                                args.model,
                                prompt,
                                images,
                                output_size,
                                {str(item["function_id"]) for item in functions},
                                ranked_ids,
                                args.audit_repeats,
                            )
                    else:
                        ranked_ids, basis, raw, usage = rank_functions(
                            client, args.model, prompt, images, output_size,
                            {str(item["function_id"]) for item in functions},
                        )
                except Exception as exc:
                    if args.review_contract == "stable-v1":
                        raw = getattr(exc, "raw_response", raw)
                        usage = getattr(exc, "usage", usage)
                    error = f"{type(exc).__name__}: {exc}"
            if raw is not None:
                (destination / "function_visual_response.txt").write_text(raw, encoding="utf-8")
            functions_by_id = {str(item["function_id"]): item for item in functions}
            gold = set(function_record.get("gold_methods", []))
            hits = function_hits(ranked_ids, functions_by_id, gold)
            record.update({
                "candidate_source": args.candidate_source,
                "candidate_function_ids": list(functions_by_id),
                "candidate_function_labels": [item.get("label") for item in functions],
                "statement_candidate_count": len(selected_statements),
                "image_count": len(images),
                "omit_code_images": args.omit_code_images,
                "visual_mode": args.visual_mode,
                "visual_token_budget": (
                    args.visual_token_budget
                    if args.visual_mode in {
                        "paper-bfr-audit", "source-context-audit", "structured-codegraph"
                    }
                    else None
                ),
                "visual_audit_skipped": audit_skipped,
                "audit_gate": args.audit_gate,
                "effective_audit_gate": (
                    args.blind_audit_gate if args.blind_visual_rerank else args.audit_gate
                ),
                "audit_decision_mode": args.audit_decision_mode,
                "blind_visual_rerank": args.blind_visual_rerank,
                "review_contract": args.review_contract,
                "graph_constraint_rerank": args.graph_constraint_rerank,
                "joint_multimodal_rerank": args.joint_multimodal_rerank,
                "text_aligned_joint_prompt": args.text_aligned_joint_prompt,
                "text_aligned_joint_prompt_v2": args.text_aligned_joint_prompt_v2,
                "text_aligned_joint_prompt_v3": args.text_aligned_joint_prompt_v3,
                "text_aligned_include_full_cards": args.text_aligned_include_full_cards,
                "text_aligned_card_ablation": args.text_aligned_card_ablation,
                "text_aligned_v3_legacy_decision_reason": args.text_aligned_v3_legacy_decision_reason,
                "without_function_text_reranking": args.without_function_text_reranking,
                "codegraph_prompt_variant": args.codegraph_prompt_variant,
                "structured_codegraph_rerank": args.structured_codegraph_rerank,
                "codegraph_defect_owner": args.codegraph_defect_owner,
                "evidence_preserving_codegraph": args.evidence_preserving_codegraph,
                "evidence_preserving_prompt_v4": args.evidence_preserving_prompt_v4,
                "omit_candidate_relations": args.omit_candidate_relations,
                "graph_grounded_top1_verify": args.graph_grounded_top1_verify,
                "graph_assisted_top1_verify": args.graph_assisted_top1_verify,
                "blind_audit_gate": args.blind_audit_gate,
                "anonymous_to_real": anonymous_to_real,
                "dependency_relations": dependency_relations,
                "audit_visible_ids": audit_visible_ids,
                "contrast_facts": contrast_facts,
                "audit_repeats": args.audit_repeats if not audit_skipped else 0,
                "audit_rankings": audit_rankings,
                "warnings": warnings,
                "ranked_candidate_ids": ranked_ids,
                "ranked_function_labels": [functions_by_id[value].get("label") for value in ranked_ids],
                "gold_methods": sorted(gold),
                "top1_basis": basis,
                "final_error": error,
                "input_tokens": int(usage.get("prompt_tokens", 0)),
                "output_tokens": int(usage.get("completion_tokens", 0)),
                "total_tokens": int(usage.get("total_tokens", 0)),
                **hits,
            })
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
        result_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        records.append(record)
        (args.output_dir / "records.jsonl").write_text(
            "\n".join(json.dumps(item, ensure_ascii=False) for item in records) + "\n",
            encoding="utf-8",
        )
        print(
            f"[{position}/{len(instance_ids)}] {instance_id} "
            f"top1={record.get('top1', 0)} images={record.get('image_count', 0)} "
            f"tokens={record.get('total_tokens', 0)} error={bool(record.get('error') or record.get('final_error'))}",
            flush=True,
        )

    # A resume-only pass may skip the per-instance write at the bottom of the
    # loop. Always rebuild the aggregate file from the complete in-memory list
    # so retrying one late failure cannot truncate records.jsonl.
    (args.output_dir / "records.jsonl").write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in records) + "\n",
        encoding="utf-8",
    )
    evaluable = [record for record in records if record.get("gold_methods")]
    summary = {
        "version": (
            "function-v8-plus-statement-visual-v1"
            if args.base_prompt_dir
            else "function-statement-visual-rerank-v1"
        ),
        "base_prompt_dir": str(args.base_prompt_dir) if args.base_prompt_dir else None,
        "dataset": args.dataset,
        "visual_mode": args.visual_mode,
        "audit_gate": args.audit_gate,
        "effective_audit_gate": (
            args.blind_audit_gate if args.blind_visual_rerank else args.audit_gate
        ),
        "audit_decision_mode": args.audit_decision_mode,
        "blind_visual_rerank": args.blind_visual_rerank,
        "graph_constraint_rerank": args.graph_constraint_rerank,
        "joint_multimodal_rerank": args.joint_multimodal_rerank,
        "text_aligned_joint_prompt": args.text_aligned_joint_prompt,
        "text_aligned_joint_prompt_v2": args.text_aligned_joint_prompt_v2,
        "text_aligned_joint_prompt_v3": args.text_aligned_joint_prompt_v3,
        "text_aligned_include_full_cards": args.text_aligned_include_full_cards,
        "text_aligned_card_ablation": args.text_aligned_card_ablation,
        "text_aligned_v3_legacy_decision_reason": args.text_aligned_v3_legacy_decision_reason,
        "without_function_text_reranking": args.without_function_text_reranking,
        "codegraph_prompt_variant": args.codegraph_prompt_variant,
        "structured_codegraph_rerank": args.structured_codegraph_rerank,
        "codegraph_defect_owner": args.codegraph_defect_owner,
        "evidence_preserving_codegraph": args.evidence_preserving_codegraph,
        "evidence_preserving_prompt_v4": args.evidence_preserving_prompt_v4,
        "omit_candidate_relations": args.omit_candidate_relations,
        "blind_audit_gate": args.blind_audit_gate,
        "compact_anchors_per_function": args.compact_anchors_per_function,
        "visual_token_budget": args.visual_token_budget,
        "instances": len(records),
        "evaluable_instances": len(evaluable),
        "candidate_source": args.candidate_source,
        "function_candidate_k": args.function_candidate_k,
        "statement_k": args.statement_k,
        "output_size": args.output_size,
        "model": args.model,
        "errors": sum(bool(record.get("error") or record.get("final_error")) for record in records),
        "average_image_count": sum(record.get("image_count", 0) for record in records) / max(1, len(records)),
        "average_total_tokens": sum(record.get("total_tokens", 0) for record in records) / max(1, len(records)),
    }
    for cutoff in (1, 3, 5, 10):
        hits = sum(int(record.get(f"top{cutoff}", 0)) for record in evaluable)
        summary[f"top{cutoff}"] = hits
        summary[f"accuracy_top{cutoff}"] = hits / len(evaluable) if evaluable else 0.0
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
