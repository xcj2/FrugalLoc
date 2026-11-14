"""Rank every function in the file-level Top10 scope.

This is the full-ranking counterpart of ``run_function_rrf_v6.py`` (the
historical V7 runner).  The file-level Top10 is the only hard scope boundary;
there is no function candidate-pool cutoff.  Every function in those files
gets a V5 structural rank and an Issue-semantic rank, and the complete set is
ordered with the same two-channel RRF rule.

The old runner is intentionally left unchanged so that the historical
80-function experiment remains reproducible.  ``--reuse-output-dir`` can point
at that run: the saved ``seed_response.txt`` files are reused and no new LLM
requests are made.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
from collections import Counter
from pathlib import Path

import httpx
from openai import OpenAI

from probe_llm_behavior_seeds_v1 import MODEL, ast_documents, identifier_terms, prompt
from run_function_rrf_v6 import rare_symbol_matches
from swebench_multilevel_retrieval_v25 import _bm25
from swebench_program_graph_v11 import load_bundle
from swebench_stage1_function_responsibility_v4 import _file_top_indices
from swebench_stage1_graph_router_v22 import build_method_adjacency
from swebench_stage1_integrated_llm_v20 import call_model, compact_issue, evidence_token_sets, parse_evidence
from swebench_stage1_statement_v16 import GENERIC_QUERY
from swebench_stage1_program_graph_v11 import gold_labels
from swebench_patch_mapping_v2 import gold_labels_contextual
from swebench_static_stage1 import dataset_frame, ensure_checkout, extract_issue_signals
from swebench_type_responsibility_graph_v5 import build_function_typegraph_v5
from swebench_function_behavior_v2 import (
    behavior_direct_anchors,
    behavior_query_tokens,
    build_behavior_profiles,
)
from swebench_function_local_statement_v1 import local_statement_method_scores, statement_documents
from swebench_interprocedural_graph_v1 import build_interprocedural_graph, semantic_neighbor_support


RRF_OFFSET = 10
CUTOFFS = (1, 3, 5, 10, 20, 30, 50, 80, 100, 200)

# These are deliberately small additions to the historical RRF score.  The
# default ``rrf`` preset is exactly the old V7 rule; the other presets are
# opt-in experiments so that old output directories remain reproducible.
FUSION_PRESETS = {
    "rrf": (0.0, 0.0, 0.0, 0.0),
    # A small score-aware term restores some of the BM25 margin that pure RRF
    # discards.  Exact/identity symbol matches are bounded bonuses rather than
    # hard promotions, so a common identifier cannot dominate the whole file.
    "score-anchor": (0.005, 0.003, 0.006, 0.0),
    # Issue-conditioned local behavior is a soft prior.  It is not a third
    # hard candidate lane and therefore cannot evict all semantically relevant
    # functions merely because they contain ``return`` or ``if``.
    "typed-behavior": (0.0, 0.002, 0.004, 0.010),
    "score-anchor-behavior": (0.005, 0.003, 0.006, 0.010),
}

BEHAVIOR_TAG_WEIGHTS = {
    "exception": {
        "raise": 3.0,
        "error_handler": 1.5,
        "try": 0.5,
    },
    "wrong_return": {
        "return_call": 2.5,
        "transform": 2.0,
        "return_value": 1.0,
        "format_output": 0.5,
    },
    "missing_state": {
        "state_write": 3.0,
        "mutate": 2.0,
        "update": 1.5,
        "write": 1.0,
    },
    "predicate": {
        "condition": 2.0,
        "compare": 2.0,
        "guard": 1.0,
        "branch": 0.5,
    },
    "type_shape": {
        "type_check": 3.0,
        "convert": 2.0,
        "constructor": 1.0,
        "shape": 1.0,
    },
}

# High-precision lexical cues used only to audit a disagreement with the
# single behavior label extracted from the Issue.  The fallback is opt-in and
# never replaces a matching primary label.
BEHAVIOR_MODE_PATTERNS = {
    "exception": (
        r"\btraceback\b", r"\bexception\b", r"\braises?\b", r"\bcrash(?:es|ed|ing)?\b",
    ),
    "wrong_return": (
        r"\breturns?\b", r"\breturned\b", r"\boutput\b", r"\brender(?:s|ed|ing)?\b",
        r"\bserializ(?:e|es|ed|ation)\b",
    ),
    "missing_state": (
        r"\bupdat(?:e|es|ed|ing)\b", r"\bpersist(?:s|ed|ing|ence)?\b",
        r"\bpreserv(?:e|es|ed|ing)\b", r"\bdata loss\b", r"\bstate\b",
        r"\bstor(?:e|es|ed|ing)\b", r"\bsav(?:e|es|ed|ing)\b",
    ),
    "predicate": (
        r"\bcondition(?:al)?\b", r"\bpredicate\b", r"\bvalidat(?:e|es|ed|ion)\b",
        r"\bguard\b", r"\bfilter(?:s|ed|ing)?\b", r"\bempty\b",
    ),
    "type_shape": (
        r"\bdtype\b", r"\bshape\b", r"\bscalar\b", r"\barray\b",
        r"\bcast(?:s|ed|ing)?\b", r"\bconvert(?:s|ed|ing)?\b", r"\bconversion\b",
        r"\bencod(?:e|es|ed|ing)\b", r"\bdecod(?:e|es|ed|ing)\b",
    ),
}

# A relation is not just a one-hop distance.  These are deliberately small
# mode-conditioned priors used only when explicitly enabled; the default V7
# path remains relation-agnostic.  The forward direction is the edge leaving
# a direct/static anchor, while a reverse edge receives a conservative decay.
RELATION_WEIGHTS = {
    "exception": {
        "callees": 1.00,
        "overrides": 0.80,
        "data_producers": 0.45,
        "callers": 0.20,
        "data_consumers": 0.10,
        "same_class": 0.05,
    },
    "wrong_return": {
        "callees": 1.00,
        "data_producers": 0.80,
        "overrides": 0.70,
        "callers": 0.20,
        "data_consumers": 0.15,
        "same_class": 0.05,
    },
    "missing_state": {
        "data_producers": 1.00,
        "callees": 0.65,
        "overrides": 0.55,
        "callers": 0.15,
        "data_consumers": 0.10,
        "same_class": 0.05,
    },
    "predicate": {
        "callees": 0.85,
        "overrides": 0.75,
        "data_producers": 0.45,
        "callers": 0.20,
        "data_consumers": 0.10,
        "same_class": 0.05,
    },
    "type_shape": {
        "callees": 0.95,
        "overrides": 0.80,
        "data_producers": 0.70,
        "callers": 0.20,
        "data_consumers": 0.10,
        "same_class": 0.05,
    },
}


def read_rows(path: Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("instance_id"):
            rows[str(row["instance_id"])] = row
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--dataset",
        default="SWE-bench/SWE-bench_Lite",
        help="Dataset used to select instances; defaults to SWE-bench Lite.",
    )
    parser.add_argument(
        "--file-records",
        type=Path,
        default=Path("runs/file/records.jsonl"),
    )
    parser.add_argument(
        "--reuse-output-dir",
        type=Path,
        action="append",
        help="Existing per-instance outputs containing seed_response.txt; avoids new API calls.",
    )
    parser.add_argument("--graph-cache", type=Path, default=Path(".cache/frugalloc/graphs"))
    parser.add_argument("--repo-cache", type=Path, default=Path(".cache/frugalloc/repos"))
    parser.add_argument("--dataset-cache", type=Path, default=Path(".cache/frugalloc/datasets"))
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--api-base-url")
    parser.add_argument("--file-topk", type=int, default=10)
    parser.add_argument(
        "--bypass-file-hierarchy",
        action="store_true",
        help=(
            "Ablation: rank every repository function directly. Disable the "
            "File TopK boundary, file-local RRF, parent-file prior, and the "
            "file-conditioned hierarchical reranking step."
        ),
    )
    parser.add_argument("--rrf-offset", type=int, default=RRF_OFFSET)
    parser.add_argument(
        "--ranking-architecture",
        choices=(
            "legacy",
            "smooth-v1",
            "hierarchical-v2",
            "hierarchical-compact-v1",
            "hierarchical-compact-v2",
        ),
        default="legacy",
        help=(
            "legacy preserves the historical weighted fusion; smooth-v1 uses "
            "one unified direct-relevance rank followed by one directed graph propagation; "
            "hierarchical-v2 preserves the validated relevance score and applies one "
            "balanced file-conditioned ranking step; hierarchical-compact-v1 keeps "
            "the same hierarchy but reduces the relevance adjustments to exact "
            "symbols, AST code operations, and the parent-file prior; "
            "hierarchical-compact-v2 preserves those channels and recalibrates "
            "only the parent-file prior for the compact five-channel file rank."
        ),
    )
    parser.add_argument(
        "--graph-propagation-strength",
        type=float,
        default=0.02,
        help="Directed graph propagation strength for --ranking-architecture smooth-v1.",
    )
    parser.add_argument(
        "--file-local-rrf",
        action="store_true",
        help=(
            "Blend the global V5/semantic RRF with the corresponding ranks "
            "inside each File Top10 file. This reduces domination by files "
            "that contain many functions while preserving the global lanes."
        ),
    )
    parser.add_argument(
        "--file-local-rrf-offset",
        type=int,
        default=5,
        help="RRF offset for within-file ranks (used only with --file-local-rrf).",
    )
    parser.add_argument(
        "--fusion-mode",
        choices=tuple(FUSION_PRESETS),
        default="rrf",
        help="Opt-in score/anchor/behavior fusion; default preserves V7 RRF.",
    )
    parser.add_argument("--semantic-score-weight", type=float)
    parser.add_argument("--exact-symbol-weight", type=float)
    parser.add_argument("--identity-symbol-weight", type=float)
    parser.add_argument("--behavior-weight", type=float)
    parser.add_argument(
        "--file-prior-weight",
        type=float,
        default=0.0,
        help="Optional weak prior from the file-level rank inside File Top10.",
    )
    parser.add_argument(
        "--relation-weight",
        type=float,
        default=0.0,
        help="Optional Issue-mode relation-direction prior; zero preserves V7.",
    )
    parser.add_argument(
        "--issue-score-weight",
        type=float,
        default=0.0,
        help="Optional weak BM25 score from raw Issue identifiers/text.",
    )
    parser.add_argument(
        "--local-statement-weight",
        type=float,
        default=0.0,
        help=(
            "Optional weak max-statement BM25 score using the existing compact "
            "Issue evidence; zero preserves the frozen coarse rank."
        ),
    )
    parser.add_argument(
        "--semantic-neighbor-weight",
        type=float,
        default=0.0,
        help=(
            "Optional typed-graph support received from semantically related "
            "neighboring functions. Zero preserves the frozen coarse rank."
        ),
    )
    parser.add_argument(
        "--module-interface-anchors",
        action="store_true",
        help="Experimental module-API to same-leaf class implementation anchors.",
    )
    parser.add_argument(
        "--v5-rank-mode",
        choices=("sampling-order", "responsibility-first"),
        default="sampling-order",
    )
    parser.add_argument(
        "--candidate-pool-mode",
        choices=("round-robin", "causal-first"),
        default="round-robin",
    )
    parser.add_argument("--missing-argument-anchors", action="store_true")
    parser.add_argument(
        "--interprocedural-graph-v1",
        action="store_true",
        help=(
            "Complete receiver-typed calls, qualified override chains, "
            "higher-order callable references, and argument/return/field "
            "flows inside File Top10. Disabled by default for frozen-run reproducibility."
        ),
    )
    parser.add_argument(
        "--role-aware-semantic",
        action="store_true",
        help=(
            "Represent identifiers by their AST role (call, write, return, "
            "guard, raise) inside the existing semantic lane."
        ),
    )
    parser.add_argument(
        "--behavior-v2",
        action="store_true",
        help="Add Issue-conditioned AST behavior and dispatch evidence (V2 experiment).",
    )
    parser.add_argument(
        "--behavior-direct-only",
        action="store_true",
        help="Use V2 behavior only for direct/dispatch responsibility anchors; keep the V7 semantic documents unchanged.",
    )
    parser.add_argument(
        "--behavior-mismatch-fallback",
        action="store_true",
        help=(
            "When the extracted single behavior label conflicts with explicit "
            "Issue cues, use the explicit behavior as a weak non-additive fallback."
        ),
    )
    parser.add_argument(
        "--behavior-fallback-scale",
        type=float,
        default=0.25,
        help="Strength of --behavior-mismatch-fallback (default: 0.25).",
    )
    parser.add_argument(
        "--contextual-gold",
        action="store_true",
        help="Locate patch hunks by base-file context before mapping them to functions.",
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--instance-id", action="append")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def _seed_source(
    instance_id: str,
    destination: Path,
    reuse_dirs: list[Path],
) -> Path | None:
    local = destination / "seed_response.txt"
    if local.exists():
        return local
    for root in reuse_dirs:
        candidate = root / instance_id / "seed_response.txt"
        if candidate.exists():
            return candidate
    return None


def _reused_usage(seed_path: Path | None) -> dict:
    if seed_path is None:
        return {}
    result_path = seed_path.parent / "result.json"
    if not result_path.exists():
        return {}
    try:
        result = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return {
        "prompt_tokens": int(result.get("input_tokens", 0) or 0),
        "completion_tokens": int(result.get("output_tokens", 0) or 0),
        "total_tokens": int(result.get("total_tokens", 0) or 0),
    }


def _semantic_order(
    bundle,
    allowed: set[int],
    scores: dict[int, float],
    symbol_matches: dict[int, int],
    identity_matches: dict[int, int],
) -> list[int]:
    """Return a total semantic order over *all* functions in ``allowed``.

    The historical V7 semantic lane stopped after positive BM25 matches.  A
    full-ranking run must still assign a deterministic tail rank to zero-score
    functions.  Rare symbol matches are only tie-break evidence here; they do
    not create a third RRF channel.
    """

    return sorted(
        allowed,
        key=lambda index: (
            -float(scores.get(index, 0.0)),
            -int(symbol_matches.get(index, 0)),
            -int(identity_matches.get(index, 0)),
            bundle.methods[index].file,
            bundle.methods[index].start,
            bundle.methods[index].label,
        ),
    )


def _v5_order(bundle, allowed: set[int], result) -> list[int]:
    """Make the V5 rank total even if a future V5 policy omits an index."""

    seen = set()
    order: list[int] = []
    for index in result.pool:
        if index in allowed and index not in seen:
            order.append(index)
            seen.add(index)
    missing = sorted(
        allowed - seen,
        key=lambda index: (
            bundle.methods[index].file,
            bundle.methods[index].start,
            bundle.methods[index].label,
        ),
    )
    return [*order, *missing]


def _rrf(index: int, v5_rank: dict[int, int], semantic_rank: dict[int, int], offset: int) -> float:
    return (
        1.0 / (offset + v5_rank[index])
        + 1.0 / (offset + semantic_rank[index])
    )


def _behavior_compatibility(profile, evidence, reasons: set[str] | None = None) -> float:
    """Return a small Issue-conditioned local-behavior score.

    The score is intentionally based on typed AST tags, not on raw keyword
    overlap.  It is used as a soft ranking prior only; the default RRF path
    never calls it.  Wrapper-only functions receive a penalty so a forwarding
    API is not treated as the root cause merely because it returns/calls.
    """

    if profile is None or evidence is None:
        return 0.0
    mode = str(getattr(evidence, "mode", "other") or "other")
    weights = BEHAVIOR_TAG_WEIGHTS.get(mode, {})
    score = sum(float(weight) * min(3, int(profile.tags.get(tag, 0))) for tag, weight in weights.items())
    reason_set = reasons or set()
    if "behavior root responsibility" in reason_set:
        score += 2.0
    if "behavior dispatch interface" in reason_set:
        score += 1.0
    if profile.wrapper_only:
        score -= 2.0
    return max(0.0, score)


def _explicit_issue_behavior_modes(problem: str) -> tuple[str, ...]:
    text = compact_issue(problem, max_chars=1800).lower()
    return tuple(
        mode
        for mode, patterns in BEHAVIOR_MODE_PATTERNS.items()
        if any(re.search(pattern, text) for pattern in patterns)
    )


def _behavior_tag_score(profile, mode: str) -> float:
    """Score one AST behavior mode without reusing primary-label anchors."""

    if profile is None:
        return 0.0
    score = sum(
        float(weight) * min(3, int(profile.tags.get(tag, 0)))
        for tag, weight in BEHAVIOR_TAG_WEIGHTS.get(mode, {}).items()
    )
    if profile.wrapper_only:
        score -= 2.0
    return max(0.0, score)


ROLE_PREFIXES = {
    "exception": ("raise", "handle", "call"),
    "wrong_return": ("return", "call"),
    "missing_state": ("write", "guard", "call"),
    "predicate": ("guard", "return", "call"),
    "type_shape": ("call", "return", "guard"),
}


def _role_expr_terms(node: ast.AST | None) -> list[str]:
    if node is None:
        return []
    values: list[str] = []
    for item in ast.walk(node):
        if isinstance(item, ast.Name):
            values.extend(identifier_terms(item.id))
        elif isinstance(item, ast.Attribute):
            values.extend(identifier_terms(item.attr))
        elif isinstance(item, ast.keyword) and item.arg:
            values.extend(identifier_terms(item.arg))
        elif isinstance(item, ast.Constant) and isinstance(item.value, str) and len(item.value) <= 100:
            values.extend(identifier_terms(item.value))
    return values


def role_aware_ast_documents(bundle, repository: Path, allowed: set[int]) -> dict[int, Counter[str]]:
    """Index code identifiers with their concrete syntactic responsibility."""
    wanted = {(bundle.methods[index].file, bundle.methods[index].start): index for index in allowed}
    documents: dict[int, Counter[str]] = {index: Counter() for index in allowed}
    for file_name in sorted({bundle.methods[index].file for index in allowed}):
        try:
            tree = ast.parse(
                (repository / file_name).read_text(encoding="utf-8", errors="replace"),
                filename=file_name,
            )
        except (OSError, SyntaxError, ValueError):
            continue
        for function in ast.walk(tree):
            if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            starts = [function.lineno, *(decorator.lineno for decorator in function.decorator_list)]
            index = next(
                (wanted.get((file_name, start)) for start in starts if (file_name, start) in wanted),
                None,
            )
            if index is None:
                continue
            roles = documents[index]

            def add(prefix: str, node: ast.AST | None) -> None:
                roles.update(f"{prefix}:{term}" for term in _role_expr_terms(node))

            for node in ast.walk(function):
                if isinstance(node, ast.Call):
                    add("call", node.func)
                    for keyword in node.keywords:
                        if keyword.arg:
                            roles[f"call:{keyword.arg.lower()}"] += 1
                elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.NamedExpr)):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    for target in targets:
                        add("write", target)
                elif isinstance(node, ast.Return):
                    add("return", node.value)
                elif isinstance(node, (ast.If, ast.While, ast.Assert)):
                    add("guard", node.test)
                elif isinstance(node, ast.Raise):
                    add("raise", node.exc)
                elif isinstance(node, ast.ExceptHandler):
                    add("handle", node.type)
    return documents


def role_aware_query(evidence) -> set[str]:
    if evidence is None:
        return set()
    mode = str(getattr(evidence, "mode", "other") or "other")
    prefixes = ROLE_PREFIXES.get(mode, ())
    if not prefixes:
        return set()
    # Only identifiers copied from the Issue receive a syntactic-role form.
    # Inferred concepts such as "validate" or "convert" are intentionally
    # excluded: prefixing them can amplify a broad model interpretation and
    # swamp the ordinary semantic rank.
    symbols, _concepts, _roles = evidence_token_sets(evidence)
    terms = {
        term
        for value in symbols
        for term in identifier_terms(str(value))
        if len(term) > 2 and term not in GENERIC_QUERY
    }
    return {f"{prefix}:{term}" for prefix in prefixes for term in terms}


def _rank_all(
    bundle,
    allowed: set[int],
    v5_order: list[int],
    semantic_order: list[int],
    scores: dict[int, float],
    symbol_matches: dict[int, int],
    identity_matches: dict[int, int],
    offset: int,
    fusion_mode: str = "rrf",
    semantic_score_weight: float = 0.0,
    exact_symbol_weight: float = 0.0,
    identity_symbol_weight: float = 0.0,
    behavior_weight: float = 0.0,
    behavior_scores: dict[int, float] | None = None,
    file_prior_weight: float = 0.0,
    file_prior_scores: dict[int, float] | None = None,
    relation_weight: float = 0.0,
    relation_scores: dict[int, float] | None = None,
    issue_score_weight: float = 0.0,
    issue_scores: dict[int, float] | None = None,
    local_statement_weight: float = 0.0,
    local_statement_scores: dict[int, float] | None = None,
    semantic_neighbor_weight: float = 0.0,
    semantic_neighbor_scores: dict[int, float] | None = None,
    file_local_rrf: bool = False,
    file_local_rrf_offset: int = 5,
) -> list[dict]:
    v5_rank = {index: rank for rank, index in enumerate(v5_order, start=1)}
    semantic_rank = {index: rank for rank, index in enumerate(semantic_order, start=1)}

    # A global rank alone is sensitive to how many functions the other nine
    # files contribute.  Compute the same two ranks inside each file and, when
    # requested, give the global and file-local views equal influence.  This is
    # still rank fusion: it does not inspect labels, learn weights, or enforce a
    # per-file quota.  The local score is rescaled to the global RRF maximum so
    # the blend remains on the historical score scale.
    local_v5_rank: dict[int, int] = {}
    local_semantic_rank: dict[int, int] = {}
    indices_by_file: dict[str, list[int]] = {}
    for index in allowed:
        indices_by_file.setdefault(bundle.methods[index].file, []).append(index)
    for indices in indices_by_file.values():
        for rank, index in enumerate(
            sorted(indices, key=lambda item: (v5_rank[item], bundle.methods[item].start, bundle.methods[item].label)),
            start=1,
        ):
            local_v5_rank[index] = rank
        for rank, index in enumerate(
            sorted(indices, key=lambda item: (semantic_rank[item], bundle.methods[item].start, bundle.methods[item].label)),
            start=1,
        ):
            local_semantic_rank[index] = rank

    local_offset = max(1, int(file_local_rrf_offset))
    global_rrf_max = 2.0 / (float(offset) + 1.0)
    local_rrf_max = 2.0 / (float(local_offset) + 1.0)
    local_rrf_scale = global_rrf_max / local_rrf_max

    max_semantic = max(
        (max(0.0, float(scores.get(index, 0.0))) for index in allowed),
        default=0.0,
    )
    max_behavior = max(
        (max(0.0, float((behavior_scores or {}).get(index, 0.0))) for index in allowed),
        default=0.0,
    )
    max_issue = max(
        (max(0.0, float((issue_scores or {}).get(index, 0.0))) for index in allowed),
        default=0.0,
    )

    def score(index: int) -> tuple[float, float, float, float, float, float, float, float, float, float, float]:
        global_rrf = _rrf(index, v5_rank, semantic_rank, offset)
        local_rrf = (
            1.0 / (float(local_offset) + local_v5_rank[index])
            + 1.0 / (float(local_offset) + local_semantic_rank[index])
        ) * local_rrf_scale
        base = 0.5 * (global_rrf + local_rrf) if file_local_rrf else global_rrf
        semantic_norm = (
            max(0.0, float(scores.get(index, 0.0))) / max_semantic
            if max_semantic > 0.0 else 0.0
        )
        behavior_norm = (
            max(0.0, float((behavior_scores or {}).get(index, 0.0))) / max_behavior
            if max_behavior > 0.0 else 0.0
        )
        exact = min(3, int(symbol_matches.get(index, 0)))
        identity = min(2, int(identity_matches.get(index, 0)))
        file_prior = max(0.0, float((file_prior_scores or {}).get(index, 0.0)))
        relation = max(0.0, float((relation_scores or {}).get(index, 0.0)))
        issue_norm = (
            max(0.0, float((issue_scores or {}).get(index, 0.0))) / max_issue
            if max_issue > 0.0 else 0.0
        )
        local_statement = max(
            0.0, float((local_statement_scores or {}).get(index, 0.0))
        )
        semantic_neighbor = max(
            0.0, float((semantic_neighbor_scores or {}).get(index, 0.0))
        )
        fused = (
            base
            + semantic_score_weight * semantic_norm
            + exact_symbol_weight * exact
            + identity_symbol_weight * identity
            + behavior_weight * behavior_norm
            + file_prior_weight * file_prior
            + relation_weight * relation
            + issue_score_weight * issue_norm
            + local_statement_weight * local_statement
            + semantic_neighbor_weight * semantic_neighbor
        )
        return (
            fused,
            semantic_norm,
            behavior_norm,
            base,
            file_prior,
            relation,
            issue_norm,
            global_rrf,
            local_rrf,
            local_statement,
            semantic_neighbor,
        )

    score_cache = {index: score(index) for index in allowed}
    ranked = sorted(
        allowed,
        key=lambda index: (
            -score_cache[index][0],
            v5_rank[index],
            semantic_rank[index],
            bundle.methods[index].file,
            bundle.methods[index].start,
            bundle.methods[index].label,
        ),
    )
    result: list[dict] = []
    for rank, index in enumerate(ranked, start=1):
        method = bundle.methods[index]
        result.append(
            {
                "method_index": index,
                "label": method.label,
                "file": method.file,
                "qualname": method.qualname,
                "signature": method.signature,
                "start": method.start,
                "end": method.end,
                "v5_rank": v5_rank[index],
                "semantic_rank": semantic_rank[index],
                "semantic_score": float(scores.get(index, 0.0)),
                "exact_symbol_matches": int(symbol_matches.get(index, 0)),
                "identity_symbol_matches": int(identity_matches.get(index, 0)),
                "rrf_score": _rrf(index, v5_rank, semantic_rank, offset),
                "file_local_v5_rank": local_v5_rank[index],
                "file_local_semantic_rank": local_semantic_rank[index],
                "file_local_rrf_score": score_cache[index][8],
                "hierarchical_rrf_score": score_cache[index][3],
                "fusion_mode": fusion_mode,
                "fusion_score": score_cache[index][0],
                "semantic_score_norm": score_cache[index][1],
                "behavior_score_norm": score_cache[index][2],
                "file_prior_norm": score_cache[index][4],
                "relation_score_norm": score_cache[index][5],
                "issue_score_norm": score_cache[index][6],
                "local_statement_score": score_cache[index][9],
                "semantic_neighbor_score": score_cache[index][10],
                "coarse_rank": rank,
            }
        )
    return result


def _directed_graph_propagation(
    graph,
    seeds: dict[int, float],
    allowed: set[int],
    strength: float,
    max_iterations: int = 100,
    tolerance: float = 1.0e-10,
) -> dict[int, float]:
    """Propagate one ranking over the directed program graph.

    ``smooth-v1`` intentionally ignores relation-specific confidence and
    weight tables here.  Multiple typed facts between the same source and
    target become one directed edge.  Consequently the propagation strength
    is the only graph parameter exposed by the architecture.
    """
    if not allowed:
        return {}
    alpha = min(1.0, max(0.0, float(strength)))
    positive = {
        index: max(0.0, float(seeds.get(index, 0.0)))
        for index in allowed
    }
    total = sum(positive.values())
    if total <= 0.0:
        teleport = {index: 1.0 / len(allowed) for index in allowed}
    else:
        teleport = {index: value / total for index, value in positive.items()}
    if alpha <= 0.0:
        return teleport

    outgoing: dict[int, tuple[int, ...]] = {}
    for source in allowed:
        targets = {
            int(edge.target)
            for edge in graph.outgoing.get(source, ())
            if int(edge.target) in allowed and int(edge.target) != source
        }
        outgoing[source] = tuple(sorted(targets))

    rank = dict(teleport)
    for _ in range(max_iterations):
        updated = {
            index: (1.0 - alpha) * teleport[index]
            for index in allowed
        }
        dangling = 0.0
        for source, mass in rank.items():
            targets = outgoing[source]
            if not targets:
                dangling += alpha * mass
                continue
            share = alpha * mass / len(targets)
            for target in targets:
                updated[target] += share
        if dangling:
            for index in allowed:
                updated[index] += dangling * teleport[index]
        difference = sum(abs(updated[index] - rank[index]) for index in allowed)
        rank = updated
        if difference <= tolerance:
            break
    return rank


def _rank_smooth(
    bundle,
    allowed: set[int],
    v5_order: list[int],
    direct_scores: dict[int, float],
    offset: int,
    graph,
    graph_strength: float,
    raw_function_scores: dict[int, float] | None = None,
    local_statement_scores: dict[int, float] | None = None,
    symbol_matches: dict[int, int] | None = None,
    identity_matches: dict[int, int] | None = None,
) -> list[dict]:
    """Rank with one direct-relevance lane and one graph propagation step."""
    v5_rank = {index: rank for rank, index in enumerate(v5_order, start=1)}
    direct_order = sorted(
        allowed,
        key=lambda index: (
            -float(direct_scores.get(index, 0.0)),
            bundle.methods[index].file,
            bundle.methods[index].start,
            bundle.methods[index].label,
        ),
    )
    direct_rank = {index: rank for rank, index in enumerate(direct_order, start=1)}
    base_scores = {
        index: (
            1.0 / (float(offset) + v5_rank[index])
            + 1.0 / (float(offset) + direct_rank[index])
        )
        for index in allowed
    }
    propagated = _directed_graph_propagation(
        graph,
        base_scores,
        allowed,
        graph_strength,
    )
    ranked = sorted(
        allowed,
        key=lambda index: (
            -propagated[index],
            -base_scores[index],
            v5_rank[index],
            direct_rank[index],
            bundle.methods[index].file,
            bundle.methods[index].start,
            bundle.methods[index].label,
        ),
    )
    result: list[dict] = []
    for rank, index in enumerate(ranked, start=1):
        method = bundle.methods[index]
        result.append(
            {
                "method_index": index,
                "label": method.label,
                "file": method.file,
                "qualname": method.qualname,
                "signature": method.signature,
                "start": method.start,
                "end": method.end,
                "v5_rank": v5_rank[index],
                "semantic_rank": direct_rank[index],
                "semantic_score": float((raw_function_scores or {}).get(index, 0.0)),
                "direct_relevance_score": float(direct_scores.get(index, 0.0)),
                "exact_symbol_matches": int((symbol_matches or {}).get(index, 0)),
                "identity_symbol_matches": int((identity_matches or {}).get(index, 0)),
                "rrf_score": base_scores[index],
                "file_local_v5_rank": None,
                "file_local_semantic_rank": None,
                "file_local_rrf_score": None,
                "hierarchical_rrf_score": base_scores[index],
                "fusion_mode": "smooth-v1",
                "fusion_score": propagated[index],
                "semantic_score_norm": float(direct_scores.get(index, 0.0)),
                "behavior_score_norm": 0.0,
                "file_prior_norm": 0.0,
                "relation_score_norm": 0.0,
                "issue_score_norm": 0.0,
                "local_statement_score": float((local_statement_scores or {}).get(index, 0.0)),
                "semantic_neighbor_score": 0.0,
                "graph_score": propagated[index],
                "coarse_rank": rank,
            }
        )
    return result


def _joint_direct_relevance(
    bundle,
    allowed: set[int],
    function_documents: dict[int, Counter[str]],
    query: list[str],
) -> tuple[dict[int, float], dict[int, float], dict[int, float], int]:
    """Score function summaries and statement passages in one BM25 space.

    This is a MaxP-style function representation: a function is represented
    by its compact AST document and its executable statement passages, and its
    direct relevance is the best matching passage.  Because all passages use
    one corpus normalization, statement evidence is not a separately scaled
    rank and needs no mixture weight.
    """
    statement_docs, statement_owners, _statement_texts = statement_documents(bundle, allowed)
    joint_documents: dict[int, Counter[str]] = {}
    joint_owners: dict[int, int] = {}
    joint_kinds: dict[int, str] = {}
    document_id = 0
    for index in sorted(allowed):
        joint_documents[document_id] = Counter(function_documents.get(index, {}))
        joint_owners[document_id] = index
        joint_kinds[document_id] = "function"
        document_id += 1
    for statement_id in sorted(statement_docs):
        joint_documents[document_id] = Counter(statement_docs[statement_id])
        joint_owners[document_id] = statement_owners[statement_id]
        joint_kinds[document_id] = "statement"
        document_id += 1
    passage_scores, _passage_terms = _bm25(joint_documents, query) if query else ({}, {})
    direct_scores = {index: 0.0 for index in allowed}
    function_scores = {index: 0.0 for index in allowed}
    local_scores = {index: 0.0 for index in allowed}
    for key, value in passage_scores.items():
        owner = joint_owners[key]
        score = max(0.0, float(value))
        direct_scores[owner] = max(direct_scores[owner], score)
        if joint_kinds[key] == "function":
            function_scores[owner] = score
        else:
            local_scores[owner] = max(local_scores[owner], score)
    return direct_scores, function_scores, local_scores, len(statement_docs)


def _balanced_hierarchical_ranking(candidates: list[dict]) -> list[dict]:
    """Condition a validated global rank on its file-level context.

    The two conceptual branches are (1) global function relevance and
    (2) hierarchical consistency, represented by the geometric mean of file
    rank and within-file function rank.  Their balanced geometric mean is
    order-equivalent to ``global_rank**2 * file_rank * local_rank``.  This
    operation has no tunable weight and matches the previously validated
    post-processing script.
    """
    by_file: dict[str, list[dict]] = {}
    for item in candidates:
        by_file.setdefault(str(item["file"]), []).append(item)
    files = sorted(
        by_file,
        key=lambda name: (
            -max(float(item.get("file_prior_norm") or 0.0) for item in by_file[name]),
            name,
        ),
    )
    file_rank = {name: rank for rank, name in enumerate(files, 1)}
    local_rank: dict[int, int] = {}
    for items in by_file.values():
        ordered = sorted(
            items,
            key=lambda item: (
                -float(item.get("fusion_score") or 0.0),
                int(item.get("coarse_rank") or 10**9),
                str(item.get("label") or ""),
            ),
        )
        for rank, item in enumerate(ordered, 1):
            local_rank[int(item["method_index"])] = rank
    result = [dict(item) for item in candidates]
    for item in result:
        global_rank = int(item.get("coarse_rank") or 10**9)
        current_file_rank = file_rank[str(item["file"])]
        current_local_rank = local_rank[int(item["method_index"])]
        item["pre_hierarchical_rank"] = global_rank
        item["hierarchical_file_rank"] = current_file_rank
        item["hierarchical_local_rank"] = current_local_rank
        item["hierarchical_rank_cost"] = (
            global_rank ** 2 * current_file_rank * current_local_rank
        )
    result.sort(
        key=lambda item: (
            int(item["hierarchical_rank_cost"]),
            int(item["pre_hierarchical_rank"]),
            str(item.get("label") or ""),
        )
    )
    for rank, item in enumerate(result, 1):
        item["coarse_rank"] = rank
    return result


def _evaluate(records: list[dict]) -> dict:
    evaluable = [record for record in records if record.get("gold_methods")]
    result: dict[str, object] = {
        "instances": len(records),
        "evaluable_instances": len(evaluable),
        "mean_function_space_size": (
            sum(record["function_space_size"] for record in records) / len(records)
            if records else 0.0
        ),
    }
    for cutoff in CUTOFFS:
        hit = sum(
            int(
                any(
                    item["label"] in set(record["gold_methods"])
                    for item in record["ranked_candidates"][:cutoff]
                )
            )
            for record in evaluable
        )
        result[f"top{cutoff}"] = hit
        result[f"accuracy_top{cutoff}"] = hit / max(1, len(evaluable))
    ranks: list[int] = []
    for record in evaluable:
        labels = set(record["gold_methods"])
        hits = [
            rank
            for rank, item in enumerate(record["ranked_candidates"], start=1)
            if item["label"] in labels
        ]
        if hits:
            ranks.append(min(hits))
    result["function_scope_hit"] = len(ranks)
    result["mean_best_rank_hit"] = sum(ranks) / len(ranks) if ranks else None
    result["median_best_rank_hit"] = sorted(ranks)[len(ranks) // 2] if ranks else None
    return result


def main() -> int:
    args = parse_args()
    bypass_file_hierarchy = bool(args.bypass_file_hierarchy)
    smooth_architecture = args.ranking_architecture == "smooth-v1"
    frozen_hierarchical_architecture = args.ranking_architecture == "hierarchical-v2"
    compact_v1_architecture = args.ranking_architecture == "hierarchical-compact-v1"
    compact_v2_architecture = args.ranking_architecture == "hierarchical-compact-v2"
    compact_hierarchical_architecture = compact_v1_architecture or compact_v2_architecture
    hierarchical_architecture = frozen_hierarchical_architecture or compact_hierarchical_architecture
    if not 0.0 <= float(args.graph_propagation_strength) <= 1.0:
        raise ValueError("--graph-propagation-strength must be between 0 and 1")
    if frozen_hierarchical_architecture:
        # ``hierarchical-v2`` is a frozen architecture preset rather than a
        # bag of independently exposed experimental switches.  Keeping these
        # values together makes one run correspond to one method definition
        # and exactly reproduces the validated pre-hierarchical relevance
        # score before the balanced file-conditioned step.
        args.rrf_offset = 25
        args.file_local_rrf = True
        args.file_local_rrf_offset = 5
        args.fusion_mode = "score-anchor-behavior"
        args.semantic_score_weight = 0.005
        args.exact_symbol_weight = 0.010
        args.identity_symbol_weight = 0.006
        args.behavior_weight = 0.020
        args.file_prior_weight = 0.030
        args.relation_weight = 0.0
        args.issue_score_weight = 0.002
        args.local_statement_weight = 0.003
        args.semantic_neighbor_weight = 0.0
        args.behavior_v2 = True
        args.behavior_direct_only = True
        args.contextual_gold = True
    elif compact_hierarchical_architecture:
        # Compact, interpretable relevance preset selected without consulting
        # the Verified holdout split.  Compared with hierarchical-v2, four
        # additive terms are removed: semantic-score margin, identity-symbol
        # margin, raw Issue-score margin, and local-statement margin.
        args.rrf_offset = 25
        args.file_local_rrf = True
        args.file_local_rrf_offset = 5
        args.fusion_mode = "score-anchor-behavior"
        args.semantic_score_weight = 0.0
        args.exact_symbol_weight = 0.014
        args.identity_symbol_weight = 0.0
        args.behavior_weight = 0.024
        # V2 keeps the same compact evidence channels and changes only this
        # coefficient.  The five-channel file rank is more reliable than the
        # earlier file input, so its function-level prior receives slightly
        # more influence.  V1 remains available for exact reproduction.
        args.file_prior_weight = 0.044 if compact_v2_architecture else 0.036
        args.relation_weight = 0.0
        args.issue_score_weight = 0.0
        args.local_statement_weight = 0.0
        args.semantic_neighbor_weight = 0.0
        args.behavior_v2 = True
        args.behavior_direct_only = True
        args.contextual_gold = True
    if bypass_file_hierarchy:
        # Strict hierarchy ablation.  Keep the function-level semantic,
        # structural, exact-symbol, and AST-behavior evidence, but remove all
        # signals and scope restrictions inherited from file localization.
        args.file_local_rrf = False
        args.file_prior_weight = 0.0
    preset_weights = FUSION_PRESETS[args.fusion_mode]
    fusion_weights = {
        "semantic_score": preset_weights[0] if args.semantic_score_weight is None else args.semantic_score_weight,
        "exact_symbol": preset_weights[1] if args.exact_symbol_weight is None else args.exact_symbol_weight,
        "identity_symbol": preset_weights[2] if args.identity_symbol_weight is None else args.identity_symbol_weight,
            "behavior": preset_weights[3] if args.behavior_weight is None else args.behavior_weight,
        "file_prior": float(args.file_prior_weight),
        "relation": float(args.relation_weight),
        "issue_score": float(args.issue_score_weight),
        "local_statement": float(args.local_statement_weight),
        "semantic_neighbor": float(args.semantic_neighbor_weight),
    }
    files = read_rows(args.file_records)
    frame = dataset_frame(args.dataset, "test", args.dataset_cache)
    frame = frame[frame["instance_id"].isin(files)].copy()
    if args.instance_id:
        frame = frame[frame["instance_id"].isin(set(args.instance_id))].copy()
    if args.limit:
        frame = frame.head(args.limit)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    reuse_dirs = list(args.reuse_output_dir or [])
    client: OpenAI | None = None
    records_by_id: dict[str, dict] = {}

    for position, (_, row) in enumerate(frame.iterrows(), start=1):
        instance_id = str(row["instance_id"])
        destination = args.output_dir / instance_id
        result_path = destination / "result.json"
        if args.resume and result_path.exists():
            try:
                records_by_id[instance_id] = json.loads(result_path.read_text(encoding="utf-8"))
                print(f"[{position}/{len(frame)}] {instance_id} resumed", flush=True)
                continue
            except (OSError, json.JSONDecodeError):
                pass

        bundle = load_bundle(args.graph_cache / f"{instance_id}.pkl.gz")
        repository = ensure_checkout(str(row["repo"]), str(row["base_commit"]), args.repo_cache)
        file_order = files[instance_id]["file_order"]
        if bypass_file_hierarchy:
            file_order = sorted({method.file for method in bundle.methods})
            # Equal values make this a scope declaration rather than a file
            # ranking.  File names and source positions remain deterministic
            # tie breakers only.
            priors = {name: 1.0 for name in file_order}
            allowed = set(range(len(bundle.methods)))
        else:
            priors = {name: 1.0 / (rank + 2.0) for rank, name in enumerate(file_order)}
            allowed = _file_top_indices(bundle, priors, args.file_topk)

        destination.mkdir(parents=True, exist_ok=True)
        request = prompt(str(row["problem_statement"]))
        (destination / "seed_prompt.txt").write_text(request, encoding="utf-8")
        seed_path = _seed_source(instance_id, destination, reuse_dirs)
        usage: dict = _reused_usage(seed_path)
        raw = ""
        evidence = None
        behavior_profiles = {}
        behavior_docs = {}
        behavior_direct = {}
        error: str | None = None
        if seed_path is not None:
            try:
                raw = seed_path.read_text(encoding="utf-8")
            except OSError as exc:
                error = f"{type(exc).__name__}: {exc}"
        else:
            if client is None:
                api_key = os.getenv("OPENAI_API_KEY")
                api_base = args.api_base_url or os.getenv("OPENAI_API_BASE") or os.getenv("OPENAI_BASE_URL")
                if not api_key or not api_base:
                    raise RuntimeError(
                        "No reusable seed response; OPENAI_API_KEY and an API base URL are required."
                    )
                client = OpenAI(
                    api_key=api_key,
                    base_url=api_base,
                    timeout=180.0,
                    max_retries=0,
                    http_client=httpx.Client(timeout=180.0, trust_env=False),
                )
            try:
                raw, usage = call_model(client, args.model, request)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            (destination / "seed_response.txt").write_text(raw, encoding="utf-8")

        query: set[str] = set()
        if raw:
            try:
                evidence = parse_evidence(raw, str(row["problem_statement"]))
                query = set().union(*evidence_token_sets(evidence))
            except Exception as exc:
                error = error or f"{type(exc).__name__}: {exc}"

        if args.behavior_v2 or smooth_architecture:
            behavior_profiles, behavior_docs = build_behavior_profiles(bundle, repository, allowed)
            if evidence is not None:
                if args.behavior_v2 and not args.behavior_direct_only:
                    query.update(behavior_query_tokens(evidence, str(row["problem_statement"])))
                behavior_direct = behavior_direct_anchors(
                    behavior_profiles,
                    evidence,
                    str(row["problem_statement"]),
                )

        behavior_scores = {
            index: _behavior_compatibility(
                behavior_profiles.get(index),
                evidence,
                behavior_direct.get(index),
            )
            for index in allowed
        }
        behavior_modes: tuple[str, ...] = ()
        behavior_label_mismatch = False
        if args.behavior_mismatch_fallback and evidence is not None:
            behavior_modes = _explicit_issue_behavior_modes(str(row["problem_statement"]))
            primary_mode = str(getattr(evidence, "mode", "other") or "other")
            behavior_label_mismatch = (
                primary_mode != "other"
                and bool(behavior_modes)
                and primary_mode not in behavior_modes
            )
            if behavior_label_mismatch:
                scale = max(0.0, float(args.behavior_fallback_scale))
                for index in allowed:
                    secondary = max(
                        (
                            _behavior_tag_score(behavior_profiles.get(index), mode)
                            for mode in behavior_modes
                        ),
                        default=0.0,
                    )
                    behavior_scores[index] = max(
                        behavior_scores[index],
                        scale * secondary,
                    )

        # Preserve the file-level ordering as a weak prior.  This is distinct
        # from the V5 structural lane: it rewards candidates in a file that
        # the previous stage ranked highly, but cannot create a candidate
        # outside File Top10.  The default weight is zero for exact V7
        # reproducibility.
        file_rank = {name: rank for rank, name in enumerate(file_order)}
        file_prior_scores = {
            index: 1.0 / (1.0 + file_rank.get(bundle.methods[index].file, len(file_order)))
            for index in allowed
        }

        # V5 now ranks the whole File Top10 function scope rather than
        # constructing an 80-function pool.
        v5 = build_function_typegraph_v5(
            bundle,
            str(row["problem_statement"]),
            None,
            priors,
            repository,
            pool_size=max(1, len(allowed)),
            file_topk=len(file_order) if bypass_file_hierarchy else args.file_topk,
            candidate_rank_mode=args.v5_rank_mode,
            candidate_pool_mode=args.candidate_pool_mode,
            include_missing_argument_anchors=args.missing_argument_anchors,
            behavior_direct=behavior_direct,
            include_module_implementations=args.module_interface_anchors,
            include_interprocedural_v1=args.interprocedural_graph_v1,
        )
        v5_order = _v5_order(bundle, allowed, v5)

        # Relation direction/type is derived from the cached method graph and
        # the direct static responsibility lane.  Only a one/two-hop soft
        # score is retained; it never expands File Top10 or replaces the V7
        # RRF channels.
        relation_mode = str(getattr(evidence, "mode", "other") or "other")
        relation_scores: dict[int, float] = {index: 0.0 for index in allowed}
        relation_weights = (
            RELATION_WEIGHTS.get(relation_mode, {})
            if fusion_weights["relation"] > 0.0
            else {}
        )
        if relation_weights:
            adjacency = build_method_adjacency(bundle)
            reverse_adjacency = {}
            for relation_name in relation_weights:
                reverse = {}
                for source, targets in enumerate(adjacency.get(relation_name, [])):
                    for target in targets:
                        reverse.setdefault(target, set()).add(source)
                reverse_adjacency[relation_name] = reverse
            # A generic static direct flag (for example a common exception
            # name or a shared state field) is too noisy to seed a typed
            # traversal.  Restrict graph seeds to auditable anchors and add
            # mode-specific facts only where their direction is meaningful.
            strong_origins = {
                "trace location",
                "named API declaration",
                "named interface call",
                "behavior root responsibility",
                "behavior dispatch interface",
            }
            if relation_mode == "exception":
                strong_origins.add("matching exception")
            if relation_mode == "missing_state":
                strong_origins.add("named state access")
            direct_indices = {
                index for index in allowed
                if any(
                    origin in strong_origins
                    for origin in getattr(v5.evidence.get(index), "origins", ())
                )
            }
            for seed in direct_indices:
                relation_scores[seed] = max(relation_scores[seed], 0.50)
                for relation_name, weight in relation_weights.items():
                    relation_adjacency = adjacency.get(relation_name, [])
                    forward = relation_adjacency[seed] if seed < len(relation_adjacency) else ()
                    for target in forward:
                        if target in allowed and target != seed:
                            relation_scores[target] = max(
                                relation_scores[target], float(weight)
                            )
                    # The reverse orientation is useful for callers/readers,
                    # but is intentionally discounted so a wrapper does not
                    # outrank the implementation merely by being adjacent.
                    for source in reverse_adjacency[relation_name].get(seed, ()):
                        if source in allowed and source != seed:
                            relation_scores[source] = max(
                                relation_scores[source], float(weight) * 0.35
                            )
            max_relation = max(relation_scores.values(), default=0.0)
            if max_relation > 0.0:
                relation_scores = {
                    index: value / max_relation
                    for index, value in relation_scores.items()
                }

        docs = ast_documents(bundle, repository, allowed)
        role_query: set[str] = set()
        if args.role_aware_semantic:
            role_docs = role_aware_ast_documents(bundle, repository, allowed)
            for index, role_terms in role_docs.items():
                docs.setdefault(index, Counter()).update(role_terms)
            role_query = role_aware_query(evidence)
            query.update(role_query)
        if args.behavior_v2 and not args.behavior_direct_only:
            for index, extra in behavior_docs.items():
                docs.setdefault(index, {}).update(extra)
        scores, _terms = _bm25(docs, sorted(query)) if query else ({}, {})
        semantic_neighbor_scores: dict[int, float] = {}
        if not smooth_architecture and args.semantic_neighbor_weight > 0.0:
            maximum = max((max(0.0, float(scores.get(index, 0.0))) for index in allowed), default=0.0)
            normalized_semantic = {
                index: (max(0.0, float(scores.get(index, 0.0))) / maximum if maximum > 0.0 else 0.0)
                for index in allowed
            }
            typed_graph = build_interprocedural_graph(bundle, repository, allowed)
            semantic_neighbor_scores, _semantic_neighbor_paths = semantic_neighbor_support(
                typed_graph, normalized_semantic
            )
        # Keep the compact LLM evidence as the primary semantic lane, but
        # optionally recover code identifiers that the seed model omitted.
        # ``IssueSignals.query_tokens`` contains the title, code-shaped
        # identifiers, and behavior prose with the repository's existing
        # stopword filtering; it is a separate weak score, not a replacement.
        if fusion_weights["issue_score"] > 0.0:
            issue_signals = extract_issue_signals(str(row["problem_statement"]))
            issue_query = [
                token for token in issue_signals.query_tokens
                if len(token) > 2 and token not in GENERIC_QUERY
            ]
        else:
            issue_query = []
        if smooth_architecture:
            # The compact Issue evidence is the only text query.  Explicit
            # names are already part of that evidence and are not appended as
            # a second view.
            # This prevents long Issue reports from diluting the query.
            scores, _terms = _bm25(docs, sorted(query)) if query else ({}, {})
        issue_scores, _issue_terms = _bm25(docs, issue_query) if issue_query else ({}, {})
        # Whole-function BM25 can dilute a decisive guard, update, call, or
        # return inside a long implementation.  Reuse the same compact Qwen
        # evidence as a statement-level query and aggregate by max statement.
        # No extra model request or token is introduced.
        if evidence is not None and (
            smooth_architecture or fusion_weights["local_statement"] > 0.0
        ):
            local_symbols, local_concepts, local_roles = evidence_token_sets(evidence)
            local_query = (
                [*sorted(local_symbols)] * 2
                + [*sorted(local_concepts)]
                + [*sorted(local_roles)]
            )
        else:
            local_query = []
        if smooth_architecture:
            direct_scores, scores, local_statement_scores, local_statement_count = (
                _joint_direct_relevance(bundle, allowed, docs, local_query)
            )
            _local_statement_evidence = {}
        elif fusion_weights["local_statement"] > 0.0:
            local_statement_scores, _local_statement_evidence, local_statement_count = (
                local_statement_method_scores(bundle, allowed, local_query)
            )
        else:
            local_statement_scores = {}
            _local_statement_evidence = {}
            local_statement_count = 0
        _exact_symbols, symbol_matches, identity_matches = (
            rare_symbol_matches(evidence, docs, bundle)
            if evidence is not None else (set(), {}, {})
        )
        if smooth_architecture:
            typed_graph = build_interprocedural_graph(bundle, repository, allowed)
            ranked = _rank_smooth(
                bundle,
                allowed,
                v5_order,
                direct_scores,
                args.rrf_offset,
                typed_graph,
                args.graph_propagation_strength,
                raw_function_scores=scores,
                local_statement_scores=local_statement_scores,
                symbol_matches=symbol_matches,
                identity_matches=identity_matches,
            )
        else:
            semantic_order = _semantic_order(
                bundle,
                allowed,
                scores,
                symbol_matches,
                identity_matches,
            )
            ranked = _rank_all(
                bundle,
                allowed,
                v5_order,
                semantic_order,
                scores,
                symbol_matches,
                identity_matches,
                args.rrf_offset,
                fusion_mode=args.fusion_mode,
                semantic_score_weight=fusion_weights["semantic_score"],
                exact_symbol_weight=fusion_weights["exact_symbol"],
                identity_symbol_weight=fusion_weights["identity_symbol"],
                behavior_weight=fusion_weights["behavior"],
                behavior_scores=behavior_scores,
                file_prior_weight=fusion_weights["file_prior"],
                file_prior_scores=file_prior_scores,
                relation_weight=fusion_weights["relation"],
                relation_scores=relation_scores,
                issue_score_weight=fusion_weights["issue_score"],
                issue_scores=issue_scores,
                local_statement_weight=fusion_weights["local_statement"],
                local_statement_scores=local_statement_scores,
                semantic_neighbor_weight=fusion_weights["semantic_neighbor"],
                semantic_neighbor_scores=semantic_neighbor_scores,
                file_local_rrf=bool(args.file_local_rrf),
                file_local_rrf_offset=args.file_local_rrf_offset,
            )
            if hierarchical_architecture and not bypass_file_hierarchy:
                ranked = _balanced_hierarchical_ranking(ranked)
        legacy_gold = gold_labels(bundle, str(row["patch"]), repository)
        if args.contextual_gold:
            gold, gold_mapping_fallback = gold_labels_contextual(
                bundle,
                str(row["patch"]),
                repository,
            )
        else:
            gold, gold_mapping_fallback = legacy_gold, False
        gold_set = set(gold)
        ranks = [
            item["coarse_rank"]
            for item in ranked
            if item["label"] in gold_set
        ]
        record = {
            "instance_id": instance_id,
            "gold_methods": sorted(gold),
            "legacy_gold_methods": sorted(legacy_gold),
            "gold_mapping_contextual": bool(args.contextual_gold),
            "gold_mapping_fallback": bool(gold_mapping_fallback),
            "file_topk": None if bypass_file_hierarchy else args.file_topk,
            "bypass_file_hierarchy": bypass_file_hierarchy,
            "function_space_size": len(allowed),
            "v5_rank_mode": args.v5_rank_mode,
            "candidate_pool_mode": args.candidate_pool_mode,
            "rrf_offset": args.rrf_offset,
            "ranking_architecture": args.ranking_architecture,
            "graph_propagation_strength": float(args.graph_propagation_strength),
            "hierarchical_rank_factorization": (
                "balanced-global-file-local-v2"
                if hierarchical_architecture and not bypass_file_hierarchy
                else None
            ),
            "file_local_rrf": bool(args.file_local_rrf),
            "file_local_rrf_offset": args.file_local_rrf_offset,
            "fusion_mode": "smooth-v1" if smooth_architecture else args.fusion_mode,
            "fusion_weights": {} if smooth_architecture else fusion_weights,
            "semantic_query_size": len(query),
            "semantic_positive_count": sum(float(scores.get(index, 0.0)) > 0.0 for index in allowed),
            "issue_query_size": len(issue_query),
            "local_statement_query_size": len(local_query),
            "local_statement_count": int(local_statement_count),
            "semantic_neighbor_count": sum(value > 0.0 for value in semantic_neighbor_scores.values()),
            "behavior_v2": bool(args.behavior_v2 or smooth_architecture),
            "behavior_mismatch_fallback": bool(args.behavior_mismatch_fallback),
            "behavior_fallback_scale": float(args.behavior_fallback_scale),
            "behavior_explicit_modes": list(behavior_modes),
            "behavior_label_mismatch": bool(behavior_label_mismatch),
            "interprocedural_graph_v1": bool(args.interprocedural_graph_v1),
            "role_aware_semantic": bool(args.role_aware_semantic),
            "role_aware_query_size": len(role_query),
            "behavior_direct_only": bool(args.behavior_direct_only or smooth_architecture),
            "behavior_direct_count": len(behavior_direct),
            "behavior_dispatch_count": sum(
                int(any("behavior dispatch interface" in reason for reason in reasons))
                for reasons in behavior_direct.values()
            ),
            "best_rank": min(ranks) if ranks else None,
            "function_scope_hit": int(bool(ranks)),
            "model_error": error,
            "input_tokens": int(usage.get("prompt_tokens", 0) or 0),
            "output_tokens": int(usage.get("completion_tokens", 0) or 0),
            "total_tokens": int(usage.get("total_tokens", 0) or 0),
            "ranked_candidates": ranked,
        }
        record.update(
            {
                f"top{cutoff}": int(any(rank <= cutoff for rank in ranks))
                for cutoff in CUTOFFS
            }
        )
        result_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        records_by_id[instance_id] = record
        print(
            f"[{position}/{len(frame)}] {instance_id} functions={len(allowed)} "
            f"best={record['best_rank']} error={bool(error)}",
            flush=True,
        )

    records = [records_by_id[str(row["instance_id"])] for _, row in frame.iterrows() if str(row["instance_id"]) in records_by_id]
    (args.output_dir / "records.jsonl").write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )
    summary = {
        "version": (
            "function-fullrank-direct-repository-ablation-v1"
            if bypass_file_hierarchy
            else
            "function-fullrank-smooth-v1"
            if smooth_architecture
            else "function-fullrank-hierarchical-compact-v2"
            if compact_v2_architecture
            else "function-fullrank-hierarchical-compact-v1"
            if compact_v1_architecture
            else "function-fullrank-hierarchical-v2"
            if frozen_hierarchical_architecture
            else "function-fullrank-v3-file-local-rrf"
            if args.file_local_rrf
            else "function-fullrank-v2-behavior-v7-rrf"
            if args.behavior_v2
            else "function-fullrank-v1-v7-rrf"
        ),
        "full_function_ranking": True,
        "scope": (
            "all functions in the repository"
            if bypass_file_hierarchy
            else f"all functions in file Top{args.file_topk}"
        ),
        "instances": len(records),
        "file_topk": None if bypass_file_hierarchy else args.file_topk,
        "bypass_file_hierarchy": bypass_file_hierarchy,
        "rrf_offset": args.rrf_offset,
        "ranking_architecture": args.ranking_architecture,
        "graph_propagation_strength": float(args.graph_propagation_strength),
        "hierarchical_rank_factorization": (
            "balanced-global-file-local-v2"
            if hierarchical_architecture and not bypass_file_hierarchy
            else None
        ),
        "file_local_rrf": bool(args.file_local_rrf),
        "file_local_rrf_offset": args.file_local_rrf_offset,
        "fusion_mode": "smooth-v1" if smooth_architecture else args.fusion_mode,
        "fusion_weights": {} if smooth_architecture else fusion_weights,
        "v5_rank_mode": args.v5_rank_mode,
        "candidate_pool_mode": args.candidate_pool_mode,
        "missing_argument_anchors": args.missing_argument_anchors,
        "behavior_v2": bool(args.behavior_v2 or smooth_architecture),
        "behavior_mismatch_fallback": bool(args.behavior_mismatch_fallback),
        "behavior_fallback_scale": float(args.behavior_fallback_scale),
        "behavior_direct_only": bool(args.behavior_direct_only or smooth_architecture),
        "contextual_gold": bool(args.contextual_gold),
        "model_errors": sum(bool(record["model_error"]) for record in records),
        "average_total_tokens": (
            sum(record["total_tokens"] for record in records) / len(records)
            if records else 0.0
        ),
        "metrics": _evaluate(records),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
