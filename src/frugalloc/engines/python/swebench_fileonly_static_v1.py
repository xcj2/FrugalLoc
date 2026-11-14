#!/usr/bin/env python3
"""Strict file-only static retrieval for SWE-bench Lite.

This is an ablation for a clean file -> function -> statement pipeline.
It never reads method names, method scores, call edges, statement text, or
PDG/CPG slices.  The three file-level channels are:

1. path/module anchors extracted from the issue;
2. lexical matches against complete production files at the base revision;
3. one-hop propagation over the file import graph.

The result is deliberately a candidate-recall experiment, not an LLM run.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import traceback
from collections import Counter, defaultdict
from pathlib import PurePosixPath, Path

from swebench_file_retrieval_v24 import _module_file_matches, _module_like_hints
from swebench_program_graph_v11 import GraphBundle, load_bundle
from swebench_stage1_file_v27 import reciprocal_rank_fusion
from swebench_static_stage1 import (
    EXCLUDED_PARTS,
    extract_issue_signals,
    patch_changed_old_lines,
    split_identifier,
)


VERSION = "swebench-fileonly-static-v1"
TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{1,}")


def normalized_path(value: str) -> str:
    return value.replace("\\", "/").lower().lstrip("./")


def path_suffix_matches(left: str, right: str) -> bool:
    left, right = normalized_path(left), normalized_path(right)
    return left == right or left.endswith(f"/{right}") or right.endswith(f"/{left}")


def production_python_files(repository: Path, commit: str) -> list[str]:
    command = ["git", "-C", str(repository), "ls-tree", "-r", "--name-only", commit]
    completed = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", check=True, timeout=90)
    files: list[str] = []
    for raw in completed.stdout.splitlines():
        name = raw.strip().replace("\\", "/")
        parts = {part.lower() for part in PurePosixPath(name).parts}
        basename = PurePosixPath(name).name.lower()
        if not name.endswith(".py") or parts.intersection(EXCLUDED_PARTS):
            continue
        if basename in {"test.py", "tests.py"} or basename.startswith("test_") or basename.endswith("_test.py"):
            continue
        files.append(name)
    return sorted(files)


def file_anchor_scores(files: list[str], problem: str) -> tuple[dict[str, float], dict[str, list[str]]]:
    """Score only issue-to-path/module correspondence; no symbol resolution."""
    signals = extract_issue_signals(problem)
    module_hints, configured_hints = _module_like_hints(problem)
    title_terms = set(split_identifier(problem.splitlines()[0] if problem.strip() else ""))
    raw = {name: 0.0 for name in files}
    evidence: dict[str, list[str]] = defaultdict(list)
    for name in files:
        lowered = normalized_path(name)
        path_terms = set(split_identifier(name))
        overlap = path_terms.intersection(title_terms)
        if overlap:
            raw[name] += 0.18 * min(3, len(overlap))
            evidence[name].append("title-path:" + ",".join(sorted(overlap)))
        for hint in signals.file_hints:
            if path_suffix_matches(name, hint):
                raw[name] = max(raw[name], 1.20)
                evidence[name].append(f"path:{hint}")
        for hint in module_hints | configured_hints:
            if _module_file_matches(name, hint):
                value = 1.15 if hint in configured_hints else 0.85
                raw[name] = max(raw[name], value)
                evidence[name].append(("configured-module:" if hint in configured_hints else "module:") + hint)
        # A final basename match is intentionally weak: it can be a symptom.
        stem = PurePosixPath(lowered).stem
        if stem in signals.strong_symbols:
            raw[name] = max(raw[name], 0.38)
            evidence[name].append(f"basename:{stem}")
    return minmax_scale(raw), {name: sorted(set(values)) for name, values in evidence.items()}


def lexical_query(problem: str) -> list[str]:
    """Keep issue words, including code identifiers, but suppress tiny noise."""
    counts = Counter(split_identifier(problem))
    return [token for token, _ in counts.most_common(60) if len(token) >= 3]


def complete_file_lexical_scores(
    files: list[str], repository: Path, commit: str, problem: str,
) -> tuple[dict[str, float], dict[str, list[str]]]:
    """Search complete source files at ``commit`` and compute a TF-IDF view.

    ``git grep`` reads the historical tree directly, so dirty working trees
    cannot leak into the experiment.  We tokenize every returned source line
    locally; parsed functions and statement graphs are never consulted.
    """
    query = lexical_query(problem)
    raw = {name: 0.0 for name in files}
    evidence: dict[str, list[str]] = defaultdict(list)
    if not query:
        return raw, evidence
    command = ["git", "-C", str(repository), "grep", "-n", "-I", "-i", "-F"]
    for token in query:
        command.extend(("-e", token))
    command.extend((commit, "--", "*.py"))
    completed = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120, check=False)
    per_file: dict[str, Counter[str]] = defaultdict(Counter)
    prefix = f"{commit}:"
    wanted = set(files)
    query_set = set(query)
    for line in completed.stdout.splitlines():
        if not line.startswith(prefix):
            continue
        remainder = line[len(prefix):]
        parts = remainder.split(":", 2)
        if len(parts) != 3:
            continue
        name, _number, source = parts
        name = name.replace("\\", "/")
        if name not in wanted:
            continue
        tokens = Counter(split_identifier(source))
        for token in query_set:
            if tokens[token]:
                per_file[name][token] += tokens[token]
    document_frequency: Counter[str] = Counter()
    for counts in per_file.values():
        document_frequency.update(counts)
    file_count = max(1, len(files))
    for name, counts in per_file.items():
        contributions: list[tuple[float, str]] = []
        for token, frequency in counts.items():
            idf = math.log(1.0 + (file_count + 0.5) / (document_frequency[token] + 0.5))
            contribution = idf * math.log1p(frequency)
            raw[name] += contribution
            contributions.append((contribution, token))
        evidence[name] = [token for _score, token in sorted(contributions, reverse=True)[:8]]
    return minmax_scale(raw), evidence


def import_graph(bundle: GraphBundle) -> dict[str, list[tuple[str, float, str]]]:
    """Project only explicit file ``imports`` edges; call/class edges are ignored."""
    labels = {
        index: label
        for index, (kind, label) in enumerate(zip(bundle.repository_graph.node_types, bundle.repository_graph.node_labels))
        if kind == "file"
    }
    adjacency: dict[str, list[tuple[str, float, str]]] = defaultdict(list)
    for source, target in bundle.repository_graph.edges.get("imports", []):
        if source not in labels or target not in labels:
            continue
        left, right = labels[source], labels[target]
        adjacency[left].append((right, 0.75, "imports"))
        adjacency[right].append((left, 0.30, "imported-by"))
    return adjacency


def import_propagation_scores(
    files: list[str], anchors: dict[str, float], lexical: dict[str, float], bundle: GraphBundle,
) -> tuple[dict[str, float], dict[str, list[str]]]:
    """One transparent hop from lexical/path seeds through imports."""
    seed = {name: 0.45 * anchors.get(name, 0.0) + 0.55 * lexical.get(name, 0.0) for name in files}
    adjacency = import_graph(bundle)
    raw = {name: 0.0 for name in files}
    reasons: dict[str, list[tuple[float, str]]] = defaultdict(list)
    for source, value in seed.items():
        if value <= 0.0:
            continue
        edges = adjacency.get(source, [])
        if not edges:
            continue
        by_relation: dict[str, list[tuple[str, float, str]]] = defaultdict(list)
        for edge in edges:
            by_relation[edge[2]].append(edge)
        for relation_edges in by_relation.values():
            total = sum(weight for _target, weight, _relation in relation_edges) or 1.0
            for target, weight, relation in relation_edges:
                score = value * weight / total
                raw[target] += score
                reasons[target].append((score, f"{relation}:{source}"))
    return minmax_scale(raw), {
        name: [reason for _score, reason in sorted(values, reverse=True)[:3]]
        for name, values in reasons.items()
    }


def minmax_scale(values: dict[str, float]) -> dict[str, float]:
    maximum = max(values.values(), default=0.0)
    if maximum <= 0.0:
        return {name: 0.0 for name in values}
    return {name: value / maximum for name, value in values.items()}


def positive_order(values: dict[str, float]) -> list[str]:
    return sorted((name for name, score in values.items() if score > 0.0), key=lambda name: (-values[name], name))


def gold_files(row: dict, files: list[str]) -> list[str]:
    changed = patch_changed_old_lines(str(row["patch"]))
    universe = set(files)
    return sorted(name for name in changed if name in universe)


def hit_at(order: list[str], gold: list[str], cutoff: int) -> int:
    return int(bool(set(order[:cutoff]).intersection(gold)))


def process_instance(row: dict, graph_cache: Path, repository_cache: Path, topk: int) -> dict:
    instance_id = str(row["instance_id"])
    repository = repository_cache / str(row["repo"]).replace("/", "__")
    bundle = load_bundle(graph_cache / f"{instance_id}.pkl.gz")
    files = production_python_files(repository, str(row["base_commit"]))
    anchors, anchor_evidence = file_anchor_scores(files, str(row["problem_statement"]))
    lexical, lexical_evidence = complete_file_lexical_scores(files, repository, str(row["base_commit"]), str(row["problem_statement"]))
    imports, import_evidence = import_propagation_scores(files, anchors, lexical, bundle)
    rankings = [positive_order(values) for values in (anchors, lexical, imports)]
    order, rrf_scores = reciprocal_rank_fusion(rankings)
    # Keep deterministic zero-evidence files at the tail for complete ranks.
    order.extend(name for name in files if name not in set(order))
    gold = gold_files(row, files)
    return {
        "version": VERSION,
        "instance_id": instance_id,
        "gold_files": gold,
        "file_count": len(files),
        "candidate_order": order,
        "candidate_topk": order[:topk],
        "metrics": {f"top{cutoff}": hit_at(order, gold, cutoff) for cutoff in (1, 3, 5, 20, 40, 50)},
        "channels": {
            "path_module_anchor": anchors,
            "complete_file_lexical": lexical,
            "file_import_propagation": imports,
            "rrf": rrf_scores,
        },
        "evidence": {
            "path_module_anchor": anchor_evidence,
            "complete_file_lexical": lexical_evidence,
            "file_import_propagation": import_evidence,
        },
    }


def write_summary(records: list[dict], output: Path, failures: list[dict]) -> None:
    total = len(records)
    summary = {
        "version": VERSION,
        "instances": total,
        "failures": len(failures),
        "metrics": {
            f"top{cutoff}": sum(record["metrics"][f"top{cutoff}"] for record in records)
            for cutoff in (1, 3, 5, 20, 40, 50)
        },
    }
    summary["rates"] = {name: value / max(1, total) for name, value in summary["metrics"].items()}
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (output / "records.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    (output / "failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/swebench_lite_test.jsonl"))
    parser.add_argument("--graph-cache", type=Path, default=Path(".cache/frugalloc/graphs"))
    parser.add_argument("--repository-cache", type=Path, default=Path(".cache/frugalloc/repos"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--topk", type=int, default=50)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = [json.loads(line) for line in args.dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit:
        rows = rows[:args.limit]
    completed: dict[str, dict] = {}
    records_path = args.output_dir / "records.jsonl"
    if args.resume and records_path.exists():
        completed = {record["instance_id"]: record for record in (json.loads(line) for line in records_path.read_text(encoding="utf-8").splitlines() if line.strip())}
    failures: list[dict] = []
    for position, row in enumerate(rows, start=1):
        instance_id = str(row["instance_id"])
        if instance_id in completed:
            continue
        print(f"[{position}/{len(rows)}] {instance_id}", flush=True)
        try:
            completed[instance_id] = process_instance(row, args.graph_cache, args.repository_cache, args.topk)
        except Exception as exc:
            failure = {"instance_id": instance_id, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
            failures.append(failure)
            print(f"  FAILED: {failure['error']}", flush=True)
        ordered = [completed[str(item["instance_id"])] for item in rows if str(item["instance_id"]) in completed]
        write_summary(ordered, args.output_dir, failures)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
