#!/usr/bin/env python3
"""Evaluate a deterministic heterogeneous static-graph Stage 1 prototype."""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import pandas as pd

from swebench_stage1_file_relation_v9 import split_name
from swebench_static_stage1 import (
    Method,
    build_typed_namespace_graph,
    dataset_frame,
    ensure_checkout,
    extract_issue_signals,
    extract_methods,
    mark_gold,
    rank_methods,
)


@dataclass
class RichRelations:
    import_callees: list[set[int]]
    import_callers: list[set[int]]
    overrides: list[set[int]]
    implementations: list[set[int]]


@dataclass(frozen=True)
class Variant:
    name: str
    protect: int
    promote: int
    threshold: float
    anchor_only: bool = False


VARIANTS = (
    Variant("v10_anchor_p15_k1_t175", 15, 1, 1.75, True),
    Variant("v10_anchor_p15_k2_t175", 15, 2, 1.75, True),
    Variant("v10_anchor_p10_k2_t135", 10, 2, 1.35, True),
    Variant("v10_hybrid_p15_k1_t110", 15, 1, 1.10),
    Variant("v10_hybrid_p10_k2_t135", 10, 2, 1.35),
)


PROSE_LINE_RE = re.compile(
    r"(?im)\bat\s+([A-Za-z0-9_./\\-]+\.py)\s+(?:at\s+|in\s+|:\s*)?(?:line\s+)?(\d+)\s*(?:line)?"
)
TRACE_LINE_RE = re.compile(r"""(?im)\bFile\s+["']([^"']+\.py)["']\s*,\s*line\s+(\d+)""")
COLON_LINE_RE = re.compile(r"(?im)([A-Za-z0-9_./\\-]+\.py):(\d+)")


def dotted_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = dotted_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    if isinstance(node, ast.Subscript):
        return dotted_name(node.value)
    return ""


def module_name(file_name: str) -> str:
    path = PurePosixPath(file_name)
    parts = list(path.with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def resolve_relative_module(file_name: str, level: int, imported: str | None) -> str:
    if level == 0:
        return imported or ""
    current = module_name(file_name).split(".") if module_name(file_name) else []
    if PurePosixPath(file_name).name != "__init__.py" and current:
        current.pop()
    if level > 1:
        current = current[: max(0, len(current) - level + 1)]
    if imported:
        current.extend(imported.split("."))
    return ".".join(current)


class FileStructureVisitor(ast.NodeVisitor):
    def __init__(self, file_name: str) -> None:
        self.file_name = file_name
        self.class_stack: list[str] = []
        self.class_bases: dict[tuple[str, str], tuple[str, ...]] = {}
        self.imports: dict[str, str] = {}

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            bound = alias.asname or alias.name.split(".", 1)[0]
            self.imports[bound] = alias.name if alias.asname else bound

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        source = resolve_relative_module(self.file_name, node.level, node.module)
        for alias in node.names:
            if alias.name == "*":
                continue
            bound = alias.asname or alias.name
            self.imports[bound] = ".".join(part for part in (source, alias.name) if part)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.class_stack.append(node.name)
        qualname = ".".join(self.class_stack)
        bases = tuple(name for name in (dotted_name(base) for base in node.bases) if name)
        self.class_bases[(self.file_name, qualname)] = bases
        self.generic_visit(node)
        self.class_stack.pop()


def parse_file_structure(repo: Path, methods: list[Method]) -> tuple[
    dict[str, dict[str, str]],
    dict[tuple[str, str], tuple[str, ...]],
]:
    imports: dict[str, dict[str, str]] = {}
    class_bases: dict[tuple[str, str], tuple[str, ...]] = {}
    for file_name in sorted({method.file for method in methods}):
        path = repo / file_name
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
        except (OSError, SyntaxError, ValueError):
            continue
        visitor = FileStructureVisitor(file_name)
        visitor.visit(tree)
        imports[file_name] = visitor.imports
        class_bases.update(visitor.class_bases)
    return imports, class_bases


def method_class_qualname(method: Method) -> str:
    parts = method.qualname.split(".")
    return ".".join(parts[:-1]) if len(parts) > 1 else ""


def normalize_source_path(value: str) -> str:
    return re.sub(r"/+", "/", value.replace("\\", "/")).lower().lstrip("./")


def extract_line_anchors(problem: str) -> list[tuple[str, int, float, str]]:
    anchors: dict[tuple[str, int], tuple[float, str]] = {}
    for pattern, weight, reason in (
        (TRACE_LINE_RE, 2.20, "trace_line"),
        (COLON_LINE_RE, 3.00, "issue_line"),
        (PROSE_LINE_RE, 3.50, "issue_line"),
    ):
        for match in pattern.finditer(problem):
            path = normalize_source_path(match.group(1))
            line = int(match.group(2))
            key = (path, line)
            previous = anchors.get(key)
            if previous is None or weight > previous[0]:
                anchors[key] = (weight, reason)
    return [(path, line, weight, reason) for (path, line), (weight, reason) in anchors.items()]


def source_path_matches(method_file: str, anchor_path: str) -> bool:
    method_path = normalize_source_path(method_file)
    return (
        anchor_path == method_path
        or anchor_path.endswith("/" + method_path)
        or method_path.endswith("/" + anchor_path)
    )


def build_rich_relations(repo: Path, methods: list[Method]) -> RichRelations:
    size = len(methods)
    import_callees = [set() for _ in methods]
    import_callers = [set() for _ in methods]
    overrides = [set() for _ in methods]
    implementations = [set() for _ in methods]
    imports, class_bases = parse_file_structure(repo, methods)

    files_by_module: dict[str, set[str]] = defaultdict(set)
    by_file_short: dict[tuple[str, str], list[int]] = defaultdict(list)
    by_file_class_short: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    by_class_short: dict[tuple[str, str], list[int]] = defaultdict(list)
    classes_by_short: dict[str, list[tuple[str, str]]] = defaultdict(list)
    methods_by_class: dict[tuple[str, str], list[int]] = defaultdict(list)
    for idx, method in enumerate(methods):
        module = module_name(method.file)
        files_by_module[module].add(method.file)
        by_file_short[(method.file, method.short_name)].append(idx)
        class_qualname = method_class_qualname(method)
        if class_qualname:
            class_short = class_qualname.rsplit(".", 1)[-1]
            by_file_class_short[(method.file, class_short, method.short_name)].append(idx)
            by_class_short[(class_short, method.short_name)].append(idx)
            methods_by_class[(method.file, class_qualname)].append(idx)
    for key in class_bases:
        classes_by_short[key[1].rsplit(".", 1)[-1]].append(key)

    def resolve_target(full_name: str) -> set[int]:
        parts = [part for part in full_name.split(".") if part]
        if len(parts) < 2:
            return set()
        short = parts[-1]
        targets: set[int] = set()
        module = ".".join(parts[:-1])
        for file_name in files_by_module.get(module, ()):
            targets.update(by_file_short.get((file_name, short), ()))
        if len(parts) >= 3:
            module = ".".join(parts[:-2])
            class_name = parts[-2]
            for file_name in files_by_module.get(module, ()):
                targets.update(by_file_class_short.get((file_name, class_name, short), ()))
        return targets if len(targets) <= 12 else set()

    for idx, method in enumerate(methods):
        aliases = imports.get(method.file, {})
        for call in method.calls:
            parts = call.split(".")
            if not parts:
                continue
            if parts[0] in {"self", "cls", "super"}:
                continue
            if parts[0] in aliases:
                full_name = ".".join([aliases[parts[0]], *parts[1:]])
            elif len(parts) == 1 and parts[0] in aliases:
                full_name = aliases[parts[0]]
            else:
                continue
            for target in resolve_target(full_name):
                if target == idx:
                    continue
                import_callees[idx].add(target)
                import_callers[target].add(idx)

    for subclass_key, bases in class_bases.items():
        subclass_methods = methods_by_class.get(subclass_key, ())
        if not subclass_methods:
            continue
        for base in bases:
            base_short = base.rsplit(".", 1)[-1]
            base_classes = classes_by_short.get(base_short, ())
            if not base_classes or len(base_classes) > 6:
                continue
            for subclass_method in subclass_methods:
                short = methods[subclass_method].short_name
                targets: set[int] = set()
                for base_file, base_qualname in base_classes:
                    for target in methods_by_class.get((base_file, base_qualname), ()):
                        if methods[target].short_name == short:
                            targets.add(target)
                if len(targets) > 8:
                    continue
                for target in targets:
                    if target == subclass_method:
                        continue
                    overrides[subclass_method].add(target)
                    implementations[target].add(subclass_method)

    assert all(len(values) == size or not values for values in (import_callees, import_callers, overrides, implementations))
    return RichRelations(import_callees, import_callers, overrides, implementations)


def explicit_seed_scores(
    methods: list[Method],
    problem: str,
    static_order: list[Method],
) -> tuple[list[float], set[int], list[set[str]]]:
    signals = extract_issue_signals(problem)
    index = {id(method): idx for idx, method in enumerate(methods)}
    static_rank = {index[id(method)]: rank for rank, method in enumerate(static_order, start=1)}
    scores = [0.0 for _ in methods]
    explicit: set[int] = set()
    anchor_reasons = [set() for _ in methods]
    file_candidates: dict[str, list[int]] = defaultdict(list)
    for idx, method in enumerate(methods):
        short = method.short_name.lower()
        class_name = method.class_name.lower()
        qualified = method.qualname.lower()
        exact_method = short in signals.method_symbols
        exact_qualified = any(
            symbol.endswith(qualified)
            or (class_name and symbol.endswith(f"{class_name}.{short}"))
            for symbol in signals.qualified_symbols
        )
        exact_file = any(
            method.file.lower() == hint or method.file.lower().endswith("/" + hint)
            for hint in signals.file_hints
        )
        if exact_method:
            scores[idx] = max(scores[idx], 1.75)
            explicit.add(idx)
            anchor_reasons[idx].add("issue_method")
        if exact_qualified:
            scores[idx] = max(scores[idx], 2.20)
            explicit.add(idx)
            anchor_reasons[idx].add("issue_qualified")
        if method.entity_score >= 18:
            scores[idx] = max(scores[idx], 1.35 + min(0.85, method.entity_score / 60.0))
            explicit.add(idx)
            anchor_reasons[idx].add("issue_entity")
        if exact_file:
            file_candidates[method.file].append(idx)
    for indices in file_candidates.values():
        indices.sort(key=lambda idx: (
            -(methods[idx].entity_score + methods[idx].lexical_score + methods[idx].behavior_score),
            static_rank.get(idx, 10**9),
        ))
        for position, idx in enumerate(indices[:3], start=1):
            scores[idx] = max(scores[idx], 1.15 / math.sqrt(position))
            explicit.add(idx)
            anchor_reasons[idx].add("issue_file")
    for anchor_path, line, weight, reason in extract_line_anchors(problem):
        for idx, method in enumerate(methods):
            if source_path_matches(method.file, anchor_path) and method.start <= line <= method.end:
                scores[idx] = max(scores[idx], weight)
                explicit.add(idx)
                anchor_reasons[idx].add(reason)
    if not explicit:
        for rank, method in enumerate(static_order[:5], start=1):
            scores[index[id(method)]] = 0.50 / math.sqrt(rank)
    return scores, explicit, anchor_reasons


def graph_support(
    methods: list[Method],
    problem: str,
    static_order: list[Method],
    rich: RichRelations,
) -> tuple[list[float], list[set[str]], set[int]]:
    base = build_typed_namespace_graph(methods)
    seeds, explicit, anchor_reasons = explicit_seed_scores(methods, problem, static_order)
    support = [0.0 for _ in methods]
    reasons = [set() for _ in methods]
    for idx, seed_score in enumerate(seeds):
        methods[idx].anchor_score = seed_score
        if seed_score > 0:
            support[idx] = seed_score
            if idx in explicit:
                reasons[idx].update(anchor_reasons[idx] or {"explicit_anchor"})

    strong_edges = (
        ("field_definer", base.field_definers, 1.25),
        ("callee", base.callees, 1.05),
        ("import_callee", rich.import_callees, 1.18),
        ("implementation", rich.implementations, 1.30),
    )
    weak_edges = (
        ("field_user", base.field_users, 0.45),
        ("caller", base.callers, 0.38),
        ("import_caller", rich.import_callers, 0.42),
        ("base_override", rich.overrides, 0.58),
        ("shared_state", base.shared_state, 0.30),
    )
    frontier: dict[int, float] = {idx: score for idx, score in enumerate(seeds) if score > 0}
    for depth, decay in ((1, 1.0), (2, 0.56)):
        next_frontier: dict[int, float] = {}
        for source, source_score in frontier.items():
            for relation_name, adjacency, weight in (*strong_edges, *weak_edges):
                for target in adjacency[source]:
                    candidate_score = source_score * weight * decay
                    if candidate_score > support[target]:
                        support[target] = candidate_score
                    if relation_name in {"field_definer", "callee", "import_callee", "implementation"}:
                        reasons[target].add(f"{relation_name}@{depth}")
                    if depth == 1 and relation_name in {"field_definer", "callee", "import_callee", "implementation"}:
                        next_frontier[target] = max(next_frontier.get(target, 0.0), candidate_score)
        frontier = next_frontier

    for idx, method in enumerate(methods):
        lexical = method.lexical_score + method.behavior_score + method.entity_score
        support[idx] += min(0.30, lexical / 200.0)
    return support, reasons, explicit


def load_base_order(base_dir: Path, instance_id: str, methods: list[Method], static_order: list[Method]) -> list[Method]:
    by_label = {method.label: method for method in methods}
    path = base_dir / instance_id / "candidates.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    fixed = [by_label[row["method"]] for row in rows if row["method"] in by_label]
    fixed_ids = {id(method) for method in fixed}
    return [*fixed, *(method for method in static_order if id(method) not in fixed_ids)]


def candidate_orders(
    methods: list[Method],
    base_order: list[Method],
    support: list[float],
    reasons: list[set[str]],
    explicit: set[int],
) -> tuple[dict[str, list[Method]], dict[str, list[dict]]]:
    index = {id(method): idx for idx, method in enumerate(methods)}
    original_base_indices = [index[id(method)] for method in base_order]
    seen_labels: set[str] = set()
    unique_base_indices: list[int] = []
    duplicate_base_indices: list[int] = []
    for idx in original_base_indices:
        if methods[idx].label in seen_labels:
            duplicate_base_indices.append(idx)
        else:
            seen_labels.add(methods[idx].label)
            unique_base_indices.append(idx)
    base_indices = [*unique_base_indices, *duplicate_base_indices]
    base_rank = {idx: rank for rank, idx in enumerate(base_indices, start=1)}
    candidates = [
        idx for idx in range(len(methods))
        if reasons[idx] and support[idx] > 0
    ]
    candidates.sort(key=lambda idx: (
        -support[idx],
        -methods[idx].entity_score,
        -methods[idx].lexical_score,
        base_rank.get(idx, 10**9),
        methods[idx].file,
        methods[idx].start,
    ))
    orders: dict[str, list[Method]] = {
        "base_v7": base_order,
        "v10_dedup": [methods[idx] for idx in base_indices],
    }
    diagnostics: dict[str, list[dict]] = {"base_v7": [], "v10_dedup": []}
    for variant in VARIANTS:
        variant_candidates = candidates
        if variant.anchor_only:
            variant_candidates = sorted(candidates, key=lambda idx: (
                -methods[idx].anchor_score,
                -methods[idx].entity_score,
                -methods[idx].lexical_score,
                base_rank.get(idx, 10**9),
                methods[idx].file,
                methods[idx].start,
            ))
        head = base_indices[:variant.protect]
        selected = list(head)
        selected_set = set(selected)
        promoted: list[dict] = []
        for idx in variant_candidates:
            if len(promoted) >= variant.promote:
                break
            candidate_score = methods[idx].anchor_score if variant.anchor_only else support[idx]
            if idx in selected_set or candidate_score < variant.threshold:
                continue
            if variant.anchor_only and idx not in explicit:
                continue
            # Only explicit anchors or strong directed paths may displace a
            # proven baseline Top20 candidate.
            strong = idx in explicit or any(
                reason.startswith(("field_definer", "import_callee", "implementation", "callee@1"))
                for reason in reasons[idx]
            )
            if not strong:
                continue
            selected.append(idx)
            selected_set.add(idx)
            promoted.append({
                "method": methods[idx].label,
                "base_rank": base_rank.get(idx),
                "score": round(candidate_score, 6),
                "graph_score": round(support[idx], 6),
                "reasons": sorted(reasons[idx]),
                "is_explicit_seed": idx in explicit,
                "is_gold": method_bool(methods[idx].is_gold),
            })
        for idx in base_indices:
            if len(selected) >= 20:
                break
            if idx not in selected_set:
                selected.append(idx)
                selected_set.add(idx)
        remainder = [idx for idx in base_indices if idx not in selected_set]
        outside = [idx for idx in candidates if idx not in selected_set and idx not in set(remainder)]
        orders[variant.name] = [methods[idx] for idx in [*selected, *remainder, *outside]]
        diagnostics[variant.name] = promoted
    return orders, diagnostics


def method_bool(value: bool) -> bool:
    return bool(value)


def write_instance(
    output: Path,
    instance_id: str,
    order: list[Method],
    gold: list[str],
    unmapped: list[str],
    promotions: list[dict],
) -> dict:
    instance_dir = output / instance_id
    instance_dir.mkdir(parents=True, exist_ok=True)
    ranked = order[:100]
    with (instance_dir / "candidates.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ("candidate_id", "final_rank", "method", "file", "start", "end", "lines", "is_gold")
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for rank, method in enumerate(ranked, start=1):
            writer.writerow({
                "candidate_id": f"C{rank}",
                "final_rank": rank,
                "method": method.label,
                "file": method.file,
                "start": method.start,
                "end": method.end,
                "lines": method.lines,
                "is_gold": int(method.is_gold),
            })
    hits = {f"top{k}": int(any(method.is_gold for method in ranked[:k])) for k in (1, 3, 5, 10, 20, 50, 100)}
    payload = {
        "instance_id": instance_id,
        "split": split_name(instance_id),
        **hits,
        "gold_methods": gold,
        "unmapped_patch_files": unmapped,
        "promotions": promotions,
    }
    (instance_dir / "manifest.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def process(row: pd.Series, args: argparse.Namespace) -> dict[str, dict]:
    instance_id = str(row["instance_id"])
    repo = ensure_checkout(str(row["repo"]), str(row["base_commit"]), args.repo_cache)
    methods = extract_methods(repo)
    gold, unmapped = mark_gold(methods, str(row["patch"]))
    static_order = rank_methods(methods, str(row["problem_statement"]))
    base_order = load_base_order(args.base_dir, instance_id, methods, static_order)
    rich = build_rich_relations(repo, methods)
    support, reasons, explicit = graph_support(methods, str(row["problem_statement"]), static_order, rich)
    orders, diagnostics = candidate_orders(methods, base_order, support, reasons, explicit)
    return {
        name: write_instance(args.output_dir / name, instance_id, order, gold, unmapped, diagnostics[name])
        for name, order in orders.items()
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="SWE-bench/SWE-bench_Lite")
    parser.add_argument("--split", default="test")
    parser.add_argument("--instances-file", type=Path)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--repo-cache", type=Path, default=Path(".cache/frugalloc/repos"))
    parser.add_argument("--dataset-cache", type=Path, default=Path(".cache/frugalloc/datasets"))
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=Path("outputs/lite_full300_stage1_static_multichannel_rrf_v7_final_20260719"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    frame = dataset_frame(args.dataset, args.split, args.dataset_cache)
    if args.instances_file:
        wanted = {
            line.strip()
            for line in args.instances_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        frame = frame[frame["instance_id"].isin(wanted)]
    if args.limit > 0:
        frame = frame.head(args.limit)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summaries: dict[str, list[dict]] = defaultdict(list)
    failures: list[dict] = []
    for position, (_, row) in enumerate(frame.iterrows(), start=1):
        instance_id = str(row["instance_id"])
        print(f"[{position}/{len(frame)}] {instance_id}", flush=True)
        try:
            result = process(row, args)
        except Exception as exc:
            failures.append({"instance_id": instance_id, "error": f"{type(exc).__name__}: {exc}"})
            print(f"FAILED {instance_id}: {type(exc).__name__}: {exc}", flush=True)
            continue
        for name, summary in result.items():
            summaries[name].append(summary)
    for name, rows in summaries.items():
        with (args.output_dir / name / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (args.output_dir / "failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
