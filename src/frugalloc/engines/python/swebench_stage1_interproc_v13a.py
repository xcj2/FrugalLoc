#!/usr/bin/env python3
"""V13-A: query-conditioned interprocedural summaries and backward slicing.

This stage consumes the complete V11 graph caches. It does not call a model,
execute tests, inspect the gold patch while ranking, or rebuild repositories.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import textwrap
import traceback
from collections import defaultdict, deque
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from swebench_program_graph_v11 import GraphBundle, LocalProgramGraph, load_bundle
from swebench_stage1_file_relation_v9 import split_name
from swebench_stage1_program_graph_v11 import (
    VARIANTS,
    FusionVariant,
    fuse,
    gold_labels,
    normalize,
)
from swebench_static_stage1 import dataset_frame, extract_issue_signals, split_identifier


VERSION = "swebench-static-interproc-v13a"
BASE_VARIANT = next(
    variant for variant in VARIANTS if variant.name == "v11_complete_bm25_125"
)


@dataclass(frozen=True)
class InterprocConfig:
    name: str
    seed_methods: int
    depth: int
    interproc_weight: float
    degree_power: float = 0.5
    pool_size: int = 0


@dataclass(frozen=True)
class Dependency:
    target: int
    relation: str
    weight: float
    statement: str


@dataclass
class MethodEvidence:
    score: float = 0.0
    direct_score: float = 0.0
    best_relation: str = ""
    source_method: int = -1
    statement: str = ""
    depth: int = 0


def terminal_name(value: str) -> str:
    return value.rsplit(".", 1)[-1].lower()


def expression_name(node: ast.AST | None) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = expression_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    if isinstance(node, ast.Subscript):
        return expression_name(node.value)
    return ""


class DirectExpressionVisitor(ast.NodeVisitor):
    """Visit expressions in one statement without descending into child blocks."""

    def __init__(self) -> None:
        self.calls: set[str] = set()
        self.exceptions: set[str] = set()

    def generic_visit(self, node: ast.AST) -> None:
        for _, value in ast.iter_fields(node):
            values = value if isinstance(value, list) else [value]
            for child in values:
                if not isinstance(child, ast.AST):
                    continue
                if isinstance(child, ast.stmt):
                    continue
                self.visit(child)

    def visit_Call(self, node: ast.Call) -> None:
        name = expression_name(node.func)
        if name:
            self.calls.add(name)
        self.generic_visit(node)

    def visit_Raise(self, node: ast.Raise) -> None:
        if isinstance(node.exc, ast.Call):
            name = expression_name(node.exc.func)
        else:
            name = expression_name(node.exc)
        if name:
            self.exceptions.add(name)
        self.generic_visit(node)


def parse_direct_statement(text: str) -> DirectExpressionVisitor:
    visitor = DirectExpressionVisitor()
    try:
        tree = ast.parse(textwrap.dedent(text))
    except (IndentationError, SyntaxError, ValueError):
        return visitor
    if not tree.body:
        return visitor
    statement = tree.body[0]
    visitor.visit(statement)
    if isinstance(statement, ast.Try):
        for handler in statement.handlers:
            name = expression_name(handler.type)
            if name:
                visitor.exceptions.add(name)
    return visitor


def statement_tokens(graph: LocalProgramGraph, node: int) -> set[str]:
    values = [
        *graph.definitions.get(node, ()),
        *graph.uses.get(node, ()),
    ]
    kind, _, _, _ = graph.nodes[node]
    values.append(kind)
    text = graph.statement_text.get(node, "")
    if text:
        values.append(text.splitlines()[0][:500])
    return set(split_identifier(" ".join(values)))


def dependency_maps(
    graph: LocalProgramGraph,
) -> tuple[dict[int, set[int]], dict[int, set[int]]]:
    """Return backward data dependencies and control dependencies."""
    data_predecessors: dict[int, set[int]] = defaultdict(set)
    control_predecessors: dict[int, set[int]] = defaultdict(set)
    for source, target in graph.ddg_edges:
        data_predecessors[target].add(source)
    for source, target in graph.cdg_edges:
        control_predecessors[target].add(source)
    return data_predecessors, control_predecessors


def backward_slice(
    graph: LocalProgramGraph,
    roots: dict[int, float],
    max_depth: int = 4,
) -> dict[int, float]:
    data_predecessors, control_predecessors = dependency_maps(graph)
    scores = dict(roots)
    queue = deque((node, value, 0) for node, value in roots.items())
    while queue:
        node, value, depth = queue.popleft()
        if depth >= max_depth:
            continue
        for predecessor in data_predecessors.get(node, ()):
            propagated = value * 0.88
            if propagated > scores.get(predecessor, 0.0):
                scores[predecessor] = propagated
                queue.append((predecessor, propagated, depth + 1))
        for predecessor in control_predecessors.get(node, ()):
            propagated = value * 0.68
            if propagated > scores.get(predecessor, 0.0):
                scores[predecessor] = propagated
                queue.append((predecessor, propagated, depth + 1))
    return scores


def method_node_maps(bundle: GraphBundle) -> tuple[dict[int, set[int]], dict[int, set[int]]]:
    callees: dict[int, set[int]] = defaultdict(set)
    callers: dict[int, set[int]] = defaultdict(set)
    method_count = len(bundle.methods)
    for source, target in bundle.repository_graph.edges.get("calls", ()):
        if source < method_count and target < method_count:
            callees[source].add(target)
            callers[target].add(source)
    return callees, callers


def field_flow_maps(
    bundle: GraphBundle,
) -> tuple[dict[int, dict[str, set[int]]], dict[int, set[int]]]:
    method_count = len(bundle.methods)
    readers_by_field: dict[int, set[int]] = defaultdict(set)
    writers_by_field: dict[int, set[int]] = defaultdict(set)
    for method_node, field_node in bundle.repository_graph.edges.get("reads_field", ()):
        if method_node < method_count:
            readers_by_field[field_node].add(method_node)
    for method_node, field_node in bundle.repository_graph.edges.get("writes_field", ()):
        if method_node < method_count:
            writers_by_field[field_node].add(method_node)
    writers_for_reader: dict[int, dict[str, set[int]]] = defaultdict(
        lambda: defaultdict(set)
    )
    readers_for_writer: dict[int, set[int]] = defaultdict(set)
    for field_node, readers in readers_by_field.items():
        writers = writers_by_field.get(field_node, set())
        if len(readers) > 80 or len(writers) > 80:
            continue
        label = bundle.repository_graph.node_labels[field_node]
        field_name = label.rsplit(".", 1)[-1].lower()
        for reader in readers:
            writers_for_reader[reader][field_name].update(writers - {reader})
        for writer in writers:
            readers_for_writer[writer].update(readers - {writer})
    return {
        reader: dict(fields)
        for reader, fields in writers_for_reader.items()
    }, readers_for_writer


class InterproceduralAnalyzer:
    def __init__(self, bundle: GraphBundle, problem: str) -> None:
        self.bundle = bundle
        self.problem = problem
        self.signals = extract_issue_signals(problem)
        self.issue_tokens = set(self.signals.query_tokens)
        self.strong_tokens = set(self.signals.strong_symbols)
        self.method_symbols = set(self.signals.method_symbols)
        self.graphs = {graph.method_index: graph for graph in bundle.local_graphs}
        self.callees, self.callers = method_node_maps(bundle)
        self.methods_by_terminal: dict[str, set[int]] = defaultdict(set)
        for idx, method in enumerate(bundle.methods):
            self.methods_by_terminal[terminal_name(method.qualname)].add(idx)
        self.writers_for_reader, self.readers_for_writer = field_flow_maps(bundle)
        self._dependency_cache: dict[tuple[int, bool, bool], list[Dependency]] = {}

    def direct_roots(self, method_index: int) -> dict[int, float]:
        graph = self.graphs.get(method_index)
        if graph is None:
            return {}
        roots: dict[int, float] = {}
        for node in graph.statement_text:
            tokens = statement_tokens(graph, node)
            overlap = tokens & self.issue_tokens
            if not overlap:
                continue
            strong = overlap & (self.strong_tokens | self.method_symbols)
            score = min(1.0, (
                sum(2.5 if token in strong else 1.0 for token in overlap)
                / math.sqrt(max(4, len(tokens)))
            ))
            if score > 0:
                roots[node] = score
        return roots

    def fallback_roots(self, method_index: int) -> dict[int, float]:
        graph = self.graphs.get(method_index)
        if graph is None:
            return {}
        roots = {
            node: 0.38
            for node in graph.statement_text
            if graph.nodes[node][0] in {"Return", "Raise"}
        }
        if roots:
            return roots
        terminal = [
            source
            for source, target in graph.cfg_edges
            if graph.nodes[target][0] == "EXIT" and source in graph.statement_text
        ]
        return {node: 0.25 for node in terminal}

    def resolve_calls(self, method_index: int, names: set[str]) -> set[int]:
        if not names:
            return set()
        terminals = {terminal_name(name) for name in names}
        resolved = {
            target
            for target in self.callees.get(method_index, ())
            if terminal_name(self.bundle.methods[target].qualname) in terminals
        }
        if resolved:
            return resolved
        return set()

    def dependencies(
        self,
        method_index: int,
        allow_fallback: bool = True,
        allow_callable_references: bool = False,
    ) -> list[Dependency]:
        cache_key = (method_index, allow_fallback, allow_callable_references)
        cached = self._dependency_cache.get(cache_key)
        if cached is not None:
            return cached
        graph = self.graphs.get(method_index)
        if graph is None:
            self._dependency_cache[cache_key] = []
            return []

        roots = self.direct_roots(method_index)
        direct = bool(roots)
        if not roots and allow_fallback:
            roots = self.fallback_roots(method_index)
        if not roots:
            self._dependency_cache[cache_key] = []
            return []
        sliced = backward_slice(graph, roots)
        dependencies: dict[tuple[int, str], Dependency] = {}
        for node, evidence in sliced.items():
            text = graph.statement_text.get(node, "")
            if not text:
                continue
            parsed = parse_direct_statement(text)
            kind = graph.nodes[node][0]
            if parsed.calls:
                role_weight = {
                    "Return": 1.00,
                    "Raise": 0.96,
                    "Assign": 0.92,
                    "AnnAssign": 0.92,
                    "If": 0.84,
                    "Assert": 0.88,
                }.get(kind, 0.72)
                relation = {
                    "Return": "return_value",
                    "Raise": "exception_source",
                    "Assign": "assigned_call",
                    "AnnAssign": "assigned_call",
                    "If": "predicate_call",
                    "Assert": "assertion_call",
                }.get(kind, "call_value")
                for target in self.resolve_calls(method_index, parsed.calls):
                    ambiguity = max(1, len(self.callers.get(target, ())))
                    weight = role_weight * evidence / math.sqrt(ambiguity)
                    key = (target, relation)
                    candidate = Dependency(target, relation, weight, text.splitlines()[0][:240])
                    if weight > dependencies.get(key, Dependency(-1, "", -1.0, "")).weight:
                        dependencies[key] = candidate

        sliced_uses = {
            terminal_name(name)
            for node in sliced
            for name in graph.uses.get(node, ())
        }
        if allow_callable_references:
            used_calls = {
                terminal_name(name)
                for node in sliced
                for name in parse_direct_statement(
                    graph.statement_text.get(node, "")
                ).calls
            }
            reference_weight = max(sliced.values(), default=0.0)
            for name in sliced_uses - used_calls:
                targets = self.methods_by_terminal.get(name, set())
                if not targets or len(targets) > 8:
                    continue
                for target in targets:
                    if target == method_index:
                        continue
                    same_file = (
                        self.bundle.methods[target].file
                        == self.bundle.methods[method_index].file
                    )
                    weight = (
                        reference_weight
                        * (0.82 if same_file else 0.58)
                        / math.sqrt(len(targets))
                    )
                    key = (target, "callable_reference")
                    candidate = Dependency(
                        target,
                        "callable_reference",
                        weight,
                        f"uses callable {name}",
                    )
                    if weight > dependencies.get(
                        key,
                        Dependency(-1, "", -1.0, ""),
                    ).weight:
                        dependencies[key] = candidate
        field_weight = max(sliced.values(), default=0.0) * (0.90 if direct else 0.62)
        for field_name, writers in self.writers_for_reader.get(method_index, {}).items():
            if field_name not in sliced_uses:
                continue
            for writer in writers:
                ambiguity = max(1, len(self.readers_for_writer.get(writer, ())))
                weight = field_weight / math.sqrt(ambiguity)
                key = (writer, "field_definition")
                dependencies[key] = Dependency(
                    writer,
                    "field_definition",
                    weight,
                    f"reads field {field_name}",
                )

        result = sorted(
            dependencies.values(),
            key=lambda dep: (-dep.weight, dep.target, dep.relation),
        )
        self._dependency_cache[cache_key] = result
        return result

    def evidence_channel(self, config: InterprocConfig) -> tuple[list[float], list[MethodEvidence]]:
        base_order, _ = fuse(self.bundle, BASE_VARIANT)
        evidence = [MethodEvidence() for _ in self.bundle.methods]
        seeds: dict[int, float] = {}
        for rank, method_index in enumerate(base_order[:config.seed_methods], start=1):
            base = 1.0 / math.sqrt(rank)
            direct = self.direct_roots(method_index)
            direct_score = max(direct.values(), default=0.0)
            explicit = max(
                (
                    self.bundle.channels.get(channel, [0.0] * len(self.bundle.methods))[method_index]
                    for channel in ("line", "entity", "pdg")
                ),
                default=0.0,
            )
            seed = max(base, direct_score, explicit)
            is_anchor = (
                rank <= 15
                or direct_score >= 0.35
                or self.bundle.channels.get("line", [0.0] * len(self.bundle.methods))[method_index] > 0
                or self.bundle.channels.get("entity", [0.0] * len(self.bundle.methods))[method_index] >= 0.65
                or self.bundle.channels.get("pdg", [0.0] * len(self.bundle.methods))[method_index] >= 0.65
            )
            if is_anchor:
                seeds[method_index] = seed
            evidence[method_index] = MethodEvidence(
                score=seed * 0.18,
                direct_score=direct_score,
                best_relation="seed",
                source_method=method_index,
                depth=0,
            )

        queue = deque((idx, value, 0) for idx, value in seeds.items())
        best_state = {(idx, 0): value for idx, value in seeds.items()}
        while queue:
            source, value, depth = queue.popleft()
            if depth >= config.depth:
                continue
            # Initial seeds need query evidence. Once a producer is reached,
            # its return/raise summary may be followed to compose call chains.
            dependencies = self.dependencies(source, allow_fallback=depth > 0)
            outgoing = max(1, len(dependencies))
            for dependency in dependencies:
                propagated = (
                    value
                    * dependency.weight
                    * (0.86 ** depth)
                    / (outgoing ** (0.18 * config.degree_power))
                )
                next_depth = depth + 1
                state = (dependency.target, next_depth)
                if propagated <= best_state.get(state, 0.0):
                    continue
                best_state[state] = propagated
                queue.append((dependency.target, propagated, next_depth))
                if propagated > evidence[dependency.target].score:
                    evidence[dependency.target] = MethodEvidence(
                        score=propagated,
                        direct_score=evidence[dependency.target].direct_score,
                        best_relation=dependency.relation,
                        source_method=source,
                        statement=dependency.statement,
                        depth=next_depth,
                    )

        # Remove the small seed baseline. The channel should measure newly
        # explained interprocedural evidence rather than duplicate V11 rank.
        scores = [
            item.score if item.best_relation != "seed" else 0.0
            for item in evidence
        ]
        return normalize(scores), evidence


def rank_with_channel(
    bundle: GraphBundle,
    channel: list[float],
    weight: float,
    pool_size: int = 0,
) -> tuple[list[int], list[float]]:
    bundle.channels["interproc"] = channel
    variant = FusionVariant(
        f"v13a_w{weight:g}",
        {**BASE_VARIANT.weights, "interproc": weight},
    )
    global_order, scores = fuse(bundle, variant)
    if pool_size <= 0:
        return global_order, scores
    base_order, _ = fuse(bundle, BASE_VARIANT)
    pool = set(base_order[:pool_size])
    reranked = [
        *(idx for idx in global_order if idx in pool),
        *(idx for idx in base_order if idx not in pool),
    ]
    return reranked, scores


def hits(order: list[int], bundle: GraphBundle, gold: set[str]) -> dict[str, int]:
    return {
        f"top{k}": int(any(bundle.methods[idx].label in gold for idx in order[:k]))
        for k in (1, 3, 5, 10, 20, 50, 100)
    }


def process_instance(
    row: pd.Series,
    graph_cache: Path,
    configs: list[InterprocConfig],
) -> dict:
    instance_id = str(row["instance_id"])
    bundle = load_bundle(graph_cache / f"{instance_id}.pkl.gz")
    problem = str(row["problem_statement"])
    gold = gold_labels(bundle, str(row["patch"]))
    analyzer = InterproceduralAnalyzer(bundle, problem)
    base_order, _ = fuse(bundle, BASE_VARIANT)
    record = {
        "instance_id": instance_id,
        "split": split_name(instance_id),
        "gold_methods": sorted(gold),
        "base": hits(base_order, bundle, gold),
        "configs": {},
    }
    channels: dict[tuple[int, int, float], tuple[list[float], list[MethodEvidence]]] = {}
    for config in configs:
        analysis_key = (config.seed_methods, config.depth, config.degree_power)
        if analysis_key not in channels:
            channels[analysis_key] = analyzer.evidence_channel(config)
        channel, evidence = channels[analysis_key]
        order, scores = rank_with_channel(
            bundle,
            channel,
            config.interproc_weight,
            config.pool_size,
        )
        ranked = order[:100]
        record["configs"][config.name] = {
            **hits(order, bundle, gold),
            "candidate_indices": ranked,
            "candidate_methods": [bundle.methods[idx].label for idx in ranked],
            "candidate_scores": [scores[idx] for idx in ranked],
            "evidence": {
                bundle.methods[idx].label: asdict(evidence[idx])
                for idx in ranked[:20]
                if evidence[idx].score > 0
            },
        }
    return record


def summarize(records: list[dict], config_names: list[str]) -> dict[str, dict[str, int]]:
    names = ["base", *config_names]
    summary: dict[str, dict[str, int]] = {}
    for name in names:
        rows = [
            record["base"] if name == "base" else record["configs"][name]
            for record in records
        ]
        summary[name] = {
            "instances": len(rows),
            **{
                f"top{k}": sum(int(row[f"top{k}"]) for row in rows)
                for k in (1, 3, 5, 10, 20, 50, 100)
            },
        }
    return summary


def objective(metrics: dict[str, int], base: dict[str, int]) -> tuple[int, ...]:
    """Select on validation only, prioritizing candidate recall then precision."""
    return (
        metrics["top20"] - base["top20"],
        metrics["top100"] - base["top100"],
        metrics["top5"] - base["top5"],
        metrics["top1"] - base["top1"],
        metrics["top10"] - base["top10"],
        metrics["top3"] - base["top3"],
    )


def write_selected_outputs(
    output_dir: Path,
    records: list[dict],
    config: InterprocConfig,
) -> None:
    rows: list[dict] = []
    for record in records:
        selected = record["configs"][config.name]
        instance_dir = output_dir / "selected" / record["instance_id"]
        instance_dir.mkdir(parents=True, exist_ok=True)
        with (instance_dir / "candidates.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            fields = ["candidate_id", "final_rank", "method", "fusion_score", "is_gold"]
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            gold = set(record["gold_methods"])
            for rank, (method, score) in enumerate(
                zip(selected["candidate_methods"], selected["candidate_scores"]),
                start=1,
            ):
                writer.writerow({
                    "candidate_id": f"C{rank}",
                    "final_rank": rank,
                    "method": method,
                    "fusion_score": f"{score:.9f}",
                    "is_gold": int(method in gold),
                })
        manifest = {
            "instance_id": record["instance_id"],
            "split": record["split"],
            "stage1_version": VERSION,
            "config": asdict(config),
            "gold_methods": record["gold_methods"],
            **{
                key: selected[key]
                for key in ("top1", "top3", "top5", "top10", "top20", "top50", "top100")
            },
            "evidence": selected["evidence"],
        }
        (instance_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2),
            encoding="utf-8",
        )
        rows.append({
            key: value
            for key, value in manifest.items()
            if key not in {"gold_methods", "evidence", "config"}
        })
    with (output_dir / "selected" / "summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="SWE-bench/SWE-bench_Lite")
    parser.add_argument("--split", default="test")
    parser.add_argument("--dataset-cache", type=Path, default=Path(".cache/frugalloc/datasets"))
    parser.add_argument("--graph-cache", type=Path, default=Path(".cache/frugalloc/graphs"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--instances-file", type=Path)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed-methods", type=int, nargs="+", default=[80, 140])
    parser.add_argument("--depths", type=int, nargs="+", default=[2, 3])
    parser.add_argument("--weights", type=float, nargs="+", default=[0.5, 0.75, 1.0, 1.25, 1.5])
    parser.add_argument("--pool-sizes", type=int, nargs="+", default=[0, 20])
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    frame = dataset_frame(args.dataset, args.split, args.dataset_cache)
    if args.instances_file:
        wanted = {
            line.strip().lstrip("\ufeff")
            for line in args.instances_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        frame = frame[frame["instance_id"].isin(wanted)]
    if args.limit > 0:
        frame = frame.head(args.limit)
    configs = [
        InterprocConfig(
            name=(
                f"v13a_seed{seed}_depth{depth}_w{weight:g}"
                f"{f'_pool{pool}' if pool else '_global'}"
            ),
            seed_methods=seed,
            depth=depth,
            interproc_weight=weight,
            pool_size=pool,
        )
        for seed in args.seed_methods
        for depth in args.depths
        for weight in args.weights
        for pool in args.pool_sizes
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records_path = args.output_dir / "records.jsonl"
    records: list[dict] = []
    completed: set[str] = set()
    if args.resume and records_path.exists():
        for line in records_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                records.append(record)
                completed.add(record["instance_id"])
    failures: list[dict] = []
    mode = "a" if args.resume else "w"
    with records_path.open(mode, encoding="utf-8") as output:
        for position, (_, row) in enumerate(frame.iterrows(), start=1):
            instance_id = str(row["instance_id"])
            if instance_id in completed:
                continue
            print(f"[{position}/{len(frame)}] {instance_id}", flush=True)
            try:
                record = process_instance(row, args.graph_cache, configs)
            except Exception as exc:
                failures.append({
                    "instance_id": instance_id,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                })
                print(f"  FAILED: {type(exc).__name__}: {exc}", flush=True)
                continue
            records.append(record)
            output.write(json.dumps(record) + "\n")
            output.flush()
            best_t20 = max(
                record["configs"][config.name]["top20"] for config in configs
            )
            print(f"  baseT20={record['base']['top20']} bestT20={best_t20}", flush=True)

    validation = [record for record in records if record["split"] == "validation"]
    heldout = [record for record in records if record["split"] != "validation"]
    config_names = [config.name for config in configs]
    validation_summary = summarize(validation, config_names)
    heldout_summary = summarize(heldout, config_names)
    full_summary = summarize(records, config_names)
    ranked = sorted(
        configs,
        key=lambda config: (
            objective(validation_summary[config.name], validation_summary["base"]),
            -config.interproc_weight,
            -config.seed_methods,
            -config.depth,
        ),
        reverse=True,
    )
    selected = ranked[0]
    report = {
        "version": VERSION,
        "uses_model": False,
        "executes_tests": False,
        "uses_gold_for_ranking": False,
        "selection_split": "validation",
        "instances": len(records),
        "failures": failures,
        "selected_config": asdict(selected),
        "selection_objective": list(
            objective(
                validation_summary[selected.name],
                validation_summary["base"],
            )
        ),
        "base": {
            "validation": validation_summary["base"],
            "heldout": heldout_summary["base"],
            "full": full_summary["base"],
        },
        "selected": {
            "validation": validation_summary[selected.name],
            "heldout": heldout_summary[selected.name],
            "full": full_summary[selected.name],
        },
        "all_validation": validation_summary,
        "all_heldout": heldout_summary,
        "all_full": full_summary,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    (args.output_dir / "failures.json").write_text(
        json.dumps(failures, indent=2),
        encoding="utf-8",
    )
    if records:
        write_selected_outputs(args.output_dir, records, selected)
    print(json.dumps({
        "selected_config": report["selected_config"],
        "base": report["base"],
        "selected": report["selected"],
        "failures": len(failures),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
