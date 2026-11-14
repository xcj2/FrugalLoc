#!/usr/bin/env python3
"""Search a three-group Function Relevance score on a fixed development set."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path


CUTOFFS = (1, 3, 5, 10, 20, 30, 50, 80)


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def is_development(instance_id: str) -> bool:
    return hashlib.sha256(instance_id.encode("utf-8")).digest()[0] % 2 == 0


def ordered_rank(items: list[dict], score: dict[int, float]) -> dict[int, int]:
    ordered = sorted(
        items,
        key=lambda item: (
            -score[int(item["method_index"])],
            str(item.get("file") or ""),
            int(item.get("start") or 0),
            str(item.get("label") or ""),
        ),
    )
    return {int(item["method_index"]): rank for rank, item in enumerate(ordered, 1)}


def hierarchy(items: list[dict], score: dict[int, float]) -> list[dict]:
    global_rank = ordered_rank(items, score)
    by_file: dict[str, list[dict]] = defaultdict(list)
    for item in items:
        by_file[str(item["file"])].append(item)
    local_rank: dict[int, int] = {}
    for local_items in by_file.values():
        local_rank.update(ordered_rank(local_items, score))
    files = sorted(
        by_file,
        key=lambda name: (
            -max(float(item.get("file_prior_norm") or 0.0) for item in by_file[name]),
            name,
        ),
    )
    file_rank = {name: rank for rank, name in enumerate(files, 1)}
    return sorted(
        items,
        key=lambda item: (
            global_rank[int(item["method_index"])] ** 2
            * file_rank[str(item["file"])]
            * local_rank[int(item["method_index"])],
            global_rank[int(item["method_index"])],
            str(item.get("label") or ""),
        ),
    )


def grouped_score(items: list[dict], base_mode: str, symbol_weight: float, local_weight: float) -> dict[int, float]:
    result = {}
    for item in items:
        if base_mode == "global_rrf":
            base = float(item.get("rrf_score") or 0.0)
        elif base_mode == "global_local_rrf":
            base = float(item.get("hierarchical_rrf_score") or 0.0)
        else:
            raise ValueError(base_mode)
        symbol = 0.5 * (
            min(3, int(item.get("exact_symbol_matches") or 0)) / 3.0
            + min(2, int(item.get("identity_symbol_matches") or 0)) / 2.0
        )
        local = max(
            float(item.get("behavior_score_norm") or 0.0),
            float(item.get("local_statement_score") or 0.0),
        )
        result[int(item["method_index"])] = base + symbol_weight * symbol + local_weight * local
    return result


def baseline_score(items: list[dict]) -> dict[int, float]:
    return {int(item["method_index"]): float(item.get("fusion_score") or 0.0) for item in items}


def best_rank(record: dict, order: list[dict]) -> int | None:
    gold = set(record.get("gold_methods") or ())
    return next((rank for rank, item in enumerate(order, 1) if item["label"] in gold), None)


def metrics(ranks: list[int | None]) -> dict[str, int]:
    return {f"top{k}": sum(rank is not None and rank <= k for rank in ranks) for k in CUTOFFS}


def evaluate(records: list[dict], mode: str, symbol_weight: float, local_weight: float) -> tuple[dict, list[int | None]]:
    ranks = []
    for record in records:
        items = list(record["ranked_candidates"])
        score = grouped_score(items, mode, symbol_weight, local_weight)
        ranks.append(best_rank(record, hierarchy(items, score)))
    return metrics(ranks), ranks


def objective(result: dict[str, int]) -> tuple[int, ...]:
    return (
        sum(result[f"top{k}"] for k in (1, 3, 5, 10)),
        result["top1"], result["top3"], result["top5"], result["top10"], result["top30"],
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verified-records", type=Path, required=True)
    parser.add_argument("--lite-records", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verified = [row for row in read_rows(args.verified_records) if row.get("gold_methods")]
    lite = [row for row in read_rows(args.lite_records) if row.get("gold_methods")]
    development = [row for row in verified if is_development(str(row["instance_id"]))]
    holdout = [row for row in verified if not is_development(str(row["instance_id"]))]
    weights = (0.0, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05)
    grid = []
    for mode in ("global_rrf", "global_local_rrf"):
        for symbol_weight in weights:
            for local_weight in weights:
                result, _ranks = evaluate(development, mode, symbol_weight, local_weight)
                grid.append({
                    "base_mode": mode,
                    "symbol_weight": symbol_weight,
                    "local_weight": local_weight,
                    "metrics": result,
                })
    selected = max(
        grid,
        key=lambda row: (
            objective(row["metrics"]),
            -float(row["symbol_weight"]) - float(row["local_weight"]),
            row["base_mode"] == "global_rrf",
        ),
    )
    partitions = {
        "verified_development": development,
        "verified_holdout": holdout,
        "verified_full": verified,
        "lite_full": lite,
    }
    output = {
        "method": "three-group-function-relevance-v2",
        "groups": ["semantic_and_structural_rrf", "explicit_symbol_evidence", "local_code_evidence"],
        "selection_partition": "verified_development",
        "selected": selected,
        "partitions": {},
        "development_grid": sorted(grid, key=lambda row: objective(row["metrics"]), reverse=True),
    }
    for name, records in partitions.items():
        baseline_ranks = [
            best_rank(record, hierarchy(list(record["ranked_candidates"]), baseline_score(list(record["ranked_candidates"]))))
            for record in records
        ]
        reduced_metrics, reduced_ranks = evaluate(
            records,
            str(selected["base_mode"]),
            float(selected["symbol_weight"]),
            float(selected["local_weight"]),
        )
        output["partitions"][name] = {
            "instances": len(records),
            "baseline": metrics(baseline_ranks),
            "reduced": reduced_metrics,
            "rank_changes": {
                "improved": sum((new or 10**9) < (old or 10**9) for old, new in zip(baseline_ranks, reduced_ranks)),
                "same": sum((new or 10**9) == (old or 10**9) for old, new in zip(baseline_ranks, reduced_ranks)),
                "worsened": sum((new or 10**9) > (old or 10**9) for old, new in zip(baseline_ranks, reduced_ranks)),
            },
        }
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"selected": selected, "partitions": output["partitions"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
