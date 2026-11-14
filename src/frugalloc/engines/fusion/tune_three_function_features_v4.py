#!/usr/bin/env python3
"""Tune three interpretable additions to the base semantic/structural RRF."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

from evaluate_grouped_function_channels_v2 import best_rank, hierarchy, metrics, read_rows


EARLY = (1, 3, 5, 10)


def is_development(instance_id: str) -> bool:
    return hashlib.sha256(instance_id.encode("utf-8")).digest()[0] % 2 == 0


def score(items: list[dict], exact_weight: float, behavior_weight: float, file_weight: float) -> dict[int, float]:
    return {
        int(item["method_index"]): (
            float(item.get("hierarchical_rrf_score") or 0.0)
            + exact_weight * min(3, int(item.get("exact_symbol_matches") or 0))
            + behavior_weight * float(item.get("behavior_score_norm") or 0.0)
            + file_weight * float(item.get("file_prior_norm") or 0.0)
        )
        for item in items
    }


def ranks(records: list[dict], exact_weight: float, behavior_weight: float, file_weight: float) -> list[int | None]:
    output = []
    for record in records:
        items = list(record["ranked_candidates"])
        output.append(best_rank(record, hierarchy(items, score(items, exact_weight, behavior_weight, file_weight))))
    return output


def full_baseline_ranks(records: list[dict]) -> list[int | None]:
    output = []
    for record in records:
        items = list(record["ranked_candidates"])
        current = {int(item["method_index"]): float(item.get("fusion_score") or 0.0) for item in items}
        output.append(best_rank(record, hierarchy(items, current)))
    return output


def deficits(candidate: dict, baseline: dict) -> int:
    return sum(max(0, baseline[f"top{k}"] - candidate[f"top{k}"]) for k in EARLY)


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
    baseline = {
        "verified_development": metrics(full_baseline_ranks(development)),
        "lite_full": metrics(full_baseline_ranks(lite)),
    }
    exact_values = (0.004, 0.006, 0.008, 0.010, 0.012, 0.015, 0.020, 0.025)
    behavior_values = (0.005, 0.010, 0.015, 0.020, 0.025, 0.030, 0.040, 0.050)
    file_values = (0.015, 0.020, 0.025, 0.030, 0.035, 0.040, 0.050, 0.060)
    grid = []
    for exact_weight, behavior_weight, file_weight in itertools.product(exact_values, behavior_values, file_values):
        dev_metrics = metrics(ranks(development, exact_weight, behavior_weight, file_weight))
        lite_metrics = metrics(ranks(lite, exact_weight, behavior_weight, file_weight))
        deficit = deficits(dev_metrics, baseline["verified_development"]) + deficits(lite_metrics, baseline["lite_full"])
        grid.append({
            "exact_weight": exact_weight,
            "behavior_weight": behavior_weight,
            "file_weight": file_weight,
            "verified_development": dev_metrics,
            "lite_full": lite_metrics,
            "early_deficit": deficit,
            "no_early_loss": deficit == 0,
        })
    selected = max(
        grid,
        key=lambda row: (
            row["no_early_loss"],
            -int(row["early_deficit"]),
            sum(row[part][f"top{k}"] for part in ("verified_development", "lite_full") for k in EARLY),
            row["verified_development"]["top1"] + row["lite_full"]["top1"],
            -float(row["exact_weight"]) - float(row["behavior_weight"]) - float(row["file_weight"]),
        ),
    )
    ew = float(selected["exact_weight"])
    bw = float(selected["behavior_weight"])
    fw = float(selected["file_weight"])
    partitions = {
        "verified_development": development,
        "verified_holdout": holdout,
        "verified_full": verified,
        "lite_full": lite,
    }
    output = {
        "method": "base-rrf-plus-exact-behavior-file-v4",
        "selection_data": ["verified_development", "lite_full"],
        "held_out_until_selection": "verified_holdout",
        "selected": selected,
        "feasible_count": sum(row["no_early_loss"] for row in grid),
        "partitions": {},
        "grid": grid,
    }
    for name, records in partitions.items():
        old = full_baseline_ranks(records)
        new = ranks(records, ew, bw, fw)
        output["partitions"][name] = {
            "instances": len(records),
            "baseline": metrics(old),
            "reduced": metrics(new),
            "rank_changes": {
                "improved": sum((b or 10**9) < (a or 10**9) for a, b in zip(old, new)),
                "same": sum((b or 10**9) == (a or 10**9) for a, b in zip(old, new)),
                "worsened": sum((b or 10**9) > (a or 10**9) for a, b in zip(old, new)),
            },
        }
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "selected": selected,
        "feasible_count": output["feasible_count"],
        "partitions": output["partitions"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
