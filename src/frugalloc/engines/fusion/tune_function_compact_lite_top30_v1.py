#!/usr/bin/env python3
"""Retune the three compact function-ranking adjustments on new file inputs.

This is an offline search over cached candidate features.  It intentionally
does not add ranking channels.  Selection prioritizes Lite Top30, subject to
small-loss constraints on shallower Lite cutoffs and Verified-development.
The deterministic Verified holdout is evaluated only after selection.
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path

from tune_three_function_features_v4 import (
    is_development,
    metrics,
    read_rows,
)
from evaluate_grouped_function_channels_v2 import best_rank


CUTOFFS = (1, 3, 5, 10, 20, 30)
SHALLOW = (1, 3, 5, 10, 20)


def deficit(candidate: dict, baseline: dict, cutoffs: tuple[int, ...]) -> int:
    return sum(max(0, baseline[f"top{k}"] - candidate[f"top{k}"]) for k in cutoffs)


def score(items: list[dict], ew: float, bw: float, fw: float) -> dict[int, float]:
    return {
        int(item["method_index"]): (
            float(item.get("hierarchical_rrf_score") or 0.0)
            + ew * min(3, int(item.get("exact_symbol_matches") or 0))
            + bw * float(item.get("behavior_score_norm") or 0.0)
            + fw * float(item.get("file_prior_norm") or 0.0)
        )
        for item in items
    }


def exact_order(items: list[dict], scores: dict[int, float]) -> list[dict]:
    """Reproduce run_function_fullrank_v1.py tie-breaking and hierarchy."""
    global_order = sorted(
        items,
        key=lambda item: (
            -scores[int(item["method_index"])],
            int(item.get("v5_rank") or 10**9),
            int(item.get("semantic_rank") or 10**9),
            str(item.get("file") or ""),
            int(item.get("start") or 0),
            str(item.get("label") or ""),
        ),
    )
    global_rank = {int(item["method_index"]): rank for rank, item in enumerate(global_order, 1)}
    by_file: dict[str, list[dict]] = defaultdict(list)
    for item in items:
        by_file[str(item.get("file") or "")].append(item)
    files = sorted(
        by_file,
        key=lambda name: (
            -max(float(item.get("file_prior_norm") or 0.0) for item in by_file[name]),
            name,
        ),
    )
    file_rank = {name: rank for rank, name in enumerate(files, 1)}
    local_rank: dict[int, int] = {}
    for local_items in by_file.values():
        ordered = sorted(
            local_items,
            key=lambda item: (
                -scores[int(item["method_index"])],
                global_rank[int(item["method_index"])],
                str(item.get("label") or ""),
            ),
        )
        local_rank.update({int(item["method_index"]): rank for rank, item in enumerate(ordered, 1)})
    return sorted(
        items,
        key=lambda item: (
            global_rank[int(item["method_index"])] ** 2
            * file_rank[str(item.get("file") or "")]
            * local_rank[int(item["method_index"])],
            global_rank[int(item["method_index"])],
            str(item.get("label") or ""),
        ),
    )


def ranks(records: list[dict], ew: float, bw: float, fw: float) -> list[int | None]:
    output = []
    for record in records:
        items = list(record["ranked_candidates"])
        output.append(best_rank(record, exact_order(items, score(items, ew, bw, fw))))
    return output


def cached_ranks(records: list[dict]) -> list[int | None]:
    return [int(row["best_rank"]) if row.get("best_rank") is not None else None for row in records]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verified-records", type=Path, required=True)
    parser.add_argument("--lite-records", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--file-prior-fine",
        action="store_true",
        help="Keep exact/AST weights fixed and finely recalibrate only file prior.",
    )
    args = parser.parse_args()

    verified = [row for row in read_rows(args.verified_records) if row.get("gold_methods")]
    lite = [row for row in read_rows(args.lite_records) if row.get("gold_methods")]
    verified_dev = [row for row in verified if is_development(str(row["instance_id"]))]
    verified_holdout = [row for row in verified if not is_development(str(row["instance_id"]))]

    baseline = {
        "lite": metrics(cached_ranks(lite)),
        "verified_dev": metrics(cached_ranks(verified_dev)),
    }

    # Coarse grid around 0.014 / 0.024 / 0.036.  The broader file-weight
    # range tests whether the new five-channel file rank is being trusted too
    # much or too little; no new evidence channel is introduced.
    if args.file_prior_fine:
        exact_values = (0.014,)
        behavior_values = (0.024,)
        file_values = tuple(round(0.040 + i * 0.001, 3) for i in range(17))
    else:
        exact_values = (0.008, 0.011, 0.014, 0.017, 0.020)
        behavior_values = (0.016, 0.020, 0.024, 0.028, 0.032)
        file_values = (0.024, 0.030, 0.036, 0.042, 0.048)

    rows = []
    for ew, bw, fw in itertools.product(exact_values, behavior_values, file_values):
        lite_result = metrics(ranks(lite, ew, bw, fw))
        dev_result = metrics(ranks(verified_dev, ew, bw, fw))
        lite_shallow_loss = deficit(lite_result, baseline["lite"], SHALLOW)
        dev_all_loss = deficit(dev_result, baseline["verified_dev"], CUTOFFS)
        rows.append({
            "exact_weight": ew,
            "behavior_weight": bw,
            "file_weight": fw,
            "lite": lite_result,
            "verified_dev": dev_result,
            "lite_shallow_loss": lite_shallow_loss,
            "verified_dev_loss": dev_all_loss,
            "protected": lite_shallow_loss <= 2 and dev_all_loss <= 2,
        })

    # Top30 is the requested target.  The two loss terms take precedence over
    # minor shallow gains once a configuration exceeds the allowed loss.
    ordered = sorted(
        rows,
        key=lambda row: (
            bool(row["protected"]),
            int(row["lite"]["top30"]),
            -int(row["lite_shallow_loss"] + row["verified_dev_loss"]),
            int(row["verified_dev"]["top30"]),
            sum(int(row["lite"][f"top{k}"]) for k in SHALLOW),
            -sum(float(row[key]) for key in ("exact_weight", "behavior_weight", "file_weight")),
        ),
        reverse=True,
    )
    selected = ordered[0]
    ew = float(selected["exact_weight"])
    bw = float(selected["behavior_weight"])
    fw = float(selected["file_weight"])

    partitions = {
        "lite_full": lite,
        "verified_development": verified_dev,
        "verified_holdout": verified_holdout,
        "verified_full": verified,
    }
    evaluations = {}
    for name, records in partitions.items():
        old = cached_ranks(records)
        new = ranks(records, ew, bw, fw)
        evaluations[name] = {
            "instances": len(records),
            "baseline": metrics(old),
            "retuned": metrics(new),
            "rank_changes": {
                "improved": sum((b or 10**9) < (a or 10**9) for a, b in zip(old, new)),
                "same": sum((b or 10**9) == (a or 10**9) for a, b in zip(old, new)),
                "worsened": sum((b or 10**9) > (a or 10**9) for a, b in zip(old, new)),
            },
        }

    output = {
        "method": "compact-v1-three-weight-retune",
        "selection_data": ["lite_full", "verified_development"],
        "held_out_until_selection": "verified_holdout",
        "baseline_weights": {"exact": 0.014, "behavior": 0.024, "file": 0.036},
        "selected": selected,
        "evaluations": evaluations,
        "top_candidates": ordered[:20],
    }
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"selected": selected, "evaluations": evaluations}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
