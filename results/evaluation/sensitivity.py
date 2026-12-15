"""Reproduce the numeric series for Figures 5 and 6 from the Lite retrieval counts."""
import argparse
import csv
from decimal import Decimal
from itertools import product
from pathlib import Path
import sys

DATA = Path(__file__).resolve().parents[1] / "sensitivity"
AXES = ("alpha", "beta", "gamma")
SELECTED = ("0.014", "0.024", "0.044")


def read(name):
    with (DATA / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def offsets():
    rows = read("file_offsets.csv")
    keys = [int(row["rrf_offset"]) for row in rows]
    if keys != [1, 5, 10, 15, 20, 25, 30, 35, 40, 50, 60, 80, 100]:
        raise ValueError("Missing or out-of-order file offsets")
    for row in rows:
        if not 0 <= int(row["top10_hits"]) <= int(row["top50_hits"]) <= 300:
            raise ValueError(f"Invalid file hits at offset {row['rrf_offset']}")
    return rows


def weights():
    rows = read("function_weights.csv")
    grid = {}
    eligible = set()
    for row in rows:
        key = tuple(row[axis] for axis in AXES)
        hits = int(row["top30_hits"])
        if key in grid or not 0 <= hits <= 274 or row["eligible"] not in {"true", "false"}:
            raise ValueError(f"Invalid or duplicated function setting {key}")
        grid[key] = hits
        if row["eligible"] == "true":
            eligible.add(key)
    axes = [[f"0.{n:03d}" for n in r] for r in (range(11, 18), range(20, 28), range(40, 57))]
    if set(grid) != set(product(*axes)):
        raise ValueError("Expected the full 7 x 8 x 17 grid")
    if SELECTED not in eligible or grid[SELECTED] != max(grid[k] for k in eligible):
        raise ValueError("Selected weights must maximize Top-30 hits among eligible settings")
    control, = read("zero_weights.csv")
    if any(Decimal(control[a]) != 0 for a in AXES) or not 0 <= int(control["top30_hits"]) <= 274:
        raise ValueError("Invalid zero-weight control")
    series = []
    for i, axis in enumerate(AXES):
        for w in axes[i]:
            values = [v for k, v in grid.items() if k[i] == w]
            series.append(dict(axis=axis, weight=w,
                               mean_top30_hits=f"{Decimal(sum(values)) / len(values):.6f}",
                               selected_hits=grid[SELECTED] if w == SELECTED[i] else ""))
    return series, len(eligible), grid[SELECTED], int(control["top30_hits"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", choices=["5", "6"], help="Print that figure's data as CSV.")
    args = parser.parse_args()
    files = offsets()
    functions, eligible, selected, zero = weights()
    if args.figure:
        data = files if args.figure == "5" else functions
        writer = csv.DictWriter(sys.stdout, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
    else:
        print(f"{len(files)} offsets, 952 weight combinations, {eligible} eligible")
        print(f"Top-30 hits on Lite (274 reports) - selected {selected}, zero weights {zero}")


if __name__ == "__main__":
    main()
