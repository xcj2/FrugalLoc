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
    # Panel a counts settings, not individual reports.
    from collections import Counter
    histogram = Counter(grid.values())
    series = [dict(panel="a", top30_hits=h, combinations=n, rank_cutoff="",
                   more_hits="", equal_hits="", fewer_hits="")
              for h, n in sorted(histogram.items())]
    # Panel b always compares the selected setting against the same alternatives.
    best = max(grid.values())
    selected = next(r for r in rows if tuple(r[a] for a in AXES) == SELECTED)
    others = [r for r in rows if int(r["top30_hits"]) == best]
    for r in rows:
        counts = [int(r[f"top{k}_hits"]) for k in (1, 3, 5, 10, 20, 30)]
        if min(counts) < 0 or counts != sorted(counts):
            raise ValueError("Invalid cumulative hit counts")
    for cutoff in (1, 3, 5, 10, 20):
        field = f"top{cutoff}_hits"
        differences = [int(selected[field]) - int(r[field]) for r in others]
        series.append(dict(panel="b", top30_hits=best, combinations=len(others),
                           rank_cutoff=cutoff, more_hits=sum(d > 0 for d in differences),
                           equal_hits=differences.count(0), fewer_hits=sum(d < 0 for d in differences)))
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
