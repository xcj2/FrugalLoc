"""Print Table 2 as CSV using only the saved RQ1 labels, targets and predictions."""
import csv
import sys
from collections import Counter

from compute_metrics import ROOT, accuracy, rows


TYPES = {
    "exception": "Exception",
    "missing_state": "Missing state update",
    "wrong_return": "Unexpected output",
    "predicate": "Condition checks",
    "type_shape": "Type or data shape",
    "other": "Other",
}


def indexed(path):
    records = rows(ROOT / path)
    by_id = {r["instance_id"]: r for r in records}
    if len(records) != len(by_id):
        raise ValueError(f"Duplicate instance IDs in {path}")
    return by_id


def table2():
    labels = indexed("labels/rq1_issue_types.jsonl")
    selected = {}
    # Verified takes precedence for shared instances with function targets.
    for dataset in ("lite", "verified"):
        targets = indexed(f"targets/{dataset}.jsonl")
        hits = {}
        for method in ("frugalloc", "cosil"):
            predictions = indexed(f"predictions/rq1/{dataset}/{method}.jsonl")
            if predictions.keys() != targets.keys():
                raise ValueError(f"RQ1 target and prediction IDs differ for {dataset}/{method}")
            cases = accuracy(targets, predictions, "function")["cases"]
            hits[method] = {case["instance_id"]: case["hits"][0] for case in cases}
        for iid, hit in hits["frugalloc"].items():
            selected[iid] = (dataset, int(hit) - int(hits["cosil"][iid]))

    if labels.keys() != selected.keys():
        raise ValueError("Issue type labels must cover exactly the eligible RQ1 instances")
    counts, differences = Counter(), Counter()
    for iid, (dataset, difference) in selected.items():
        label = labels[iid]
        mode = label["issue_type"]
        if label["dataset"] != dataset or mode not in TYPES:
            raise ValueError(f"Incorrect dataset or unknown issue type for {iid}")
        counts[mode] += 1
        differences[mode] += difference
    return [(title, counts[mode], differences[mode]) for mode, title in TYPES.items()]


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["Issue type", "Instances", "Top-1 hit difference (FrugalLoc minus CoSIL)"])
    for title, count, difference in table2():
        writer.writerow([title, count, f"{difference:+d}" if difference else "0"])
