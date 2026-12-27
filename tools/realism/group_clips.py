"""Group joint tracks by frame overlap for use in held-out range-of-motion checks."""

import argparse
import csv
import json
from pathlib import Path

from scipy.cluster.hierarchy import DisjointSet


def groups(data):
    names, lengths = data["names"], data["lens"]
    sets = DisjointSet(range(len(names)))
    for label, fields, threshold in (
        ("duplicate", ("same",), 0.95),
        ("trim", ("same",), 0.90),
        ("mirror", ("mir",), 0.90),
        ("variant", ("near", "mir_near"), 0.80),
        ("shared", ("near", "mir_near"), 0.50),
    ):
        for field in fields:
            matrix = data[field]
            for key, matches in matrix.items():
                for other, (fraction, _) in matches.items():
                    i, j = int(key), int(other)
                    if i == j or fraction < threshold or lengths[i] > lengths[j]:
                        continue
                    if label == "duplicate":
                        reverse = matrix.get(other, {}).get(key, (0, 0))[0]
                        if reverse < threshold or lengths[j] - lengths[i] > max(2, lengths[j] * 0.1):
                            continue
                    sets.merge(i, j)
        print(label, sets.n_subsets, "distinct groups")
    ordered = sorted(sets.subsets(), key=lambda s: (-len(s), min(s)))
    group_ids = {i: number for number, group in enumerate(ordered) for i in group}
    for i, name in enumerate(names):
        yield name, lengths[i], group_ids[i], sets.subset_size(i)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("similarity", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    rows = list(groups(json.loads(args.similarity.read_text())))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        table = csv.writer(f)
        table.writerow(["clip", "frames", "group_id", "group_size", "variant_group"])
        for row in rows:
            table.writerow([*row, row[2]])


if __name__ == "__main__":
    main()
