"""Measure the frozen location controls on private clicks. Emit aggregate rows only."""

from __future__ import annotations
import argparse
from collections import defaultdict
import csv
import json
import os
from pathlib import Path
from statistics import mean, median
import sys

if __name__ == "__main__":
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[name] = "1"

MEASURES = (
    "filled",
    "max_token_disjoint",
    "max_n8",
    "max_n16",
    "max_n32",
    "shared_pairs",
    "query_shared",
    "token_union",
    "uv32_cells",
    "min_native_pair",
    "min_native_query",
    "median_native_nn",
    "min_uv_pair",
    "min_uv_query",
    "median_uv_nn",
    "cosine_regret",
    "last_raw_rank",
    "unfilled",
    "no_data",
    "paired_loss",
)


def average(rows, key):
    values = [row[key] for row in rows if row[key] is not None]
    return round(mean(values), 8) if values else None


def aggregate(cases, panel):
    groups = defaultdict(list)
    for case in cases:
        d = case["direction"]
        for group in (d, "same" if d[0] == d[1] else "cross"):
            groups[group].append(case)
    for group, group_cases in sorted(groups.items()):
        for key in sorted(group_cases[0]["methods"]):
            values = [r["methods"][key] for r in group_cases]
            out = dict(panel=panel, group=group, method=key, n=len(values))
            out.update({"mean_" + name: average(values, name) for name in MEASURES})
            out.update(
                all_disjoint=sum(v["max_token_disjoint"] == 10 for v in values),
                all_16=sum(v["max_n16"] == 10 for v in values),
                identical_to_greedy=sum(v["matches_greedy"] for v in values),
                worst_slot_loss=max(v["worst_slot_loss"] for v in values),
                worst_list_mean_loss=max(v["cosine_regret"] for v in values),
                peak_rank=max(v["last_raw_rank"] or 0 for v in values),
                median_last_rank=median(v["last_raw_rank"] or 0 for v in values),
            )
            yield out


def emit(rows, stream):
    rows = list(rows)
    if not rows:
        raise ValueError("empty study")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


def run(study, picks):
    from shortlist_bench import fixedslot

    fixedslot.separated_fields(study)
    for query in picks:
        field, u, v = query
        result = study.query(field, u, v)
        for target in ("A", "B"):
            methods, _, _ = fixedslot.compare(study, query, target, result)
            yield dict(direction=field + target, methods=methods)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--clicks", type=Path, required=True, help="private JSON list of [field,u,v]")
    args = parser.parse_args()
    from surface import Study

    clicks = json.loads(args.clicks.read_bytes())
    if (
        not isinstance(clicks, list)
        or not 1 <= len(clicks) <= 128
        or any(
            not isinstance(c, list)
            or len(c) != 3
            or c[0] not in ("A", "B")
            or any(type(i) is not int for i in c[1:])
            for c in clicks
        )
    ):
        parser.error("expected 1..128 click triples")
    emit(aggregate(run(Study(args.mesh, args.cache), clicks), "local"), sys.stdout)


if __name__ == "__main__":
    main()
