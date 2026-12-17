"""Aggregate B6 without treating cells or cohorts as independent training seeds."""

import csv
import statistics as stats
from collections import defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parents[4]
OUT = BASE / "outputs/dgd/results/diagnostics"


def read(name):
    return list(csv.DictReader((OUT / name).open(), delimiter="\t"))


def write(name, rows):
    with (OUT / name).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main():
    observed = defaultdict(list)
    for row in read("b6-gaussian-behavior.tsv"):
        observed[(row["key"], row["seed"], row["group"])].append(float(row["tv_full"]))
    cohort_rows = []
    for row in read("b6-gaussian-mean-shifts.tsv"):
        key, seed, group = row["key"], row["seed"], row["group"]
        cohort_rows.append(
            dict(
                family="gaussian",
                key=key,
                seed=seed,
                group=group,
                within_abs_share=float(row["within_abs_share"]),
                tv_full=stats.mean(observed[key, seed, group]),
            )
        )
    write("b6-seed-cohort-summary.tsv", cohort_rows)
    windows = []
    for key in dict.fromkeys(row["key"] for row in cohort_rows):
        rows = [row for row in cohort_rows if row["key"] == key]
        seeds = sorted({row["seed"] for row in rows})
        windows.append(
            dict(
                family="gaussian",
                key=key,
                seeds=len(seeds),
                **{
                    field
                    + "_mean": stats.mean(
                        stats.mean(row[field] for row in rows if row["seed"] == seed)
                        for seed in seeds
                    )
                    for field in ("within_abs_share", "tv_full")
                },
            )
        )
    write("b6-window-summary.tsv", windows)


if __name__ == "__main__":
    main()
