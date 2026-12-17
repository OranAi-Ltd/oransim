"""Copy the existing C1 resource measurements and calculate tensor sizes."""

import csv
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[4]
BASE = BASE / "outputs/dgd/results"
SOURCE = BASE / "main/resources.tsv"
OUT = BASE / "diagnostics"


def main():
    rows = list(csv.DictReader(SOURCE.open(), delimiter="\t"))
    result = []
    for row in rows:
        if not row["id"].startswith("C1/synthetic/") or row["operation"] != "forward_backward":
            continue
        C, K, R, H = [
            int(row[key]) for key in ("cells", "components", "actual_nodes_per_component", "heads")
        ]
        result.append(
            dict(
                source_id=row["id"],
                H=H,
                Q=R,
                actual_nodes_per_component=R,
                cells=C,
                days=int(row["days"]),
                K=K,
                enumerated_logit_elements_per_day=C * K * R * 2**H * H,
                enumerated_logit_float64_MiB_per_day=C * K * R * 2**H * H * 8 / 2**20,
                forward_backward_seconds=float(row["median_seconds"]),
                peak_RSS_MiB=float(row["peak_rss_mib"]),
            )
        )
    with (OUT / "b5-scaling.tsv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=result[0], delimiter="\t")
        writer.writeheader()
        writer.writerows(result)

    def select(h, q):
        return next(r for r in result if r["H"] == h and r["Q"] == q)

    values = dict(
        source=str(SOURCE.relative_to(BASE)),
        H5_to_H8_time_ratio=select(8, 7)["forward_backward_seconds"]
        / select(5, 7)["forward_backward_seconds"],
        H5_to_H8_tensor_ratio=select(8, 7)["enumerated_logit_elements_per_day"]
        / select(5, 7)["enumerated_logit_elements_per_day"],
        Q7_to_Q25_time_ratio=select(7, 25)["forward_backward_seconds"]
        / select(7, 7)["forward_backward_seconds"],
        Q7_to_Q25_node_ratio=25 / 7,
    )
    (OUT / "b5-summary.json").write_text(json.dumps(values, indent=2) + "\n")


if __name__ == "__main__":
    main()
