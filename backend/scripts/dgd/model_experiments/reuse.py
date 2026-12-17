"""Verify Reference scores and replay reference models for new daily statistics."""

import csv
import json

import numpy as np
import torch
from main_experiments import common

from . import statistics
from .run import OUT, now


def history_scores(data, selections):
    prepared = common.behavior.prepare(data.raw)
    result = {}
    for method, entry in selections.items():
        selected = entry["selected"]
        predictions = common.behavior.history_forecasts(
            prepared["data"], "test", method, selected["tau"], selected["half_life"]
        )
        result[method] = dict(
            horizons={
                str(h): statistics.pack_predictions(
                    data,
                    prepared["data"]["test"][h - 1 :],
                    np.asarray([p[0] for p in pairs]),
                    np.asarray([p[1] for p in pairs]),
                    list(range(len(pairs))),
                    h,
                )
                for h, pairs in predictions.items()
                if pairs
            }
        )
    return result


def compare(new, previous):
    error = 0.0
    for h, value in previous["horizons"].items():
        for metric, expected in value["metrics"].items():
            if isinstance(expected, (float, int)):
                actual = new["horizons"][h]["metrics"][metric]
                if not np.isclose(actual, expected, rtol=1e-8, atol=1e-9):
                    raise RuntimeError(f"replay mismatch {h}/{metric}: {actual} != {expected}")
                error = max(error, abs(actual - expected))
    return error


def main():
    torch.set_num_threads(1)
    if not (OUT / "A1-selection-seal.json").exists():
        raise RuntimeError("A1 must finish fitting before reference test replay")
    oldseal = json.loads((common.OUT / "core-selection-seal.json").read_text())
    oldprotocol = json.loads((common.OUT / "protocol.json").read_text())
    for source, digest in oldprotocol["input_sha256"].items():
        if common.digest(common.BASE / source) != digest:
            raise RuntimeError("Reference data source changed: " + source)
    receipt = dict(
        started_utc=now(),
        source_protocol_sha256=common.digest(common.OUT / "protocol.json"),
        replayed=[],
        reference_files=[],
        metrics_table_checks=0,
    )
    original = {}
    for source in sorted((common.OUT / "scores").glob("C2C4*.json")):
        row = json.loads(source.read_text())
        job = row["job"]
        if job["model"] == "direct":
            continue
        original.setdefault((job["key"], job["model"]), {})[job["seed"]] = row
        target = OUT / "references" / source.name
        checkpoint = common.PRIVATE / "checkpoints" / (job["id"] + ".pt")
        if common.digest(checkpoint) != oldseal["jobs"][job["id"]]["checkpoint_sha256"]:
            raise RuntimeError("Reference checkpoint changed: " + job["id"])
        if target.exists():
            result = json.loads(target.read_text())
        elif job["model"] in ("joint_gaussian", "no_dynamics"):
            data = common.load_real(job["key"])
            model = common.build_market(data, job["seed"], job["model"])
            saved = torch.load(checkpoint, weights_only=True)
            model.load_state_dict(saved["state_dict"])
            result = statistics.score_market(
                model, data, common.MarketState.from_dict(saved["train_state"])
            )
        else:
            result = row
        error = compare(result, row)
        result.update(
            job=dict(job, suite="reference"),
            reused_from=str(source.relative_to(common.BASE)),
            source_sha256=common.digest(source),
            checkpoint_sha256=common.digest(checkpoint),
        )
        common.write_json(target, result)
        receipt["reference_files"].append(str(target.relative_to(OUT)))
        if job["model"] in ("joint_gaussian", "no_dynamics"):
            receipt["replayed"].append(dict(id=job["id"], max_scalar_error=error))
    with (common.OUT / "metrics.tsv").open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            if row["experiment"] != "C2C4" or (row["key"], row["model"]) not in original:
                continue
            runs = original[row["key"], row["model"]]
            values = [
                x["horizons"][row["horizon"]]["metrics"][row["metric"]] for x in runs.values()
            ]
            if not np.isclose(np.mean(values), float(row["mean"]), rtol=1e-9, atol=1e-10):
                raise RuntimeError("Reference metrics.tsv mean mismatch")
            if len(values) > 1 and not np.isclose(
                np.std(values, ddof=1), float(row["sd"]), rtol=1e-9, atol=1e-10
            ):
                raise RuntimeError("Reference metrics.tsv SD mismatch")
            receipt["metrics_table_checks"] += 1
    for key in common.SLOTS:
        selections = json.loads(
            (common.OUT / "history-selections" / (key.replace("/", "_") + ".json")).read_text()
        )
        scored = history_scores(common.load_real(key), selections)
        previous = json.loads(
            (common.OUT / "history" / (key.replace("/", "_") + ".json")).read_text()
        )
        for method, result in scored.items():
            compare(result, previous[method])
            result["job"] = dict(suite="reference", key=key, model=method, seed=0)
            common.write_json(
                OUT / "references" / f'history__{key.replace("/","_")}__{method}.json', result
            )
    receipt["completed_utc"] = now()
    common.write_json(OUT / "reuse-verification.json", receipt)
    print(
        json.dumps({k: v for k, v in receipt.items() if k not in ("replayed", "reference_files")})
    )


if __name__ == "__main__":
    main()
