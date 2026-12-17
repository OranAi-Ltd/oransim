"""Validation selection and sealed scoring for deterministic count baselines."""

import argparse
import json

import torch
from main_experiments import common

from .reuse import history_scores
from .run import OUT, jobs, load_data, now


def dataset_jobs(suite):
    if suite == "A6-seasonal":
        return [dict(suite=suite, key=k) for k in common.SLOTS]
    seen, result = set(), []
    for job in jobs(suite):
        identity = (job["key"], job.get("bucket"), job.get("offset"))
        if identity in seen:
            continue
        seen.add(identity)
        result.append({k: v for k, v in job.items() if k in ("suite", "key", "bucket", "offset")})
    return result


def identifier(job):
    return "__".join(
        [
            job["suite"],
            job["key"].replace("/", "_"),
            *[f"{k}-{job[k]}" for k in ("bucket", "offset") if k in job],
        ]
    )


def run(suite, phase):
    from . import seasonal

    selected_paths = {
        identifier(j): OUT / "history-selections" / (identifier(j) + ".json")
        for j in dataset_jobs(suite)
    }
    seal_path = OUT / (suite + "-history-seal.json")
    if phase == "score":
        seal = json.loads(seal_path.read_text())
        for name, path in selected_paths.items():
            if seal["selections"][name] != common.digest(path):
                raise RuntimeError("history selection changed after seal")
        if suite != "A6-seasonal" and not (OUT / (suite + "-selection-seal.json")).exists():
            raise RuntimeError("learned suite must be sealed before any history test scoring")
    for job in dataset_jobs(suite):
        data = load_data(job)
        target = selected_paths[identifier(job)]
        if phase == "fit":
            selection = (
                seasonal.select(data)
                if suite == "A6-seasonal"
                else common.behavior.select_history(
                    common.behavior.prepare({s: data.raw[s] for s in ("train", "validation")})[
                        "data"
                    ]
                )
            )
            common.write_json(target, dict(job=job, selection=selection, utc=now()))
        else:
            selection = json.loads(target.read_text())["selection"]
            results = (
                seasonal.score(data, selection)
                if suite == "A6-seasonal"
                else history_scores(data, selection)
            )
            for model, result in results.items():
                result.update(
                    job=dict(job, model=model, seed=0, id=identifier(job) + "__" + model),
                    selection_sha256=common.digest(target),
                    protocol_sha256=common.digest(OUT / "protocol.json"),
                )
                common.write_json(
                    OUT / "scores" / (identifier(job) + "__" + model + ".json"), result
                )
    if phase == "fit":
        common.write_json(
            seal_path,
            dict(
                utc=now(),
                selections={name: common.digest(p) for name, p in selected_paths.items()},
                source_sha256={
                    str(p.relative_to(common.BASE)): common.digest(p)
                    for p in (
                        __import__("pathlib").Path(__file__),
                        __import__("pathlib").Path(seasonal.__file__),
                    )
                },
            ),
        )
    print(json.dumps(dict(suite=suite, phase=phase, datasets=len(selected_paths))))


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("suite", choices=["A3", "A7", "A6-seasonal"])
    parser.add_argument("phase", choices=["fit", "score"])
    args = parser.parse_args()
    run(args.suite, args.phase)
