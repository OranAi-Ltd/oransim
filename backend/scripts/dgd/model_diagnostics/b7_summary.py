"""Create B7 auditable tables from sealed selections and post-seal scores."""

import csv
import json
from collections import defaultdict

import numpy as np
from b7_common import B7, beta, jobs, save_json
from common import table
from main_experiments import common as old

KEYS = ("train_days", "cells", "initialization", "regularization", "multi_step_weight")


def grid(job):
    return (
        job["train_days"],
        job["cells"],
        job["initialization"],
        job["regularization"],
        beta(job),
    )


def fields(job):
    return dict(zip(KEYS, grid(job), strict=False))


def write_table(name, rows):
    table("b7/" + name, rows)


def run():
    complete = json.loads((B7 / "scoring-complete.json").read_text())
    refinement = {}
    if (B7 / "w2-refinement.tsv").exists():
        verified = json.loads((B7 / "w2-refinement-checks.json").read_text())
        assert (
            verified["passed"] and old.digest(B7 / "w2-refinement.tsv") == verified["table_sha256"]
        )
        refinement = {
            (r["job"], r["stage"], int(r["group"]), r["distribution"]): r
            for r in csv.DictReader((B7 / "w2-refinement.tsv").open(), delimiter="\t")
        }
    observations = []
    distribution = []
    components = []
    parameters_rows = []
    objectives = []
    curvature = []
    profiles = []
    grouped = defaultdict(list)
    correlation_values = defaultdict(list)
    for job in jobs():
        source = "scores/" + job["id"] + ".json"
        score = json.loads((B7 / source).read_text())
        if old.digest(B7 / source) != complete["score_sha256"][job["id"]]:
            raise RuntimeError("Score changed")
        selected = json.loads((B7 / "selections" / (job["id"] + ".json")).read_text())
        prefix = dict(**fields(job), seed=job["seed"], job=job["id"])
        for stage, values in score["stages"].items():
            if refinement:
                for d in values["distributions"]:
                    refined = refinement[job["id"], stage, d["group"], d["distribution"]]
                    assert refined["score_sha256"] == complete["score_sha256"][job["id"]]
                    d.update(
                        w2_original_2048=d["w2"],
                        w2_original_refinement_delta=d["w2_refinement_delta"],
                        w2=float(refined["w2"]),
                        w2_refinement_delta=float(refined["w2_refinement_delta"]),
                        w2_source="w2-refinement.tsv",
                    )
            row = dict(**prefix, stage=stage, source=source, joint_kl=values["test"]["joint_kl"])
            for d in ("P", "P_E"):
                rows = [r for r in values["distributions"] if r["distribution"] == d]
                for metric in ("w2", "tv"):
                    row[d + "_" + metric] = float(np.mean([r[metric] for r in rows]))
                rows = [r for r in values["components"] if r["distribution"] == d]
                for metric in ("weight_abs_error", "mean_abs_error", "sd_abs_error"):
                    row[d + "_" + metric] = float(np.mean([r[metric] for r in rows]))
            for name in ("gamma", "lambda_", "B", "b_f", "rho_m", "rho_delta", "rho_z", "kappa_z"):
                rows = [
                    r
                    for r in values["parameters"]
                    if r["parameter"] == name and (name != "lambda_" or r["index"] != "0,0")
                ]
                row[name + "_abs_error"] = float(np.mean([r["abs_error"] for r in rows]))
            for index in ("0,0", "1,0"):
                row["B_" + index.replace(",", "_") + "_abs_error"] = next(
                    r["abs_error"]
                    for r in values["parameters"]
                    if r["parameter"] == "B" and r["index"] == index
                )
            observations.append(row)
            grouped[grid(job) + (stage,)].append(row)
            for name, target in (
                ("distributions", distribution),
                ("components", components),
                ("parameters", parameters_rows),
            ):
                target.extend(dict(**prefix, stage=stage, **r, source=source) for r in values[name])
        row = dict(
            **prefix,
            selected_epoch=selected["selected_epoch"],
            epochs_run=selected["epochs_run"],
            selected_at_cap=selected["selected_at_cap"],
            hit_epoch_cap=selected["hit_epoch_cap"],
            train_seconds=selected["train_seconds"],
            parameter_count=selected["parameters"],
            source="selections/" + job["id"] + ".json",
        )
        for name in selected["initial"]:
            for stage in ("initial", "selected"):
                row[stage + "_" + name] = selected[stage][name]
            row["delta_" + name] = selected["selected"][name] - selected["initial"][name]
        row["initial_validation_better"] = row["delta_validation_objective"] > 0
        row["initial_total_train_better"] = row["delta_total_train_objective"] > 0
        for stage in ("initial", "selected"):
            for k, v in (selected[stage + "_gradient"] or {}).items():
                row[stage + "_gradient_" + k] = v
        last = selected["trace"]
        start = max(0, len(last) - 100)
        row["last_epoch_preupdate_gradient_l2"] = last[-1]["gradient_norm"]
        row["last_epoch_preupdate_train_objective"] = last[-1]["train_objective"]
        baseline = (
            min(r["validation_objective"] for r in last[:start])
            if start
            else selected["initial"]["validation_objective"]
        )
        row["last100_validation_improvement"] = baseline - min(
            r["validation_objective"] for r in last
        )
        objectives.append(row)
        ps = {
            (r["parameter"], r["index"]): r["value"]
            for r in score["stages"]["selected"]["parameters"]
        }
        correlation_values[grid(job)].append([ps["B", "0,0"], ps["B", "1,0"], ps["b_f", "0"]])
        h = score["feedback_hessian"]
        if h:
            curvature.append(
                dict(
                    **prefix,
                    source=source,
                    smallest_absolute_eigenvalue=h["smallest_absolute_eigenvalue"],
                    curvature_ratio=h["curvature_ratio"],
                    eigenvalue0=h["eigenvalues"][0],
                    eigenvalue1=h["eigenvalues"][1],
                    eigenvalue2=h["eigenvalues"][2],
                    direction_B0=h["direction"][0],
                    direction_B1=h["direction"][1],
                    direction_bf=h["direction"][2],
                    direction_gradient=h["direction_gradient"],
                    max_abs_profile_delta=max(abs(p["delta"]) for p in h["profiles"]),
                )
            )
            profiles.extend(dict(**prefix, source=source, **p) for p in h["profiles"])
    summary = []
    metric_names = [
        k for k in observations[0] if k not in (*KEYS, "seed", "job", "stage", "source")
    ]
    for key, rows in grouped.items():
        t, c, i, r, b, stage = key
        row = dict(
            train_days=t,
            cells=c,
            initialization=i,
            regularization=r,
            multi_step_weight=b,
            stage=stage,
            n=len(rows),
        )
        for metric in metric_names:
            v = np.asarray([x[metric] for x in rows])
            row[metric + "_mean"] = float(v.mean())
            row[metric + "_sd"] = float(v.std(ddof=1))
        summary.append(row)
    objective_summary = []
    for key in correlation_values:
        rows = [r for r in objectives if tuple(r[k] for k in KEYS) == key]
        row = dict(zip(KEYS, key, strict=False))
        row["n"] = len(rows)
        assert len({r["parameter_count"] for r in rows}) == 1
        row["parameter_count"] = rows[0]["parameter_count"]
        row["selected_at_cap"] = sum(r["selected_at_cap"] for r in rows)
        row["hit_epoch_cap"] = sum(r["hit_epoch_cap"] for r in rows)
        row["initial_validation_better"] = sum(r["initial_validation_better"] for r in rows)
        row["initial_total_train_better"] = sum(r["initial_total_train_better"] for r in rows)
        for metric in (
            "selected_epoch",
            "epochs_run",
            "train_seconds",
            "selected_gradient_total_l2",
            "selected_gradient_likelihood_l2",
            "selected_gradient_auxiliary_l2",
            "selected_gradient_regularizer_l2",
            "last100_validation_improvement",
            "last_epoch_preupdate_gradient_l2",
            "delta_current_joint",
            "delta_current_count",
            "delta_likelihood_weighted",
            "delta_auxiliary_weighted",
            "delta_regularizer_raw",
            "delta_regularizer_weighted",
            "delta_total_train_objective",
            "delta_validation_objective",
        ):
            v = np.asarray([r[metric] for r in rows])
            row[metric + "_mean"] = float(v.mean())
            row[metric + "_sd"] = float(v.std(ddof=1))
        for component in ("total", "likelihood", "auxiliary", "regularizer"):
            metric = "initial_gradient_" + component + "_l2"
            if all(r.get(metric) is not None for r in rows):
                v = np.asarray([r[metric] for r in rows])
                row[metric + "_mean"] = float(v.mean())
                row[metric + "_sd"] = float(v.std(ddof=1))
        objective_summary.append(row)
    correlations = []
    for key, values in correlation_values.items():
        arr = np.asarray(values)
        names = ["B[0,0]", "B[1,0]", "b_f[0]"]
        for a, b in ((0, 2), (1, 2), (0, 1)):
            defined = bool(arr[:, a].std() > 0 and arr[:, b].std() > 0)
            correlations.append(
                dict(
                    **dict(zip(KEYS, key, strict=False)),
                    parameter_a=names[a],
                    parameter_b=names[b],
                    n=len(arr),
                    pearson=float(np.corrcoef(arr[:, a], arr[:, b])[0, 1]) if defined else None,
                    defined=defined,
                )
            )
    for name, rows in (
        ("recovery.tsv", observations),
        ("distribution-details.tsv", distribution),
        ("component-details.tsv", components),
        ("parameter-details.tsv", parameters_rows),
        ("objective-changes.tsv", objectives),
        ("summary.tsv", summary),
        ("objective-summary.tsv", objective_summary),
        ("feedback-correlations.tsv", correlations),
        ("feedback-hessian.tsv", curvature),
        ("feedback-profiles.tsv", profiles),
    ):
        write_table(name, rows)
    # Paired seed differences isolate the prespecified no-regularizer comparison.
    save_json(
        B7 / "summary-checks.json",
        dict(
            jobs=len(jobs()),
            stage_rows=len(observations),
            summary_rows=len(summary),
            hessian_cases=len(curvature),
            maximum_w2_refinement_delta=max(r["w2_refinement_delta"] for r in distribution),
            maximum_tv_quadrature_error=max(r["tv_quad_error"] for r in distribution),
            maximum_original_w2_refinement_delta=max(
                r.get("w2_original_refinement_delta", r["w2_refinement_delta"])
                for r in distribution
            ),
            w2_method="piecewise Gauss-Legendre" if refinement else "global Gauss-Legendre2048",
            teacher_initial_max_test_kl=max(
                r["joint_kl"]
                for r in observations
                if r["initialization"] == "teacher" and r["stage"] == "initial"
            ),
            selected_at_cap=sum(r["selected_at_cap"] for r in objectives),
            hit_epoch_cap=sum(r["hit_epoch_cap"] for r in objectives),
        ),
    )


if __name__ == "__main__":
    from b7_train import load_gate

    load_gate("summary")
    run()
