"""Table calculations from saved numerical results."""

from __future__ import annotations

import csv
import glob
import json
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE.parents[2] / "experiments/gaussian_population/results/arxiv"
C = RES / "main"
A = RES / "training"
D2 = RES / "dimensions"
SPLIT = RES / "controlled-split"
OUT = HERE.parents[2] / "outputs/dgd/tables"
OUT.mkdir(parents=True, exist_ok=True)
KEYS = ["kuairand/standard", "kuairand/random", "retail/2010", "retail/2011"]
CHECK = r"$^{\checkmark}$"


def tsv(path):
    with open(path) as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


C_ROWS = tsv(C / "metrics.tsv")
A_ROWS = tsv(A / "metrics.tsv")
C_INT = tsv(C / "paired-intervals.tsv")
A_INT = tsv(A / "paired-intervals.tsv")


def c_stat(model, key, metric, experiment="C2C4", horizon="1"):
    hit = [
        r
        for r in C_ROWS
        if r["experiment"] == experiment
        and r["key"] == key
        and r["model"] == model
        and r["metric"] == metric
        and r["horizon"] == horizon
    ]
    assert len(hit) == 1, (model, key, metric, experiment, len(hit))
    return float(hit[0]["mean"]), float(hit[0]["sd"] or 0.0)


def a_stat(suite, key, model, metric, channel="", offset="", horizon="1"):
    hit = [
        r
        for r in A_ROWS
        if r["suite"] == suite
        and r["key"] == key
        and r["model"] == model
        and r["metric"] == metric
        and r["channel"] == channel
        and r["offset"] == offset
        and r["horizon"] == horizon
    ]
    assert len(hit) == 1, (suite, key, model, metric, channel, offset, len(hit))
    return float(hit[0]["mean"]), float(hit[0]["sd"] or 0.0)


def interval_away_from_zero(cell):
    interval = json.loads(cell)
    return interval["low"] > 0 or interval["high"] < 0


def c_mark(comparator, key, metric):
    """Table calculations from saved numerical results."""
    hit = [
        r
        for r in C_INT
        if r["key"] == key
        and r["comparator"] == comparator
        and r["metric"] == metric
        and r["horizon"] == "1"
    ]
    if len(hit) != 1:
        return ""
    return CHECK if interval_away_from_zero(hit[0]["crossed_seed_calendar_95"]) else ""


def a1_mark(channel, key, metric):
    hit = [
        r
        for r in A_INT
        if r["suite"] == "A1"
        and r["key"] == key
        and r["channel"] == channel
        and r["metric"] == metric
        and r["horizon"] == "1"
    ]
    if len(hit) != 1:
        return ""
    return CHECK if interval_away_from_zero(hit[0]["crossed_seed_calendar_95"]) else ""


def pm(mean, sd, digits):
    return f"${mean:.{digits}f}{{\\pm}}{sd:.{digits}f}$"


def write(name, body):
    (OUT / name).write_text(body)
    print("wrote", name)


def table(caption, label, size, colsep, spec, header, rows, stretch="1.12", fit=False):
    lines = [
        "\\begin{table}[!htbp]",
        "  \\centering",
        f"  \\caption{{{caption}}}",
        f"  \\label{{{label}}}",
        f"  \\{size}",
        f"  \\setlength{{\\tabcolsep}}{{{colsep}}}",
        f"  \\renewcommand{{\\arraystretch}}{{{stretch}}}",
        ("  \\resizebox{\\linewidth}{!}{%\n" if fit else "") + f"  \\begin{{tabular}}{{{spec}}}",
        "    \\toprule",
    ]
    lines += ["    " + h for h in header] + ["    \\midrule"] + ["    " + r for r in rows]
    lines += ["    \\bottomrule", "  \\end{tabular}" + ("}" if fit else ""), "\\end{table}", ""]
    return "\n".join(lines)


summary = {}


SEQ = [
    ("DGD", "joint_gaussian", "452 / 148"),
    ("DeepAR-joint", "deepar_joint", "$\\geq$2,370 / $\\geq$950"),
    ("Full-projection GRU", "projected_gru", "565 / 280"),
    ("Restricted-projection GRU", "gru", "561 / 276"),
]
rows = []
for name, model, params in SEQ:
    cells = []
    for key in KEYS:
        mean, sd = c_stat(model, key, "joint_nll")
        if model != "joint_gaussian":
            assert c_mark(model, key, "joint_nll"), (model, key)
        cells.append(pm(mean, sd, 4))
    rows.append(f"{name} & {params} & " + " & ".join(cells) + " \\\\")
write(
    "behavior-nll.tex",
    table(
        "Joint behavioral NLL of DGD and learned sequence models (lower is better; mean $\\pm$ standard deviation over ten training seeds). Parameters are trainable-parameter counts on KuaiRand / Retail, for DeepAR-joint those of its smallest validation-selected model. Every difference from DGD has a 95\\% interval excluding 0 (Section~\\ref{sec:setup}).",
        "tab:behavior",
        "footnotesize",
        "2.5pt",
        "@{}llrrrr@{}",
        ["Model & Parameters & Standard & Random & Retail 2010 & Retail 2011 \\\\"],
        rows,
        fit=True,
    ),
)
dgd = {k: c_stat("joint_gaussian", k, "joint_nll")[0] for k in KEYS}
dar = {k: c_stat("deepar_joint", k, "joint_nll")[0] for k in KEYS}
summary["nll_reduction_vs_deepar_pct"] = {
    k: round(100 * (dar[k] - dgd[k]) / dar[k], 2) for k in KEYS
}
fixed = c_stat("fixed_gaussian", KEYS[0], "joint_nll")[0]
summary["standard_learned_vs_fixed"] = {
    "fixed": fixed,
    "dgd": dgd[KEYS[0]],
    "reduction_pct": round(100 * (fixed - dgd[KEYS[0]]) / fixed, 2),
}


rows = []
for name, model, _ in SEQ:
    cells = [
        f"${c_stat(model, k, 'brier_macro')[0]:.4f} / {c_stat(model, k, 'group_rate_mae_pp')[0]:.2f}$"
        for k in KEYS
    ]
    rows.append(f"{name} & " + " & ".join(cells) + " \\\\")
write(
    "behavior-response.tex",
    table(
        "Marginal and cohort-level predictions of DGD and learned sequence models. Each cell gives mean Brier / cohort-rate MAE in percentage points (both lower is better), averaged over ten training seeds.",
        "tab:response",
        "small",
        "4pt",
        "@{}lrrrr@{}",
        ["Model & Standard & Random & Retail 2010 & Retail 2011 \\\\"],
        rows,
    ),
)


COUNT = [
    ("DGD", "joint_gaussian"),
    ("DeepAR-joint", "deepar_joint"),
    ("Training history", "training_history"),
    ("Last-day history", "last_history"),
    ("Smoothed history", "ewma_history"),
]
count = {}
for name, model in COUNT:
    for year in ("2010", "2011"):
        key = f"retail/{year}"
        experiment = "history" if model.endswith("history") else "C2C4"
        count[(model, year, "0")] = c_stat(model, key, "action_mae", experiment)[0]
        for offset in ("14", "28"):
            count[(model, year, offset)] = a_stat("A7", key, model, "action_mae", offset=offset)[0]
rows = []
for name, model in COUNT:
    cells = [f"${count[(model, y, o)]:.2f}$" for y in ("2010", "2011") for o in ("0", "14", "28")]
    rows.append(f"{name} & " + " & ".join(cells) + " \\\\")
write(
    "retail-behavior-counts.tex",
    table(
        "One-day behavioral-count MAE in Retail at six training cut-offs (invoices/day; lower is better): each year's original cut-off and cut-offs moved 14 and 28 days later. Absolute daily errors are averaged over dates and the three basket marks. Learned models average ten training seeds at the original cut-offs and three at the moved ones.",
        "tab:retail-counts",
        "small",
        "5pt",
        "@{}lrrrrrr@{}",
        [
            "& \\multicolumn{3}{c}{Retail 2010} & \\multicolumn{3}{c}{Retail 2011} \\\\",
            "\\cmidrule(lr){2-4}\\cmidrule(l){5-7}",
            "Model & Original & $+14$ days & $+28$ days & Original & $+14$ days & $+28$ days \\\\",
        ],
        rows,
    ),
)
hist = ["training_history", "last_history", "ewma_history"]
gap = {}
for year in ("2010", "2011"):
    for offset in ("0", "14", "28"):
        best = min(count[(m, year, offset)] for m in hist)
        d = count[("joint_gaussian", year, offset)]
        gap[f"{year}+{offset}"] = {
            "dgd": round(d, 3),
            "best_history": round(best, 3),
            "abs": round(best - d, 2),
            "pct": round(100 * (best - d) / best, 1),
        }
summary["retail_count_vs_best_history"] = gap


STD = KEYS[0]
REP = [
    ("DGD ($d{=}1$)", "joint_gaussian"),
    ("Fixed Gaussian", "fixed_gaussian"),
    ("Matched discrete", "joint_discrete"),
    ("Point representation", "direct"),
    ("Separated readout", "separated"),
]
METRICS = [("joint_nll", 4), ("brier_macro", 4), ("group_rate_mae_pp", 2), ("pair_rate_mae_pp", 3)]
rows = [
    f"{name} & "
    + " & ".join(pm(*c_stat(model, STD, metric), digits) for metric, digits in METRICS)
    + " \\\\"
    for name, model in REP
]
d2_files = (
    glob.glob(str(D2 / "scores" / "*.json"))
    + glob.glob(
        str(A / "scores" / "A4__kuairand_*__joint_gaussian__*__dimensions-2__quadrature-7.json")
    )
    + glob.glob(str(A / "scores" / "A4-discrete__kuairand_*__matched_discrete_d2__*.json"))
)
d2 = {}
for path in d2_files:
    score = json.loads(Path(path).read_text())
    job = score["job"]
    d2.setdefault((job["key"], job["model"]), {})[job["seed"]] = score["horizons"]["1"]["metrics"]
rows.append("\\midrule")
for name, model in [
    ("Gaussian, $d{=}2$", "joint_gaussian"),
    ("Matched discrete, $d{=}2$", "matched_discrete_d2"),
]:
    seeds = d2[(STD, model)]
    assert len(seeds) == 10, (model, len(seeds))
    cells = []
    for metric, digits in METRICS:
        values = [m[metric] for m in seeds.values()]
        cells.append(pm(st.mean(values), st.stdev(values), digits))
    rows.append(f"{name} & " + " & ".join(cells) + " \\\\")
write(
    "ablation-representation.tex",
    table(
        "Representation ablations under standard recommendation (mean $\\pm$ standard deviation over ten training seeds; lower is better). Rate errors are in pp; pair MAE covers all 21 behavior pairs. A matched discrete model has as many distribution parameters as the Gaussian model of the same $d$.",
        "tab:representation",
        "footnotesize",
        "3pt",
        "@{}lrrrr@{}",
        ["Model & Joint NLL & Mean Brier & Cohort MAE (pp) & Pair MAE (pp) \\\\"],
        rows,
    ),
)


SPLIT_ROWS = [
    ("Full recurrence", None),
    ("Arrival-error only", "remove_response_state"),
    ("Response only", "remove_arrival_error_state"),
    ("No dynamics", "no_dynamics"),
]
BLOCKS = [
    ("joint_nll", lambda key: 4),
    ("arrival_mae", lambda key: 1 if key.startswith("kuairand") else 2),
    ("action_mae", lambda key: 2),
]
rows = []
split_values = {}
split = json.loads((SPLIT / "summary.json").read_text())
CTRL_KEY = {
    None: "dgd",
    "remove_response_state": "remove_response_state",
    "remove_arrival_error_state": "remove_arrival_error_state",
    "no_dynamics": "no_dynamics",
}
for name, channel in SPLIT_ROWS:
    cells = []
    for metric, digits in BLOCKS:
        for key in KEYS:
            if channel is None:
                mean, mark = c_stat("joint_gaussian", key, metric)[0], ""
            elif channel == "no_dynamics":
                mean, mark = c_stat("no_dynamics", key, metric)[0], c_mark(
                    "no_dynamics", key, metric
                )
            else:
                mean = a_stat("A1", key, "joint_gaussian", metric, channel=channel)[0]
                mark = a1_mark(channel, key, metric)
            split_values[(name, metric, key)] = mean
            cells.append(f"${mean:.{digits(key)}f}$" + mark)
    controlled = split[CTRL_KEY[channel]]
    cells += [
        f"${controlled['joint_kl']['mean']:.3f}$",
        f"${controlled['oracle_arrival_mae']['mean']:.1f}$",
    ]
    rows.append(f"{name} & " + " & ".join(cells) + " \\\\")
window_header = " & ".join(["Std. & Rand. & R'10 & R'11"] * 3)
write(
    "ablation-dynamics.tex",
    table(
        "Recurrence ablations (means over ten retrained seeds; lower is better). The real-data windows (Std.: standard recommendation; Rand.: random exposure; R'10, R'11: Retail 2010, 2011) report one-day forecasts; the controlled generator reports joint KL and oracle arrival-intensity error (Arr.). $\\checkmark$: the 95\\% interval of the difference from the full recurrence does not contain 0.",
        "tab:dynamic-ablation",
        "footnotesize",
        "2pt",
        "@{}l rrrr rrrr rrrr rr@{}",
        [
            "& \\multicolumn{4}{c}{Joint NLL} & \\multicolumn{4}{c}{Arrival MAE} & \\multicolumn{4}{c}{Behavioral-count MAE} & \\multicolumn{2}{c}{Controlled} \\\\",
            "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\\cmidrule(lr){10-13}\\cmidrule(l){14-15}",
            f"Model & {window_header} & KL & Arr. \\\\",
        ],
        rows,
        fit=True,
    ),
)
summary["table6_rows"] = [n for n, _ in SPLIT_ROWS]
summary["random_arrival_mae"] = {
    name: round(split_values[(name, "arrival_mae", KEYS[1])], 1) for name, _ in SPLIT_ROWS
}
summary["random_count_mae"] = {
    name: round(split_values[(name, "action_mae", KEYS[1])], 2) for name, _ in SPLIT_ROWS
}


CTRL = [
    ("Full recurrence", "dgd"),
    ("Arrival-error state only", "remove_response_state"),
    ("Response states only", "remove_arrival_error_state"),
    ("No dynamics", "no_dynamics"),
]
rows = []
for name, model in CTRL:
    s = split[model]
    rows.append(
        f"{name} & "
        + " & ".join(
            [
                pm(s["joint_kl"]["mean"], s["joint_kl"]["sample_sd"], 4),
                pm(
                    s["marginal_probability_mae"]["mean"],
                    s["marginal_probability_mae"]["sample_sd"],
                    4,
                ),
                pm(s["oracle_arrival_mae"]["mean"], s["oracle_arrival_mae"]["sample_sd"], 1),
            ]
        )
        + " \\\\"
    )
rows.append("\\midrule")
for name, model in [
    ("Training history", "training_history"),
    ("Last-day history", "last_history"),
    ("Smoothed history", "ewma_history"),
]:
    rows.append(
        f"{name} & "
        + " & ".join(
            [
                pm(*c_stat(model, "controlled/dynamics/dynamic", "joint_kl", "C5", "0"), 4),
                pm(
                    *c_stat(
                        model, "controlled/dynamics/dynamic", "marginal_probability_mae", "C5", "0"
                    ),
                    4,
                ),
                pm(
                    *c_stat(model, "controlled/dynamics/dynamic", "oracle_arrival_mae", "C5", "0"),
                    1,
                ),
            ]
        )
        + " \\\\"
    )
write(
    "dynamics-recovery.tex",
    table(
        "Predictive-distribution recovery under a known dynamic generator (mean $\\pm$ standard deviation over ten seeds; lower is better). KL and marginal MAE compare predicted and generating behavior distributions; oracle arrival error compares arrival intensities.",
        "tab:dynamics",
        "small",
        "4pt",
        "@{}lrrr@{}",
        ["Model & Joint KL & Marginal MAE & Oracle arrival error \\\\"],
        rows,
    ),
)


CHOICE = [
    ("Learned Gaussian", "joint_gaussian"),
    ("Fixed Gaussian", "fixed_gaussian"),
    ("Point representation", "point"),
    ("Attribute MLP", "direct_mlp"),
]
rows = [
    f"{name} & "
    + " & ".join(
        pm(*c_stat(model, f"controlled/choice/{g}", "joint_kl", "C5", "0"), 6)
        for g in ("gaussian", "discrete")
    )
    + " \\\\"
    for name, model in CHOICE
]
write(
    "choice-recovery.tex",
    table(
        "Choice-distribution prediction under known market generators. Values are means $\\pm$ standard deviations, over ten seeds, of average KL across test markets (lower is better).",
        "tab:choice",
        "small",
        "4pt",
        "@{}lrr@{}",
        ["Model & Gaussian generator & Discrete generator \\\\"],
        rows,
    ),
)


FULL = [
    ("DGD", "c", "joint_gaussian"),
    ("DeepAR-joint", "c", "deepar_joint"),
    ("Full-projection GRU", "c", "projected_gru"),
    ("Restricted-projection GRU", "c", "gru"),
    ("Fixed Gaussian", "c", "fixed_gaussian"),
    ("Matched discrete", "c", "joint_discrete"),
    ("Point representation", "c", "direct"),
    ("Separated readout", "sep", "separated"),
    ("Arrival-error state only", "a1", "remove_response_state"),
    ("Response states only", "a1", "remove_arrival_error_state"),
    ("No dynamics", "c", "no_dynamics"),
    ("Training history", "h", "training_history"),
    ("Last-day history", "h", "last_history"),
    ("Smoothed history", "h", "ewma_history"),
]


def full_stat(kind, model, key, metric, horizon="1"):
    if kind == "c":
        return c_stat(model, key, metric, horizon=horizon)
    if kind == "h":
        return c_stat(model, key, metric, "history", horizon)
    if kind == "a1":
        return a_stat("A1", key, "joint_gaussian", metric, channel=model, horizon=horizon)
    if key.startswith("kuairand"):
        return c_stat("separated", key, metric, horizon=horizon)
    return a_stat("A6-separated", key, "separated", metric, horizon=horizon)


def cell(kind, mean, sd, digits):
    return f"${mean:.{digits}f}$" if kind == "h" else pm(mean, sd, digits)


def arrival_digits(key):
    return 1 if key.startswith("kuairand") else 2


SEEDS_NOTE = "Learned models report mean $\\pm$ standard deviation over ten training seeds; historical and seasonal baselines are deterministic."
rows = [
    f"{name} & "
    + " & ".join(cell(kind, *full_stat(kind, model, key, "joint_nll"), 4) for key in KEYS)
    + " \\\\"
    for name, kind, model in FULL
]
write(
    "full-nll.tex",
    table(
        "One-day joint behavioral NLL of all models on the four original windows. " + SEEDS_NOTE,
        "tab:full-nll",
        "footnotesize",
        "4pt",
        "@{}lrrrr@{}",
        ["Model & Standard & Random & Retail 2010 & Retail 2011 \\\\"],
        rows,
    ),
)
rows = [
    f"{name} & "
    + " & ".join(cell(kind, *full_stat(kind, model, key, "action_mae"), 2) for key in KEYS)
    + " \\\\"
    for name, kind, model in FULL
]
write(
    "full-counts.tex",
    table(
        "One-day behavioral-count MAE of all models on the four original windows (occurrences/day, averaged over behaviors). "
        + SEEDS_NOTE,
        "tab:full-counts",
        "footnotesize",
        "4pt",
        "@{}lrrrr@{}",
        ["Model & Standard & Random & Retail 2010 & Retail 2011 \\\\"],
        rows,
    ),
)
ARRIVAL = FULL[:2] + [("DeepAR-NB", "c", "deepar_nb")] + FULL[2:]
rows = [
    f"{name} & "
    + " & ".join(
        cell(kind, *full_stat(kind, model, key, "arrival_mae"), arrival_digits(key)) for key in KEYS
    )
    + " \\\\"
    for name, kind, model in ARRIVAL
]
for name, model in [
    ("Same weekday last week", "weekly_naive__ewma_history"),
    ("Weekly-seasonal EWMA", "weekday_ewma__ewma_history"),
]:
    cells = []
    for key in KEYS:
        if model.startswith("weekday_ewma") and key == "kuairand/random":
            cells.append("---")
        else:
            cells.append(
                f"${a_stat('A6-seasonal', key, model, 'arrival_mae')[0]:.{arrival_digits(key)}f}$"
            )
    rows.append(f"{name} & " + " & ".join(cells) + " \\\\")
write(
    "full-arrival.tex",
    table(
        "One-day arrival MAE of all models on the four original windows (arrivals/day). "
        + SEEDS_NOTE
        + " The weekly-seasonal EWMA needs seven weekday factors and is not fitted on the four training days of the random-exposure window.",
        "tab:full-arrival",
        "footnotesize",
        "4pt",
        "@{}lrrrr@{}",
        ["Model & Standard & Random & Retail 2010 & Retail 2011 \\\\"],
        rows,
    ),
)

H3 = [
    r
    for r in FULL
    if r[0]
    not in ("Fixed Gaussian", "Matched discrete", "Point representation", "Separated readout")
]
rows = []
for name, kind, model in H3:
    cells = []
    for metric in ("joint_nll", "arrival_mae", "action_mae"):
        for key in KEYS:
            digits = (
                4
                if metric == "joint_nll"
                else (arrival_digits(key) if metric == "arrival_mae" else 2)
            )
            cells.append(f"${full_stat(kind, model, key, metric, '3')[0]:.{digits}f}$")
    rows.append(f"{name} & " + " & ".join(cells) + " \\\\")
write(
    "full-three-day.tex",
    table(
        "Three-day forecasts on the four original windows (Std.: standard recommendation; Rand.: random exposure; R'10, R'11: Retail 2010, 2011). Entries are means over ten training seeds for learned models.",
        "tab:full-three-day",
        "footnotesize",
        "2.5pt",
        "@{}l rrrr rrrr rrrr@{}",
        [
            "& \\multicolumn{4}{c}{Joint NLL} & \\multicolumn{4}{c}{Arrival MAE} & \\multicolumn{4}{c}{Behavioral-count MAE} \\\\",
            "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\\cmidrule(l){10-13}",
            f"Model & {window_header} \\\\",
        ],
        rows,
        fit=True,
    ),
)

BUCKET = [
    ("DGD", "joint_gaussian"),
    ("DeepAR-joint", "deepar_joint"),
    ("Full-projection GRU", "projected_gru"),
    ("Restricted-projection GRU", "gru"),
    ("Fixed Gaussian", "fixed_gaussian"),
    ("Matched discrete", "joint_discrete"),
    ("Separated readout", "separated"),
    ("No dynamics", "no_dynamics"),
    ("Training history", "training_history"),
    ("Last-day history", "last_history"),
    ("Smoothed history", "ewma_history"),
]


def bucket_mean(model, key, metric):
    hit = [
        float(r["mean"])
        for r in A_ROWS
        if r["suite"] == "A3"
        and r["key"] == key
        and r["model"] == model
        and r["metric"] == metric
        and r["horizon"] == "1"
    ]
    assert len(hit) == 5, (model, key, metric, len(hit))
    return st.mean(hit)


rows = []
for name, model in BUCKET:
    cells = []
    for metric, digits in (("joint_nll", 4), ("arrival_mae", 1), ("action_mae", 2)):
        cells += [f"${bucket_mean(model, key, metric):.{digits}f}$" for key in KEYS[:2]]
    rows.append(f"{name} & " + " & ".join(cells) + " \\\\")
write(
    "full-buckets.tex",
    table(
        "One-day results on KuaiRand user buckets 2--6. Cohorts and units are rebuilt and every model is reselected on each bucket; entries average the five buckets, with three training seeds per learned model.",
        "tab:full-buckets",
        "footnotesize",
        "4pt",
        "@{}l rr rr rr@{}",
        [
            "& \\multicolumn{2}{c}{Joint NLL} & \\multicolumn{2}{c}{Arrival MAE} & \\multicolumn{2}{c}{Behavioral-count MAE} \\\\",
            "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(l){6-7}",
            "Model & Standard & Random & Standard & Random & Standard & Random \\\\",
        ],
        rows,
    ),
)

CUT = [
    ("DGD", "joint_gaussian"),
    ("DeepAR-joint", "deepar_joint"),
    ("Fixed Gaussian", "fixed_gaussian"),
    ("Matched discrete", "joint_discrete"),
    ("No dynamics", "no_dynamics"),
    ("Training history", "training_history"),
    ("Last-day history", "last_history"),
    ("Smoothed history", "ewma_history"),
]
rows = []
for name, model in CUT:
    cells = []
    for metric, digits in (("joint_nll", 4), ("arrival_mae", 2)):
        for year in ("2010", "2011"):
            for offset in ("14", "28"):
                cells.append(
                    f"${a_stat('A7', f'retail/{year}', model, metric, offset=offset)[0]:.{digits}f}$"
                )
    rows.append(f"{name} & " + " & ".join(cells) + " \\\\")
cut_header = " & ".join(["'10$+$14 & '10$+$28 & '11$+$14 & '11$+$28"] * 2)
write(
    "full-cutoffs.tex",
    table(
        "One-day joint NLL and arrival MAE at the four added Retail training cut-offs ('10$+$14: the 2010 cut-off moved 14 days later). Entries are means over three training seeds for learned models; Table~\\ref{tab:retail-counts} gives behavioral-count MAE at all six cut-offs.",
        "tab:full-cutoffs",
        "footnotesize",
        "4pt",
        "@{}l rrrr rrrr@{}",
        [
            "& \\multicolumn{4}{c}{Joint NLL} & \\multicolumn{4}{c}{Arrival MAE} \\\\",
            "\\cmidrule(lr){2-5}\\cmidrule(l){6-9}",
            f"Model & {cut_header} \\\\",
        ],
        rows,
    ),
)


d2_summary = {
    (r["window"], r["model"]): r for r in json.loads((D2 / "summary.json").read_text())["results"]
}
rows = []
for name, model in [
    ("Gaussian, $d{=}1$", "d1_gaussian"),
    ("Matched discrete, $d{=}1$", "d1_discrete"),
    ("Gaussian, $d{=}2$", "d2_gaussian"),
    ("Matched discrete, $d{=}2$", "d2_discrete"),
]:
    cells = []
    for window in ("standard", "random"):
        r = d2_summary[(window, model)]
        assert r["n"] == 10
        cells += [f"${r['validation_mean']:.4f}$", pm(r["test_mean"], r["test_sd"], 4)]
    rows.append(f"{name} & " + " & ".join(cells) + " \\\\")
d3 = [pm(*a_stat("A4-sobol64", key, "joint_gaussian", "joint_nll"), 4) for key in KEYS[:2]]
rows.append(f"Gaussian, $d{{=}}3$ & --- & {d3[0]} & --- & {d3[1]} \\\\")
write(
    "latent-dimension.tex",
    table(
        "Joint NLL by latent dimension and distribution family on KuaiRand bucket 1. Validation is the mean validation NLL and test the mean $\\pm$ standard deviation of test NLL, over ten training seeds for $d\\in\\{1,2\\}$ and three for $d=3$. Each matched discrete model has as many distribution parameters as the Gaussian model of the same $d$; $d=2$ uses a $7\\times7$ tensor-product grid and $d=3$ uses 64 Sobol nodes.",
        "tab:latent-dimension",
        "footnotesize",
        "5pt",
        "@{}l rr rr@{}",
        [
            "& \\multicolumn{2}{c}{Standard} & \\multicolumn{2}{c}{Random} \\\\",
            "\\cmidrule(lr){2-3}\\cmidrule(l){4-5}",
            "Model & Validation & Test & Validation & Test \\\\",
        ],
        rows,
    ),
)


FROZEN = RES / "diagnostics"
bound = {(r["key"], r["Q"]): r for r in tsv(FROZEN / "b4-local-summary.tsv")}


def sci(value):
    mantissa, exponent = f"{float(value):.1e}".split("e")
    return f"${mantissa}{{\\times}}10^{{{int(exponent)}}}$"


rows = []
for q in ("3", "5", "7", "9", "11", "15", "25"):
    cells = []
    for key in KEYS:
        r = bound[(key, q)]
        cells += [
            sci(r["probability_max_error"]),
            f"${float(r['probability_bound_error_ratio']):.2f}$",
            f"${float(r['gradient_bound_error_ratio']):.2f}$",
        ]
    rows.append(f"{q} & " + " & ".join(cells) + " \\\\")
bound_header = " & ".join(["Error & $P$ ratio & $\\nabla$ ratio"] * 4)
write(
    "bound-error.tex",
    table(
        "Local quadrature bounds against actual errors on one trained DGD model per window, by number of nodes $Q$. Error is the largest absolute error of a predicted pattern probability relative to a high-order reference integral; $P$ ratio and $\\nabla$ ratio divide the probability bound and the gradient bound from the quadrature calculation by the corresponding actual error.",
        "tab:bound-error",
        "footnotesize",
        "3pt",
        "@{}r rrr rrr rrr rrr@{}",
        [
            "& \\multicolumn{3}{c}{Standard} & \\multicolumn{3}{c}{Random} & \\multicolumn{3}{c}{Retail 2010} & \\multicolumn{3}{c}{Retail 2011} \\\\",
            "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\\cmidrule(l){11-13}",
            f"$Q$ & {bound_header} \\\\",
        ],
        rows,
        fit=True,
    ),
)
summary["bound_standard_probability_error"] = {
    q: float(bound[(KEYS[0], q)]["probability_max_error"]) for q in ("7", "25")
}


resources = tsv(C / "resources.tsv")
WINDOW = {
    "kuairand/standard": "Standard",
    "kuairand/random": "Random",
    "retail/2010": "Retail 2010",
    "retail/2011": "Retail 2011",
}
rows = []
for key in KEYS:
    for name, model in [
        ("DGD", "joint_gaussian"),
        ("Full-projection GRU", "projected_gru"),
        ("DeepAR-joint (width 16)", "deepar_joint"),
    ]:
        hit = [
            r
            for r in resources
            if r["key"] == key and r["model"] == model and r["operation"] == "fit"
        ]
        assert len(hit) == 1, (key, model, len(hit))
        r = hit[0]
        rows.append(
            f"{WINDOW[key]} & {name} & {int(r['allocated_trainable']):,} & ${float(r['median_seconds']):.2f}$ & "
            f"${float(r['peak_rss_mib']):.1f}$ & {r['fit_epochs']} / {r['fit_selected_epoch']} \\\\"
        )
write(
    "cost-fit.tex",
    table(
        "Trainable parameters, time, and peak memory of one complete single-thread fit (seed 20260915). DeepAR-joint is timed at one fixed width and learning rate, without its candidate grid. Epochs give the number run and the validation-selected epoch.",
        "tab:cost-fit",
        "footnotesize",
        "4pt",
        "@{}llrrrr@{}",
        [
            "Window & Model & Parameters & Fit time (s) & Peak RSS (MiB) & Epochs run / selected \\\\"
        ],
        rows,
    ),
)
scaling = {
    (int(r["heads"]), int(r["actual_nodes_per_component"])): r
    for r in resources
    if r["id"].startswith("C1/synthetic") and r["operation"] == "forward_backward"
}
rows = [
    f"{h} & {q} & ${2 ** h * h * q}$ & ${float(scaling[(h, q)]['median_seconds']):.4f}$ & ${float(scaling[(h, q)]['peak_rss_mib']):.1f}$ \\\\"
    for h, q in [
        (2, 7),
        (3, 7),
        (4, 7),
        (5, 7),
        (6, 7),
        (7, 7),
        (8, 7),
        (7, 3),
        (7, 5),
        (7, 11),
        (7, 17),
        (7, 25),
    ]
]
write(
    "cost-scaling.tex",
    table(
        "Single-thread forward-plus-backward time and peak memory of DGD with 45 cells, 7 days, $K=2$, and $d=1$, by number of behaviors $H$ and nodes per component $Q$. Each entry is the median of five runs after one warm-up run.",
        "tab:cost-scaling",
        "footnotesize",
        "6pt",
        "@{}rrrrr@{}",
        ["$H$ & $Q$ & $Q\\,2^HH$ & Time (s) & Peak RSS (MiB) \\\\"],
        rows,
    ),
)
summary["scaling_ratio"] = {
    "H5_to_H8_time": round(
        float(scaling[(8, 7)]["median_seconds"]) / float(scaling[(5, 7)]["median_seconds"]), 2
    ),
    "H5_to_H8_tensor": round((2**8 * 8) / (2**5 * 5), 2),
    "Q7_to_Q25_time": round(
        float(scaling[(7, 25)]["median_seconds"]) / float(scaling[(7, 7)]["median_seconds"]), 2
    ),
}

print(json.dumps(summary, indent=1))

windows = json.loads((RES / "data/windows.json").read_text())
rows = []
for label, dataset, key, count_field, behaviors in (
    ("Standard", "kuairand", "standard", "events", 7),
    ("Random", "kuairand", "random", "events", 7),
    ("Retail 2010", "retail", "2010", "invoices", 3),
    ("Retail 2011", "retail", "2011", "invoices", 3),
):
    window = windows[dataset][key]
    days = " / ".join(str(window["days"][part]) for part in ("train", "validation", "test"))
    events = " / ".join(
        f"{window[count_field][part]:,}" for part in ("train", "validation", "test")
    )
    rows.append(f"{label} & {days} & {events} & {behaviors} " + chr(92) * 2)
write(
    "data-windows.tex",
    table(
        "Real-data windows.",
        "tab:data",
        "small",
        "4pt",
        "@{}lrrr@{}",
        ["Window & Days & Events & Behaviors " + chr(92) * 2],
        rows,
    ),
)

rows = []
for year in (2010, 2011):
    settings = json.loads((C / "history-selections" / f"retail_{year}.json").read_text())
    tau = [
        int(settings[method]["selected"]["tau"])
        for method in ("training_history", "last_history", "ewma_history")
    ]
    half_life = int(settings["ewma_history"]["selected"]["half_life"])
    rows.append(f"Retail {year} & {tau[0]} & {tau[1]} & {tau[2]} & {half_life} " + chr(92) * 2)
write(
    "history-selection.tex",
    table(
        "Validation-selected settings for historical joint distributions in Retail.",
        "tab:history-selection",
        "small",
        "7pt",
        "@{}lrrrr@{}",
        [
            r"Window & Training $\tau$ & Last-day $\tau$ & Smoothed $\tau$ & Half-life (days) "
            + chr(92) * 2
        ],
        rows,
    ),
)
