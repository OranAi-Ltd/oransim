#!/usr/bin/env python3
"""Plot daily Retail forecasts."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parents[3]
FIGURES = BASE / "outputs/dgd/figures"
FROZEN = BASE / "experiments/gaussian_population/results/arxiv/figures"
COLORS = {
    "joint_gaussian": "#137d92",
    "deepar_joint": "#b96a7c",
    "last_history": "#858a94",
    "ewma_history": "#c88734",
}
LABELS = {
    "joint_gaussian": "DGD",
    "deepar_joint": "DeepAR-joint",
    "last_history": "Last-day history",
    "ewma_history": "Smoothed history",
}


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    data = json.loads((FROZEN / "experiment-data.json").read_text())["windows"]
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(2, 3, figsize=(11.4, 6.1), sharex="row")
    labels = ["High value", "High quantity", "Many SKUs"]
    for row, key in enumerate(["retail/2010", "retail/2011"]):
        window = data[key]
        x = np.arange(len(window["dates"]))
        for head, label in enumerate(labels):
            ax = axes[row, head]
            ax.plot(
                x,
                np.asarray(window["observed_actions"])[:, head],
                color="#27333c",
                marker="o",
                ms=3,
                lw=1.7,
                label="Observed",
            )
            for method, color in COLORS.items():
                curves = np.asarray(list(window["predicted_actions"][method].values()))[:, :, head]
                ax.plot(
                    x,
                    curves.mean(0),
                    color=color,
                    lw=1.7 if method == "joint_gaussian" else 1.1,
                    ls="-" if method == "joint_gaussian" else "--",
                    label=LABELS[method],
                )
            ax.set_title(
                f"Retail {key.split('/')[1]} · {label}", loc="left", fontsize=10, fontweight="bold"
            )
            ticks = np.linspace(0, len(x) - 1, 5).astype(int)
            ax.set_xticks(ticks, [window["dates"][t][5:] for t in ticks])
            ax.set_ylabel("Marked invoices / day")
            ax.set_ylim(bottom=0)
            ax.grid(axis="y", alpha=0.18)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=5, loc="upper center", frameon=False, fontsize=9)
    fig.subplots_adjust(top=0.89, bottom=0.08, left=0.06, right=0.99, hspace=0.4, wspace=0.3)
    for ext in ["png", "pdf"]:
        fig.savefig(FIGURES / f"retail-behavior-trajectories.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("Wrote outputs/dgd/figures/retail-behavior-trajectories.png and .pdf")


if __name__ == "__main__":
    main()
