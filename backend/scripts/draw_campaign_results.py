#!/usr/bin/env python3
"""Render the frozen campaign comparison at its manuscript display size.

Uses only the accompanying campaign-plot-data.json, matplotlib, and numpy.
The plotting design follows the original campaign figure renderer; the data
contain frozen note predictions and daily means/sample SDs over 30 seeds.
Run from the repository root.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parents[2]
FROZEN = ROOT / "experiments/prelaunch/results/campaign"
OUT = ROOT / "outputs/prelaunch/figures"
COLORS = {
    "creative": "#3976A8",
    "creator": "#C18C32",
    "selected": "#D45B54",
    "baseline": "#4D739E",
    "budget": "#6B8E4E",
    "grid": "#D8DDE0",
    "ink": "#263238",
}


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.5,
            "axes.labelsize": 7.5,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 7.2,
            "axes.linewidth": 0.7,
            "lines.linewidth": 1.4,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def finish_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(width=0.7, length=2.5, pad=2)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=COLORS["grid"], linewidth=0.55, alpha=0.8)


def save(fig: plt.Figure, stem: str) -> None:
    # Fixed canvas preserves 7.2--7.5 pt type at a 2.695-inch manuscript width.
    fig.savefig(
        OUT / f"{stem}.pdf",
        facecolor="white",
        metadata={
            "Title": stem.replace("-", " "),
            "Creator": "draw_campaign_results.py",
            "CreationDate": None,
            "ModDate": None,
        },
    )
    plt.close(fig)


def plot_interventions(data: dict) -> None:
    baseline = np.asarray(data["predicted_counts"]["s0"], dtype=float)
    specs = [
        ("sc", r"Creative B ($s_c$, $s_{cb}$)", COLORS["creative"], ""),
        ("sk", r"Selected: high-tier creator ($s_k$)", COLORS["selected"], "///"),
    ]
    fig, ax = plt.subplots(figsize=(2.695, 1.80))
    x = np.arange(4)
    width = 0.34
    for index, (scenario, label, color, hatch) in enumerate(specs):
        point = np.asarray(data["predicted_counts"][scenario], dtype=float)
        relative = 100.0 * (point / baseline - 1.0)
        ax.bar(
            x + (index - 0.5) * width,
            relative,
            width=width,
            color=color,
            edgecolor=color if not hatch else "#9B3F3A",
            linewidth=0.55,
            hatch=hatch,
            label=label,
            zorder=3,
        )
    ax.axhline(0, color=COLORS["ink"], linewidth=0.8)
    ax.set_xticks(x, ["Read", "Like", "Collect", "Comment"])
    ax.set_ylabel("Change from\nbaseline (%)", labelpad=3)
    ax.set_ylim(-40, 60)
    ax.yaxis.set_major_locator(MultipleLocator(20))
    finish_axes(ax)
    fig.subplots_adjust(left=0.225, right=0.99, top=0.98, bottom=0.48)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(0.015, 0.37),
        ncol=1,
        frameon=False,
        handlelength=1.35,
        handletextpad=0.4,
        columnspacing=0.8,
        borderaxespad=0,
        labelspacing=0.45,
    )
    fig.text(
        0.025,
        0.035,
        "Budget changes leave predictions unchanged.",
        ha="left",
        va="bottom",
        fontsize=7.2,
        color="#4D565B",
        linespacing=1.25,
    )
    save(fig, "case-interventions")


def plot_trajectory(data: dict) -> None:
    # s_0 and s_k nearly coincide; a small horizontal offset keeps both visible.
    specs = [
        ("s0", r"Baseline $s_0$", COLORS["baseline"], "o", -0.18),
        ("sb", r"Budget $\times2$ $s_b$", COLORS["budget"], "D", 0.0),
        ("sk", r"Selected $s_k$", COLORS["selected"], "s", 0.18),
    ]
    fig, ax = plt.subplots(figsize=(2.695, 1.80))
    days = np.asarray(data["days"])
    for scenario, label, color, marker, offset in specs:
        x = days + offset
        summary = data["daily_response"][scenario]
        mean = np.asarray(summary["mean"]) / 1_000_000.0
        std = np.asarray(summary["sample_std"]) / 1_000_000.0
        ax.errorbar(
            x,
            mean,
            yerr=std,
            fmt=marker,
            linestyle="none",
            color=color,
            markersize=3.2,
            markerfacecolor="white",
            markeredgewidth=0.8,
            elinewidth=0.7,
            capsize=1.2,
            capthick=0.7,
            label=label,
            zorder=2,
        )
    ax.set_xlim(0.6, 14.4)
    ax.set_xticks([1, 3, 5, 7, 9, 11, 14])
    ax.set_xlabel("Day", labelpad=3)
    ax.set_ylabel("Daily response mass\n(million)", labelpad=3)
    ax.set_ylim(bottom=0)
    ax.legend(
        loc="upper right",
        frameon=False,
        handlelength=1.8,
        borderaxespad=0.2,
        title="30-seed mean ± SD",
        title_fontsize=7.0,
    )
    finish_axes(ax)
    fig.subplots_adjust(left=0.245, right=0.96, top=0.98, bottom=0.225)
    save(fig, "case-trajectory")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = json.loads((FROZEN / "campaign-plot-data.json").read_text())
    configure_matplotlib()
    plot_interventions(data)
    plot_trajectory(data)


if __name__ == "__main__":
    main()
