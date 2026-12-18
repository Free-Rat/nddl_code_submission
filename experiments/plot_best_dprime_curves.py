"""Plot the paper reference and strongest relevant spiking-model d' curves."""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def load_metric(stem, **wanted):
    with open(RESULTS / f"{stem}_u_metrics.json") as f:
        metrics = json.load(f)["metrics"]
    return next(
        m for m in metrics
        if all(m.get(key) == value for key, value in wanted.items())
    )


def draw_metric(ax, metric, label, color, linestyle="-"):
    x = np.asarray(metric["arousals"], dtype=float)
    y = np.asarray(metric["dprime"], dtype=float)
    ci = np.asarray(metric["dprime_ci"], dtype=float)
    yerr = np.vstack((y - ci[:, 0], ci[:, 1] - y))
    ax.errorbar(
        x, y, yerr=yerr, color=color, linestyle=linestyle,
        marker="o", markersize=4, linewidth=1.7, capsize=2,
        elinewidth=0.9, label=label,
    )


def main():
    paper = np.load(ROOT / "provided-code" / "fig3EF_results.npz")
    paper_mask = (paper["E"] >= 0.30) & (paper["E"] <= 0.52)

    e14 = load_metric("exp4_calib", mu_hz=70.0, g_se_scale=1.0)
    e16 = load_metric(
        "exp4_calib_best", mu_hz=60.0, g_se_scale=0.75,
        readout_window_ms=50.0,
    )
    e22 = load_metric(
        "exp4_gse1_mu", mu_hz=65.0, g_se_scale=1.0,
        readout_window_ms=50.0,
    )

    fig, (paper_ax, model_ax) = plt.subplots(1, 2, figsize=(10, 4.5))
    fig.suptitle("Best d′ curves so far", fontsize=15, fontweight="bold")

    paper_ax.plot(
        paper["E"][paper_mask], paper["dprime"][paper_mask],
        color="#333333", marker="o", markersize=3.5, linewidth=1.7,
    )
    paper_ax.axhline(0, color="0.5", linestyle="--", linewidth=0.8)
    paper_ax.set(
        title="Paper-1 reference",
        xlabel="Paper arousal, E",
        ylabel="d′",
        xlim=(0.295, 0.525),
        ylim=(-0.1, 1.1),
    )
    paper_ax.grid(axis="y", alpha=0.2)

    draw_metric(
        model_ax, e14,
        "E14: peak 1.35 (μ70, n20, 100-ms readout)",
        "#E1812C",
    )
    draw_metric(
        model_ax, e16,
        "E16: rejected (μ60, n100, 50-ms readout)",
        "#777777", linestyle="--",
    )
    draw_metric(
        model_ax, e22,
        "E22: aligned candidate (μ65, n40, 50-ms readout)",
        "#3274A1",
    )
    model_ax.axhline(0, color="0.5", linestyle="--", linewidth=0.8)
    model_ax.set(
        title="Spiking-model screens",
        xlabel="Model arousal, a",
        ylabel="d′",
        xlim=(-0.2, 5.3),
        ylim=(-3.0, 3.2),
        xticks=np.arange(0, 5.1, 1),
    )
    model_ax.grid(axis="y", alpha=0.2)
    model_ax.legend(frameon=False, fontsize=7.6, loc="upper left")

    for ax in (paper_ax, model_ax):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.text(
        0.5, 0.035,
        "Error bars: bootstrap intervals. Spiking screens use shortened timing "
        "and 28 pA max drive; E14 uses gSE=1.0, E16 0.75, E22 1.0. "
        "Paper E and model a are different axes.",
        ha="center", fontsize=8.5, color="0.35",
    )
    fig.subplots_adjust(left=0.08, right=0.98, top=0.84, bottom=0.22, wspace=0.34)

    fig.savefig(RESULTS / "best_dprime_curves.png", dpi=200, bbox_inches="tight")
    fig.savefig(RESULTS / "best_dprime_curves.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
