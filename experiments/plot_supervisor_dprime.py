"""Create simple supervisor-facing d' figures from existing result files.

No simulations are run.  The figures deliberately show d' only:

1. paper reference + the history of the bounded AB model;
2. the A/B/AB/none mechanism bake-off and the kappa_S=0 control.

All current result files were generated with the former shortened protocol
(0.5 s onset, 3 s trial).  The figures label that caveat prominently.
"""
from pathlib import Path
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def load_metrics(stem):
    with open(RESULTS / f"{stem}_u_metrics.json") as f:
        return json.load(f)["metrics"]


def one(metrics, **wanted):
    for m in metrics:
        if all(m.get(k) == v for k, v in wanted.items()):
            return m
    raise KeyError(f"Could not find {wanted}")


def curve(ax, m, label, color, ls="-", marker="o", alpha=1.0,
          errors=False, zorder=3):
    x = np.asarray(m["arousals"], dtype=float)
    y = np.asarray(m["dprime"], dtype=float)
    if errors and m.get("dprime_ci"):
        ci = np.asarray(m["dprime_ci"], dtype=float)
        yerr = np.vstack((y - ci[:, 0], ci[:, 1] - y))
        ax.errorbar(x, y, yerr=yerr, color=color, ls=ls, marker=marker,
                    lw=1.8, ms=4.5, capsize=2, elinewidth=1,
                    alpha=alpha, label=label, zorder=zorder)
    else:
        ax.plot(x, y, color=color, ls=ls, marker=marker,
                lw=1.8, ms=4.5, alpha=alpha, label=label, zorder=zorder)


def style(ax):
    ax.axhline(0, color="0.35", lw=0.8, ls="--")
    ax.set_xlabel("arousal level, a")
    ax.set_ylabel("d′")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.18)
    ax.set_xticks(np.arange(0, 5.1, 1))
    ax.tick_params(labelsize=9)


def make_history():
    paper = np.load(ROOT / "provided-code" / "fig3EF_results.npz")
    mask = (paper["E"] >= 0.30) & (paper["E"] <= 0.52)

    fast = load_metrics("exp4_faststd_tau100")
    refined = load_metrics("exp4_calib_best")
    current = load_metrics("exp4_gse1_mu")
    current = one(current, mu_hz=65.0)
    refined = one(refined, readout_window_ms=50.0)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    fig.subplots_adjust(wspace=0.34, top=0.80, bottom=0.24)

    # Panel A: reference only.  Do not put it on the same x-axis as the
    # spiking model: paper E and our a are different coordinates.
    ax = axes[0]
    ax.plot(paper["E"][mask], paper["dprime"][mask],
            color="black", marker="o", ms=3.5, lw=1.6)
    ax.axvline(0.40, color="0.45", lw=0.9, ls=":")
    ax.set_xlabel("paper arousal E")
    ax.set_ylabel("d′")
    ax.set_title("A  Paper-1 reference", loc="left", fontweight="bold")
    ax.set_xlim(0.295, 0.525)
    ax.set_ylim(0.08, 1.05)
    ax.set_yticks(np.arange(0.2, 1.01, 0.2))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.18)
    ax.tick_params(labelsize=9)

    # Panel B: history of the bounded-drive AB model.  These are not exact
    # replicas: they used the shortened protocol, but they show why E16 was
    # rejected and what E22 changed.
    ax = axes[1]
    curve(ax, fast[0], "early screen (n=30)", "0.50",
          errors=False, alpha=0.85)
    curve(ax, refined, "refined candidate rejected (n=100)",
          "tab:orange", errors=False)
    curve(ax, current, "restored measured gSE (n=40)",
          "tab:blue", errors=False)
    style(ax)
    ax.set_xlim(-0.15, 6.35)
    ax.set_ylim(-2.0, 1.15)
    ax.set_yticks(np.arange(-2, 1.1, 0.5))
    ax.set_title("B  AB screens: calibration history",
                 loc="left", fontweight="bold")
    # Label at the final point so the legend does not compete with the data
    # or the figure-level protocol caveat.
    for m, label, color in (
        (fast[0], "early n=30", "0.50"),
        (refined, "E16 n=100", "tab:orange"),
        (current, "E22 n=40", "tab:blue"),
    ):
        ax.annotate(label, xy=(5.0, m["dprime"][-1]),
                    xytext=(5.16, m["dprime"][-1]),
                    color=color, fontsize=7, va="center",
                    annotation_clip=False)

    # Panel C: selected current operating point, informative non-ceiling
    # candidate arms.  Ceiling controls are separated into Figure 2.
    bake = load_metrics("exp4_bakeoff_gse1_mu65_n40")
    ax = axes[2]
    colors = {"A": "tab:orange", "AB": "tab:blue"}
    for arm in ("A", "AB"):
        m = one(bake, arm=arm, kappa_s_scale=0.75)
        curve(ax, m, arm, colors[arm], errors=False)
    style(ax)
    ax.set_ylim(-2.0, 3.3)
    ax.set_yticks(np.arange(-2, 3.1, 1))
    ax.set_title("C  AHP vs combined AHP+STD",
                 loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=8, loc="upper left")

    fig.suptitle(
        "d′ results so far",
        fontsize=12, fontweight="bold")
    fig.text(0.5, 0.045,
             "Spiking results use the shortened protocol; "
             "paper-timing reruns are pending.",
             ha="center", fontsize=8, color="0.35")
    out = RESULTS / "supervisor_dprime_history"
    fig.savefig(str(out) + ".png", dpi=180)
    fig.savefig(str(out) + ".pdf")
    plt.close(fig)


def make_control():
    bake = load_metrics("exp4_bakeoff_gse1_mu65_n40")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    fig.subplots_adjust(wspace=0.30, top=0.82, bottom=0.27)

    # Candidate mechanisms: use a useful range so the AB result is legible.
    ax = axes[0]
    colors = {"A": "tab:orange", "AB": "tab:blue"}
    for arm in ("A", "AB"):
        m = one(bake, arm=arm, kappa_s_scale=0.75)
        curve(ax, m, arm, colors[arm], errors=False)
    style(ax)
    ax.set_ylim(-2.0, 3.3)
    ax.set_yticks(np.arange(-2, 3.1, 1))
    ax.set_title("A  Candidate arms (κS=0.75)",
                 loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")

    # Controls: explicitly show task ceiling and consequence of removing κS.
    ax = axes[1]
    for arm, ks, color, ls, label in (
        ("B", 0.75, "tab:green", "-", "STD only, κS=0.75"),
        ("AB", 0.0, "tab:purple", "-", "AHP+STD, κS=0"),
        ("none", 0.75, "0.45", "--", "neither brake, κS=0.75"),
    ):
        m = one(bake, arm=arm, kappa_s_scale=ks)
        curve(ax, m, label, color, ls=ls, errors=False)
    ceiling = 4.482805455209892
    ax.axhline(ceiling, color="0.3", lw=0.9, ls=":",
               label="n=40 d′ ceiling")
    style(ax)
    ax.set_ylim(-1.0, 4.8)
    ax.set_yticks(np.arange(-1, 4.6, 1))
    ax.set_title("B  Controls and task ceiling",
                 loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=7.8, loc="upper center",
              bbox_to_anchor=(0.5, -0.17), ncol=2,
              handlelength=1.8, labelspacing=0.3)

    fig.suptitle(
        "Mechanism bake-off at the E22 operating point",
        fontsize=12, fontweight="bold", y=0.97)
    fig.text(0.5, 0.91, "n=40 per condition · shortened protocol",
             ha="center", fontsize=8.5, color="0.35")
    out = RESULTS / "supervisor_dprime_bakeoff"
    fig.savefig(str(out) + ".png", dpi=180)
    fig.savefig(str(out) + ".pdf")
    plt.close(fig)


if __name__ == "__main__":
    make_history()
    make_control()
    print("saved results/supervisor_dprime_history.{png,pdf}")
    print("saved results/supervisor_dprime_bakeoff.{png,pdf}")
