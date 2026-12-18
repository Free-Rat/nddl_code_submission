"""Plot the VIP/SST firing-rate operating-point gap between paper-1 and our model."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    with open("results/exp4_faststd_tau100_u_metrics.json") as f:
        results = json.load(f)
    metric = next(
        row for row in results["metrics"]
        if abs(row["kappa_s_scale"] - 0.75) < 1e-6
        and abs(row["g_vs_ns"] - 2.3) < 1e-3
    )

    model_ranges = {
        "VIP": (min(metric["vip"]), max(metric["vip"])),
        "SST": (min(metric["sst"]), max(metric["sst"])),
    }
    paper_ranges = {
        "VIP": (19.5, 20.0),
        "SST": (8.0, 8.6),
    }

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 13})
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.4))
    colors = {"paper": "#E1812C", "model": "#3274A1"}

    for ax, cell, xmax in zip(axes, ("VIP", "SST"), (22, 10)):
        for y, key, label in ((1, "paper", "Paper-1"),
                              (0, "model", "Our model")):
            low, high = (paper_ranges if key == "paper" else model_ranges)[cell]
            color = colors[key]
            ax.plot([low, high], [y, y], color=color, lw=7,
                    solid_capstyle="round")
            if key == "paper":
                ax.text(low - xmax * 0.025, y, f"{low:.1f}–{high:.1f} Hz",
                        ha="right", va="center", color=color,
                        fontweight="bold")
            else:
                ax.text(high + xmax * 0.025, y, f"{low:.1f}–{high:.1f} Hz",
                        ha="left", va="center", color=color,
                        fontweight="bold")
        ax.set_xlim(0, xmax)
        ax.set_ylim(-0.55, 1.55)
        ax.set_yticks([1, 0], ["Paper-1", "Our model"])
        ax.set_xlabel("Firing rate (Hz)")
        ax.set_title(cell, loc="left", fontweight="bold")
        ax.grid(axis="x", color="#D9DEE5", lw=0.7)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)

    fig.suptitle("VIP/SST firing rates: paper-1 vs our model",
                 fontsize=15, fontweight="bold", y=0.98)
    fig.text(0.5, 0.02,
             "Model ranges across arousal (a = 0–5; 28 pA maximum drive). "
             "Ranges are not confidence intervals.",
             ha="center", fontsize=8.5, color="#59636F")
    fig.subplots_adjust(left=0.13, right=0.98, top=0.78, bottom=0.2, wspace=0.35)

    os.makedirs("results", exist_ok=True)
    fig.savefig("results/firing_rate_gap.png", dpi=220, bbox_inches="tight")
    fig.savefig("results/firing_rate_gap.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
