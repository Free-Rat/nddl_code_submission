"""Compare the paper model's VIP/SST operating point with ours.

The paper's Fig 3E U is a modulation of a high-rate VIP/SST baseline:
  Rvip ~ 19-20 Hz, Rsst ~ 8-9 Hz.
Our bounded-drive spiking model operates at:
  Rvip ~ 1.4-5.8 Hz, Rsst ~ 1.0-1.1 Hz.

That is not a small parameter difference; it is a different dynamical
regime.  This script makes the gap explicit.  No simulations.

Reads:
  provided-code/fig3EF_results.npz  (paper parameters)
  results/exp4_faststd_tau100_u_metrics.json  (our best natural U)
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def main():
    # ---- paper model rates (same equations as fig3EF.py) ----
    E = np.linspace(0.25, 0.60, 36)
    drive = 0.1 * E + 0.36
    rvip = np.minimum(50.0 * drive, 20.0)
    isst = -0.1 * rvip + 2.0 * drive
    rsst = np.maximum(20.0 * isst + 32.0, 0.0)

    # ---- our model (tau=100, kappa_S=0.75, g_vs=2.3) ----
    with open("results/exp4_faststd_tau100_u_metrics.json") as f:
        d = json.load(f)
    m = next(x for x in d["metrics"]
             if abs(x["kappa_s_scale"] - 0.75) < 1e-6
             and abs(x["g_vs_ns"] - 2.3) < 1e-3)
    a = np.asarray(m["arousals"], dtype=float)
    vip = np.asarray(m["vip"], dtype=float)
    sst = np.asarray(m["sst"], dtype=float)

    # Normalise both arousal axes to [0, 1] only for visual alignment.
    xn_paper = (E - E.min()) / (E.max() - E.min())
    xn_ours = (a - a.min()) / (a.max() - a.min())

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    fig.subplots_adjust(wspace=0.28)

    # ---- VIP ----
    ax = axes[0]
    ax.plot(xn_paper, rvip, "o-", ms=3.5, lw=1.6, color="tab:orange",
            label="paper model")
    ax.plot(xn_ours, vip, "s-", ms=4, lw=1.6, color="tab:blue",
            label="our spiking model (28 pA)")
    ax.axhspan(0.0, 2.0, color="tab:blue", alpha=0.10,
               label="measured VIP spontaneous <2 Hz")
    ax.set(xlabel="normalized arousal", ylabel="VIP rate (Hz)")
    ax.set_title("A  VIP operating point", loc="left", fontweight="bold")
    ax.set_ylim(0, 22)
    ax.legend(frameon=False, fontsize=7, loc="center right")
    _style(ax)

    # ---- SST ----
    ax = axes[1]
    ax.plot(xn_paper, rsst, "o-", ms=3.5, lw=1.6, color="tab:orange",
            label="paper model")
    ax.plot(xn_ours, sst, "s-", ms=4, lw=1.6, color="tab:red",
            label="our spiking model (28 pA)")
    ax.axhspan(1.4, 3.0, color="tab:red", alpha=0.10,
               label="measured SST spontaneous ~2.2 Hz")
    ax.set(xlabel="normalized arousal", ylabel="SST rate (Hz)")
    ax.set_title("B  SST operating point", loc="left", fontweight="bold")
    ax.set_ylim(0, 10)
    ax.legend(frameon=False, fontsize=7, loc="center right")
    _style(ax)

    fig.suptitle(
        "Operating-point gap: the paper's U is a modulation of a high-rate "
        "VIP/SST baseline; our measured model runs near the spontaneous rates",
        fontsize=9.5, color="0.2")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = "results/operating_point_comparison.png"
    os.makedirs("results", exist_ok=True)
    fig.savefig(out, dpi=160)
    fig.savefig(out[:-4] + ".pdf")
    plt.close(fig)
    print(f"saved {out}")

    # Compact table
    print("\npaper model (E=0.30..0.52):")
    mask = (E >= 0.30) & (E <= 0.52)
    print(f"  VIP {rvip[mask].min():.1f}-{rvip[mask].max():.1f} Hz   "
          f"SST {rsst[mask].min():.1f}-{rsst[mask].max():.1f} Hz")
    print("our model (a=0..5, 28 pA):")
    print(f"  VIP {vip.min():.1f}-{vip.max():.1f} Hz   "
          f"SST {sst.min():.1f}-{sst.max():.1f} Hz")


if __name__ == "__main__":
    main()
