"""Compare the full fast/slow STD tau_rec scan.

Reads the existing exp4 results (no new simulations):
  - tau_rec = 90 ms from stageB_quick (kappa_S=0.75, g_vs=2.3)
  - tau_rec = 100, 110, 120, 130 ms from faststd_tau*
  - tau_rec = 150, 300, 600, 1000, 3000 ms from slowstd_tau*

Plots:
  A  SST rate vs arousal for each tau_rec
  B  d' vs arousal for each tau_rec
  C  SST rebound and the arousal of the SST minimum
  D  effective VIP->SST signal for a subset of tau_rec

The result: a weak but mechanistically aligned U exists for tau ~90-110 ms
(the SST minimum sits at the d' peak), and disappears by 120 ms, when the
SST minimum moves to a=0.  Larger tau overshoots and floors performance.
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib import cm


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _load_metric(path, ks=None, gv=None):
    d = json.load(open(path))
    ms = d["metrics"]
    if ks is not None:
        ms = [m for m in ms
              if abs(m["kappa_s_scale"] - ks) < 1e-6
              and abs(m["g_vs_ns"] - gv) < 1e-3]
    return ms[0]


def main():
    tags = [
        (90, "results/exp4_stageB_quick_u_metrics.json", 0.75, 2.3),
        (100, "results/exp4_faststd_tau100_u_metrics.json", None, None),
        (110, "results/exp4_faststd_tau110_u_metrics.json", None, None),
        (120, "results/exp4_faststd_tau120_u_metrics.json", None, None),
        (130, "results/exp4_faststd_tau130_u_metrics.json", None, None),
        (150, "results/exp4_slowstd_tau150_u_metrics.json", None, None),
        (300, "results/exp4_slowstd_tau300_u_metrics.json", None, None),
        (600, "results/exp4_slowstd_tau600_u_metrics.json", None, None),
        (1000, "results/exp4_slowstd_tau1000_u_metrics.json", None, None),
        (3000, "results/exp4_slowstd_tau3000_u_metrics.json", None, None),
    ]
    metrics = []
    for tau, path, ks, gv in tags:
        m = _load_metric(path, ks, gv)
        metrics.append((tau, m))

    taus = np.array([t for t, _ in metrics], dtype=float)
    norm = LogNorm(vmin=taus.min(), vmax=taus.max())
    cmap = plt.cm.viridis

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2))
    fig.subplots_adjust(hspace=0.30, wspace=0.26)

    # A: SST vs arousal
    ax = axes[0, 0]
    for tau, m in metrics:
        ax.plot(m["arousals"], m["sst"], "o-", ms=3.5, lw=1.3,
                color=cmap(norm(tau)))
    ax.set(xlabel="arousal (a.u.)", ylabel="SST rate, stimulus (Hz)")
    ax.set_title("A  SST vs arousal", loc="left", fontweight="bold")
    _style(ax)
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    fig.colorbar(sm, ax=ax, label="tau_rec (ms)", pad=0.02)

    # B: d' vs arousal
    ax = axes[0, 1]
    for tau, m in metrics:
        ax.plot(m["arousals"], m["dprime"], "o-", ms=3.5, lw=1.3,
                color=cmap(norm(tau)))
    ax.axhline(0, color="0.4", ls="--", lw=0.8)
    ax.set(xlabel="arousal (a.u.)", ylabel="d'")
    ax.set_title("B  d' vs arousal", loc="left", fontweight="bold")
    _style(ax)

    # C: SST rebound and SST-min location
    ax = axes[1, 0]
    rebound = []
    min_a = []
    for _, m in metrics:
        s = np.array(m["sst"])
        i = int(np.argmin(s))
        rebound.append(s[-1] - s[i])
        min_a.append(m["arousals"][i])
    ax.plot(taus, rebound, "o-", color="tab:red", lw=1.6, ms=5,
            label="SST rebound (a=5 - min)")
    ax.set_xscale("log")
    ax.set(xlabel="tau_rec (ms, log scale)", ylabel="SST rebound (Hz)")
    ax.set_title("C  SST rebound and minimum location", loc="left",
                 fontweight="bold")
    ax2 = ax.twinx()
    ax2.plot(taus, min_a, "s--", color="tab:blue", lw=1.2, ms=4,
             label="arousal of SST min")
    ax2.set_ylabel("arousal of SST min", color="tab:blue")
    ax2.tick_params(axis="y", colors="tab:blue")
    ax2.set_ylim(-0.2, 5.2)
    for side in ("top",):
        ax2.spines[side].set_visible(False)
    ax.axvspan(90, 110, color="tab:green", alpha=0.10,
               label="aligned SST-min window")
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    ax2.legend(frameon=False, fontsize=7, loc="lower right")
    _style(ax)

    # D: effective VIP->SST signal for a subset
    ax = axes[1, 1]
    m90 = metrics[0][1]
    vin = np.array(m90["vip"])
    show = [90, 100, 110, 120, 150, 300, 1000, 3000]
    for tau, m in metrics:
        if tau not in show:
            continue
        eff = vin / (1.0 + 0.55 * vin * (tau / 1000.0))
        ax.plot(m90["arousals"], eff, "o-", ms=3.5, lw=1.3,
                color=cmap(norm(tau)), label=f"{tau}")
    ax.set(xlabel="arousal (a.u.)", ylabel="effective VIP->SST (Hz)")
    ax.set_title("D  Effective coupling (labels in ms)", loc="left",
                 fontweight="bold")
    ax.legend(frameon=False, fontsize=6.5, title="tau_rec (ms)")
    _style(ax)

    fig.suptitle(
        "STD tau_rec scan at the bounded drive (28 pA, kappa_S=0.75, g_vs=2.3): "
        "a weak natural U exists at 90-110 ms; 120+ ms moves the SST minimum to a=0",
        fontsize=9.5, color="0.2")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = "results/exp4_tau_scan_summary.png"
    os.makedirs("results", exist_ok=True)
    fig.savefig(out, dpi=160)
    fig.savefig(out[:-4] + ".pdf")
    plt.close(fig)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
