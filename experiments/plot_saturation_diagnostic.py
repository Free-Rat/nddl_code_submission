"""Zero-simulation diagnostic: why the bounded-drive U is weak.

Reads the existing kappa_V dose scan (exp3d_kappa_prelim) and plots:

  A  VIP rate vs injected drive at a=5 (from the dose scan)
  B  effective VIP->SST signal after fast STD, f/(1 + u f tau_rec)
  C  SST rate vs drive at a=5 for the as-built kappa_S arm

The point: at the measured cholinergic cap (12-28 pA) VIP is only ~3-6 Hz
and still rising.  The effective VIP->SST signal is also still rising.  The
paper's U needs the VIP signal to stop growing (its hard 20 Hz cap).  The
measured fast brakes do not provide that at the bounded drive, which is why
the SST rebound -- and therefore the falling arm -- is tiny.

No model runs; this only re-plots existing results.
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
    path = "results/exp3d_kappa_prelim_results.json"
    with open(path) as f:
        d = json.load(f)
    rows = [r for r in d["summary"] if r.get("kind") == "dose"]

    # VIP is independent of kappa_S; use the kappa_S=0 arm.
    vip_rows = sorted([r for r in rows if abs(r.get("kappa_s_scale", 0) - 0) < 1e-9],
                      key=lambda r: r["drive_pA"])
    sst_rows = sorted([r for r in rows if abs(r.get("kappa_s_scale", 0) - 1) < 1e-9],
                      key=lambda r: r["drive_pA"])

    drive = np.array([r["drive_pA"] for r in vip_rows])
    vip = np.array([r["vip_stim"] for r in vip_rows])
    sst_drive = np.array([r["drive_pA"] for r in sst_rows])
    sst = np.array([r["sst_stim"] for r in sst_rows])

    # Fast-STD effective signal.  d_ss = 1/(1 + u f tau) is the steady-state
    # depression for the TM synapse; f*d_ss is the effective rate.
    u, tau_rec = 0.55, 0.090
    eff = vip / (1.0 + u * vip * tau_rec)
    ceiling = 1.0 / (u * tau_rec)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    fig.subplots_adjust(wspace=0.30)
    proxy = (12, 28)
    rheo, rheo2, built = 30, 60, 100

    def decorate(ax, ylabel, title):
        ax.axvspan(*proxy, color="tab:green", alpha=0.12,
                   label="proxy 12-28 pA")
        ax.axvline(rheo, color="tab:orange", ls=":", lw=1.2,
                   label="rheobase 30 pA")
        ax.axvline(rheo2, color="darkred", ls=":", lw=1.2,
                   label="2x rheobase 60 pA")
        ax.axvline(built, color="0.3", ls=":", lw=1.2,
                   label="as-built 100 pA")
        ax.set(xlabel="injected drive at a=5 (pA)", ylabel=ylabel)
        ax.set_title(title, loc="left", fontweight="bold")
        _style(ax)

    ax = axes[0]
    ax.plot(drive, vip, "o-", color="tab:blue", lw=1.6, ms=4,
            label="VIP rate")
    ax.axhline(20, color="k", ls="--", lw=1.0, label="paper cap 20 Hz")
    decorate(ax, "VIP rate (Hz)", "A  VIP rate vs drive")
    ax.set_ylim(0, 22)
    i28 = int(np.argmin(np.abs(drive - 28)))
    i100 = int(np.argmin(np.abs(drive - 100)))
    ax.annotate(f"28 pA: {vip[i28]:.1f} Hz", (drive[i28], vip[i28]),
                xytext=(35, 4), fontsize=7, color="tab:blue",
                arrowprops=dict(arrowstyle="->", color="tab:blue", lw=0.8))
    ax.annotate(f"100 pA: {vip[i100]:.1f} Hz", (drive[i100], vip[i100]),
                xytext=(55, 17), fontsize=7, color="tab:blue",
                arrowprops=dict(arrowstyle="->", color="tab:blue", lw=0.8))
    ax.legend(frameon=False, fontsize=6.5, loc="upper left", ncol=2)

    ax = axes[1]
    ax.plot(drive, eff, "o-", color="tab:purple", lw=1.6, ms=4,
            label="effective VIP->SST")
    ax.axhline(ceiling, color="0.4", ls="--", lw=1.0,
               label=f"asymptote {ceiling:.1f} Hz")
    ax.axhline(20, color="k", ls="--", lw=1.0, label="paper cap 20 Hz")
    decorate(ax, "effective VIP->SST signal (Hz)",
             "B  Effective VIP->SST vs drive")
    ax.set_ylim(0, 22)
    ax.annotate(f"28 pA: {eff[i28]:.1f} Hz", (drive[i28], eff[i28]),
                xytext=(35, 2.5), fontsize=7, color="tab:purple",
                arrowprops=dict(arrowstyle="->", color="tab:purple", lw=0.8))
    ax.annotate(f"100 pA: {eff[i100]:.1f} Hz", (drive[i100], eff[i100]),
                xytext=(45, 12), fontsize=7, color="tab:purple",
                arrowprops=dict(arrowstyle="->", color="tab:purple", lw=0.8))
    ax.legend(frameon=False, fontsize=6.5, loc="upper left", ncol=2)

    ax = axes[2]
    ax.plot(sst_drive, sst, "o-", color="tab:red", lw=1.6, ms=4,
            label="SST rate (fixed kappa_S=1)")
    decorate(ax, "SST rate (Hz)", "C  SST vs drive")
    ax.set_ylim(0, 11)
    ax.annotate(f"28 pA: {sst[i28]:.1f} Hz", (sst_drive[i28], sst[i28]),
                xytext=(35, 6), fontsize=7, color="tab:red",
                arrowprops=dict(arrowstyle="->", color="tab:red", lw=0.8))
    ax.annotate(f"100 pA: {sst[i100]:.1f} Hz", (sst_drive[i100], sst[i100]),
                xytext=(55, 2), fontsize=7, color="tab:red",
                arrowprops=dict(arrowstyle="->", color="tab:red", lw=0.8))
    ax.legend(frameon=False, fontsize=6.5, loc="upper right")

    fig.suptitle(
        "At the bounded drive (12-28 pA), VIP and the effective VIP->SST "
        "signal are still rising; the SST rebound is therefore tiny",
        fontsize=9.5, color="0.2")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    os.makedirs("results", exist_ok=True)
    out = "results/exp4_saturation_diagnostic.png"
    fig.savefig(out, dpi=160)
    fig.savefig(out[:-4] + ".pdf")
    plt.close(fig)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
