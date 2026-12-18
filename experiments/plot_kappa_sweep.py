"""Figures for the kappa_V dose-response experiment (exp3d).

Reads results/exp3d_<tag>_results.json (written by exp3d_kappa_sweep.py) and
writes a 2x3 panel figure. No Brian2 needed.

Panels
  A  VIP firing rate vs drive at a=5, with the cholinergic proxy band and the
     measured / model rheobases marked.  <-- the headline
  B  fraction of VIP cells spiking vs drive (does VIP fire at all?)
  C  hit rate vs drive
  D  VIP rate vs arousal at four kappa_V values
  E  SST rate vs arousal (the disinhibition)
  F  hit rate vs arousal

Usage (usually called automatically by exp3d):
    python3 experiments/plot_kappa_sweep.py --tag kappa_prelim
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROXY_FAST_PA = 12.0
PROXY_TOTAL_PA = 28.0
MEASURED_RHEOBASE_PA = 30.0
MODEL_RHEOBASE_PA = 50.0
AS_BUILT_PA = 100.0


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _rows_by(summary):
    return {(round(r["scale"], 4), round(r["a"], 4),
             round(r.get("kappa_s_scale", 1.0), 4)): r for r in summary}


def make_figures(d, out_png):
    summary = d.get("summary", [])
    cfg = d.get("config", {})
    derived = d.get("derived", {})
    by = _rows_by(summary)

    primary = round(cfg.get("curve_kappa_s", 0.0), 4)
    arms = [round(a, 4) for a in cfg.get("kappa_s_arms", [primary])]

    base = next((r for r in summary if abs(r["a"]) < 1e-9), None)
    dose_primary = sorted(
        [r for r in summary if abs(r["a"] - 5.0) < 1e-9
         and round(r.get("kappa_s_scale", 1.0), 4) == primary],
        key=lambda r: r["drive_pA"])
    dose_by_arm = {
        arm: sorted([r for r in summary if abs(r["a"] - 5.0) < 1e-9
                     and round(r.get("kappa_s_scale", 1.0), 4) == arm],
                    key=lambda r: r["drive_pA"])
        for arm in arms
    }
    curves = [r for r in summary if r.get("kind") == "curve"]
    curve_scales = sorted({r["scale"] for r in curves})
    curve_arousals = sorted({r["a"] for r in curves})

    colors = plt.cm.tab10(np.linspace(0, 1, max(len(curve_scales), 1)))

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.4))
    fig.subplots_adjust(hspace=0.34, wspace=0.27)

    # ---------- A: VIP rate vs drive (the headline) ----------
    ax = axes[0, 0]
    if dose_primary:
        x = np.array([r["drive_pA"] for r in dose_primary])
        y = np.array([r["vip_stim"] for r in dose_primary])
        e = np.array([r["vip_stim_sem"] or 0.0 for r in dose_primary])
        ax.errorbar(x, y, yerr=e, marker="o", ms=5, capsize=3,
                    color="tab:blue", lw=1.6, label="VIP rate (a=5)")
    if base:
        ax.axhline(base["vip_stim"], ls="--", lw=1.1, color="0.45",
                   label=f"a=0 baseline ({base['vip_stim']:.2f} Hz)")
    ax.axvspan(PROXY_FAST_PA, PROXY_TOTAL_PA, color="tab:green", alpha=0.12,
               label="cholinergic proxy (12-28 pA)")
    ax.axvline(MEASURED_RHEOBASE_PA, ls=":", lw=1.2, color="tab:orange",
               label="measured rheobase 30 pA")
    ax.axvline(MODEL_RHEOBASE_PA, ls=":", lw=1.2, color="tab:red",
               label="model rheobase 50 pA")
    ax.axvline(AS_BUILT_PA, ls=":", lw=1.2, color="0.3",
               label="as-built 100 pA")
    ax.set_xlabel("injected current at a=5 (pA)")
    ax.set_ylabel("VIP rate, stimulus window (Hz)")
    ax.set_title("A  VIP recruitment vs drive", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    _style(ax)
    r28 = derived.get("at_28")
    if r28:
        ax.annotate(
            f"28 pA: {r28['vip_stim']:.1f} Hz\n"
            f"{r28['vip_spikes_per_cell']:.1f} spikes/cell",
            xy=(r28["drive_pA"], r28["vip_stim"]),
            xytext=(42, max(r28["vip_stim"], 2) + 6),
            fontsize=8, color="tab:green",
            arrowprops=dict(arrowstyle="->", color="tab:green", lw=1))

    # ---------- B: spikes per VIP cell ----------
    ax = axes[0, 1]
    if dose_primary:
        x = np.array([r["drive_pA"] for r in dose_primary])
        y = np.array([r["vip_spikes_per_cell"] for r in dose_primary])
        e = np.array([r["vip_spikes_per_cell_sem"] or 0.0 for r in dose_primary])
        ax.errorbar(x, y, yerr=e, marker="o", ms=5, capsize=3,
                    color="tab:purple", lw=1.6, label="drive (a=5)")
    if base:
        ax.axhline(base["vip_spikes_per_cell"], ls="--", lw=1.1, color="0.45",
                   label=f"a=0 background ({base['vip_spikes_per_cell']:.1f})")
        ax.legend(frameon=False, fontsize=7, loc="upper left")
    ax.axvspan(PROXY_FAST_PA, PROXY_TOTAL_PA, color="tab:green", alpha=0.12)
    ax.set_xlabel("injected current at a=5 (pA)")
    ax.set_ylabel("VIP spikes per cell (stimulus window)")
    ax.set_title("B  VIP recruitment above background", loc="left",
                 fontweight="bold")
    _style(ax)

    # ---------- C: hit rate vs drive, both kappa_S arms ----------
    ax = axes[0, 2]
    arm_colors = {0.0: "tab:orange", 1.0: "tab:red"}
    for arm in arms:
        rows = dose_by_arm.get(arm, [])
        if not rows:
            continue
        x = np.array([r["drive_pA"] for r in rows])
        y = np.array([r["hit"] for r in rows])
        e = np.array([r["hit_sem"] or 0.0 for r in rows])
        label = ("kappa_S=0 (VIP arm only)" if arm == 0.0
                 else f"kappa_S={arm:.0f} (as-built)" if arm == 1.0
                 else f"kappa_S={arm:.2f}")
        ax.errorbar(x, y, yerr=e, marker="o", ms=5, capsize=3,
                    lw=1.6, color=arm_colors.get(arm, "0.4"), label=label)
    if base:
        ax.axhline(base["hit"], ls="--", lw=1.1, color="0.45",
                   label=f"a=0 baseline ({base['hit']:.2f})")
    ax.axvspan(PROXY_FAST_PA, PROXY_TOTAL_PA, color="tab:green", alpha=0.12)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("injected current at a=5 (pA)")
    ax.set_ylabel("hit rate")
    ax.set_title("C  Behaviour vs drive (kappa_S arms)", loc="left",
                 fontweight="bold")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    _style(ax)

    # ---------- D/E/F: arousal curves at selected kappa_V ----------
    def series_for(scale, field, base_field=None):
        xs, ys, es = [], [], []
        if base is not None:
            xs.append(0.0)
            ys.append(base[base_field or field])
            es.append(base.get((base_field or field) + "_sem", 0.0) or 0.0)
        for a in curve_arousals:
            r = by.get((round(scale, 4), round(a, 4), primary))
            if r is not None:
                xs.append(a)
                ys.append(r[field])
                es.append(r.get(field + "_sem", 0.0) or 0.0)
        r5 = by.get((round(scale, 4), 5.0, primary))
        if r5 is not None:
            xs.append(5.0)
            ys.append(r5[field])
            es.append(r5.get(field + "_sem", 0.0) or 0.0)
        return np.array(xs), np.array(ys), np.array(es)

    def plot_curves(ax, field, title, ylabel, ylim=None):
        for i, s in enumerate(curve_scales):
            xs, ys, es = series_for(s, field)
            if xs.size:
                ax.errorbar(xs, ys, yerr=es, marker="o", ms=4, capsize=2,
                            lw=1.5, color=colors[i],
                            label=f"kV {s:.2f} ({s*100:.0f} pA @ a=5)")
        ax.set_xlabel("arousal (a.u.)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontweight="bold")
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.legend(frameon=False, fontsize=7)
        _style(ax)

    plot_curves(axes[1, 0], "vip_stim", "D  VIP rate vs arousal",
                "VIP rate, stimulus window (Hz)")
    plot_curves(axes[1, 1], "sst_stim", "E  SST rate vs arousal",
                "SST rate, stimulus window (Hz)")
    plot_curves(axes[1, 2], "hit", "F  Hit rate vs arousal", "hit rate",
                ylim=(-0.03, 1.03))

    verdict = derived.get("verdict", "")
    fig.suptitle(
        f"kappa_V dose-response  |  mu={cfg.get('mu', '?')} Hz, "
        f"kappa_S arms={cfg.get('kappa_s_arms', [])}, "
        f"curves at kappa_S={cfg.get('curve_kappa_s', '?')}  |  "
        f"{cfg.get('n_trials', '?')} trials, {cfg.get('wall_s', 0)/60:.1f} min\n"
        f"{verdict}",
        fontsize=9.5, color="0.2")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_png, dpi=160)
    out_pdf = out_png[:-4] + ".pdf" if out_png.endswith(".png") else out_png + ".pdf"
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"saved {out_png}\nsaved {out_pdf}")
    return out_png


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", type=str, default="kappa_prelim")
    ap.add_argument("--infile", type=str, default="")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()
    infile = args.infile or f"results/exp3d_{args.tag}_results.json"
    out = args.out or f"results/exp3d_{args.tag}.png"
    with open(infile) as f:
        d = json.load(f)
    make_figures(d, out)


if __name__ == "__main__":
    main()
