"""History overlay: best E1x screen (E14), E26 and E29-R2 vs paper-1.

Four panels: hit, d' (= 2 z(hit), clipped at 0.5/n), VIP, SST.
Model curves are plotted against model arousal a (bottom axis). Paper-1 is
drawn against its own E axis (top axis, 0.25-0.60). The two axes are NOT
calibrated against each other; the old runs have no SST dip, so the SST-phase
map used elsewhere cannot be applied to them.

Usage: python experiments/plot_history_overlay.py
"""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
NPZ = ROOT / "provided-code" / "fig3EF_results.npz"

# (label, tag, row filter, colour, linestyle)
RUNS = [
    ("E14: urethane SST, 3 s, μ70, g_se 1.0, n20", "calib",
     lambda r: r["mu_hz"] == "70.0" and r["g_se_scale"] == "1.0", "#e08a3c", "--"),
    ("E26: awake SST, 5 s, g_VS 2.3 (supra-data), n100", "u_confirm",
     lambda r: True, "#555555", "-"),
    ("E29 R2: awake SST, 5 s, g_VS 0.5 (data), n50", "rep_main",
     lambda r: True, "#1f6fb4", "-"),
]


def paper_vip(E):
    return np.minimum(50.0 * (0.1 * np.asarray(E, float) + 0.36), 20.0)


def paper_sst(E):
    d = 0.1 * np.asarray(E, float) + 0.36
    return np.maximum(20.0 * (-0.1 * np.minimum(50 * d, 20.0) + 2.0 * d) + 32.0, 0.0)


def load(tag, keep):
    by = defaultdict(list)
    for r in csv.DictReader(open(RES / f"exp4_{tag}_trials.csv")):
        if keep(r):
            by[float(r["a"])].append(r)
    a = np.array(sorted(by))
    n = np.array([len(by[x]) for x in a])
    hit = np.array([np.mean([x["choice"] == "1" for x in by[v]]) for v in a])
    rates = {}
    for c in ("vip_stim", "sst_stim"):
        vals = [[float(x[c]) for x in by[v]] for v in a]
        rates[c] = (np.array([np.mean(v) for v in vals]),
                    np.array([np.std(v) / np.sqrt(len(v)) for v in vals]))
    return a, n, hit, rates


def main():
    pd = np.load(NPZ)
    fig, axs = plt.subplots(2, 2, figsize=(12, 8.5))
    (ah, ad), (av, asst) = axs
    tops = {}
    for ax in axs.ravel():
        t = ax.twiny()
        t.set_xlim(0.25, 0.60)
        t.set_xlabel("paper-1 arousal E (black curve only)", fontsize=8, color="k")
        t.tick_params(labelsize=7)
        tops[ax] = t
        ax.set_xlim(-0.2, 5.2)
        ax.set_xlabel("model arousal a (coloured curves)")
        ax.grid(alpha=0.25)
    Eg = np.linspace(0.25, 0.60, 200)
    tops[ah].plot(pd["E"], pd["hit"], "k-", lw=2.4)
    tops[ad].plot(pd["E"], pd["dprime"], "k-", lw=2.4)
    tops[av].plot(Eg, paper_vip(Eg), "k-", lw=2.4)
    tops[asst].plot(Eg, paper_sst(Eg), "k-", lw=2.4)
    # shade the paper's plotted window on the MAIN axes (in a-units), below
    # everything, and put the main axes (model curves) above the twin axes.
    to_a = lambda E: -0.2 + (E - 0.25) / 0.35 * 5.4
    for ax, t in tops.items():
        ax.axvspan(to_a(0.30), to_a(0.52), color="#f3e6c4", alpha=0.3, lw=0, zorder=0)
        ax.set_zorder(t.get_zorder() + 1)
        ax.patch.set_visible(False)
        t.patch.set_visible(True)

    for label, tag, keep, c, ls in RUNS:
        a, n, hit, rates = load(tag, keep)
        se = np.sqrt(np.clip(hit * (1 - hit), 1e-4, None) / n)
        dp = 2 * norm.ppf(np.clip(hit, 0.5 / n, 1 - 0.5 / n))
        lw = 2.4 if tag == "rep_main" else 1.5
        ah.errorbar(a, hit, yerr=1.96 * se, fmt="o" + ls, color=c, lw=lw, ms=4,
                    capsize=2, label=label)
        ad.plot(a, dp, "o" + ls, color=c, lw=lw, ms=4, label=label)
        for ax, col in ((av, "vip_stim"), (asst, "sst_stim")):
            m, s = rates[col]
            ax.errorbar(a, m, yerr=1.96 * s, fmt="o" + ls, color=c, lw=lw, ms=4,
                        capsize=2, label=label)

    ah.plot([], [], "k-", lw=2.4, label="paper-1 (top axis E; shaded = plotted window)")
    ah.set_ylabel("hit rate (E1 wins)"); ah.set_ylim(-0.03, 1.03)
    ad.set_ylabel("d′ = 2·z(hit)  (clipped at 0.5/n)"); ad.axhline(0, color="k", lw=0.6)
    ad.set_ylim(-5.5, 4.3)
    av.set_ylabel("VIP rate (Hz), stimulus window"); av.set_ylim(bottom=0)
    asst.set_ylabel("SST rate (Hz), stimulus window"); asst.set_ylim(bottom=0)
    ah.legend(fontsize=7, loc="upper left")
    fig.suptitle("Best early screen (E14) vs E26 vs E29 (best) vs paper-1 — model on bottom axis a, "
                 "paper on top axis E (axes not calibrated)", fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(RES / f"history_overlay.{ext}", dpi=150)
    print(RES / "history_overlay.png")


if __name__ == "__main__":
    main()
