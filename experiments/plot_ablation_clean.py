"""Ablation figures in the final_clean style: one figure per quantity (d', SST, VIP),
paper-1 arousal axis, shaded 95% CI (seed bootstrap).

  full model (A+B) : the config's full sweep (all levels, 80 seeds) -- the same curve as the main slide
  A only / B only  : ablation runs at the declared left / peak / right levels (20 seeds, a subset of the same seeds)

python experiments/plot_ablation_clean.py --config e32c
python experiments/plot_ablation_clean.py --config e31
Outputs results/ablation_<config>_{dprime,sst,vip}.png/pdf
"""
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm

import plot_final as P
from plot_final_clean import rows, seed_boot

CFG = {
    "e32c": dict(name="E32c (60 pA drive)", full=["final_e32c", "final_e32c_dense"], abl="e32c_ablate",
                 map=["e32c_screen"], ks=0.23, k=0.0495, col="#1f77b4", emax=0.52),
    "e31": dict(name="E31 (28 pA drive)", full=["final_e31", "final_e31_fill", "final_e31_ext80"],
                abl="e31_ablate", map=["kvb_std_confirm"], ks=0.27, k=0.0732, col="#d95f02", emax=0.55),
}
ARMS = [("A", "#2ca02c", "s", "A only: no VIP→SST depression"),
        ("B", "#7d3c98", "^", "B only: no VIP adaptation")]


def series(by, levels, E_of, key_fn):
    X, M, LO, HI = [], [], [], []
    for lv in levels:
        m, lo, hi, _ = seed_boot(by[lv], key_fn)
        X.append(E_of[lv]); M.append(m); LO.append(lo); HI.append(hi)
    o = np.argsort(X)
    return [np.array(v)[o] for v in (X, M, LO, HI)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=CFG, default="e32c")
    c = CFG[ap.parse_args().config]
    cfg = ap.parse_args().config
    m = P.load(c["map"], c["ks"])
    aa, fit, _ = P.smooth_sst(m["a"], m["vip_stim"], m["sst_stim"], c["k"], m["n"])

    full = rows(c["full"], c["ks"])
    abl = {arm: {} for arm, *_ in ARMS}
    for lv, rs in rows([c["abl"]], c["ks"]).items():
        for r in rs:
            abl[r["arm"]].setdefault(lv, []).append(r)
    lv_all = np.array(sorted(full)); E_all, _ = P.to_E(lv_all, aa, fit)
    keep = (E_all >= 0.30 - 1e-9) & (E_all <= c["emax"] + 1e-9)
    lv_full = [float(x) for x in lv_all[keep]]
    lv_abl = sorted(abl["A"])
    E_of = dict(zip([float(x) for x in lv_all], E_all))
    E_of.update(zip(lv_abl, P.to_E(np.array(lv_abl), aa, fit)[0]))

    hit = lambda r: r["choice"] == "1"
    def dprime_series(by, levels):
        X, M, LO, HI = series(by, levels, E_of, hit)
        n = np.array([len({r["seed"] for r in by[lv]}) for lv in levels])[np.argsort([E_of[l] for l in levels])]
        z = lambda q: 2 * norm.ppf(np.clip(q, 0.5 / n, 1 - 0.5 / n))
        return X, z(M), z(LO), z(HI)

    pd = np.load(P.NPZ)
    pw = (pd["E"] >= 0.30 - 1e-9) & (pd["E"] <= 0.52 + 1e-9)
    for q, ylab in (("dprime", "d′  (detection sensitivity)"), ("sst", "SST rate (Hz)"), ("vip", "VIP rate (Hz)")):
        fig, ax = plt.subplots(figsize=(7.5, 5))
        if q == "dprime":
            ax.plot(pd["E"][pw], pd["dprime"][pw], "k-", lw=2.4, label="Beerendonk et al. (2024)")
            ceil = 2 * norm.ppf(1 - 0.5 / 20)
            ax.axhline(ceil, color="0.45", ls=":", lw=1.3, label="ceiling: every trial a hit")
            ax.axhline(0, color="k", lw=0.6)
        get = {"dprime": None, "sst": lambda r: float(r["sst_stim"]), "vip": lambda r: float(r["vip_stim"])}[q]
        # full model
        X, M, LO, HI = dprime_series(full, lv_full) if q == "dprime" else series(full, lv_full, E_of, get)
        ax.plot(X, M, "o-", color=c["col"], ms=5, lw=2.4, label=f"{c['name']}: full model (A+B)")
        ax.fill_between(X, LO, HI, facecolor=c["col"], alpha=0.12, edgecolor=c["col"], lw=0.8, ls="--")
        # single-brake arms
        for arm, col, mk, lab in ARMS:
            X, M, LO, HI = dprime_series(abl[arm], lv_abl) if q == "dprime" else series(abl[arm], lv_abl, E_of, get)
            ax.plot(X, M, "-", marker=mk, color=col, ms=7, lw=2.2, label=lab)
            ax.fill_between(X, LO, HI, facecolor=col, alpha=0.08, lw=0)
        if q == "vip":
            from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(FixedLocator([2, 3, 5, 10, 20, 30, 50, 100, 150]))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_major_formatter(ScalarFormatter())
            ylab += "  (log scale)"
        if c["emax"] > 0.52:
            ax.axvspan(0.52, c["emax"] + 0.01, color="0.93", zorder=0)
            ax.text(0.535, {"dprime": 0.6, "sst": 0.6, "vip": 0.72}[q], "outside\nBeerendonk\net al.'s\nwindow", va="center", transform=ax.get_xaxis_transform(),
                    ha="center", fontsize=8, color="0.45")
        ax.set_xlim(0.29, c["emax"] + 0.01)
        ax.set_xlabel("arousal E (Beerendonk et al. axis; model placed by SST phase)")
        ax.set_ylabel(ylab)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        h_, l_ = ax.get_legend_handles_labels()
        fig.legend(h_, l_, loc="lower center", ncol=1, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 0.04))
        fig.text(0.5, 0.008, "Shaded: 95% CI (seed bootstrap). Full model: 80 seeds per point; "
                 "single-brake arms: 20 seeds per point, the same seeds.", ha="center", fontsize=7.5, color="0.3")
        fig.tight_layout(rect=(0, 0.25 if q == "dprime" else 0.21, 1, 1))
        for ext in ("png", "pdf"):
            fig.savefig(P.RES / f"ablation_{cfg}_{q}.{ext}", dpi=160)
        plt.close(fig)
        print(P.RES / f"ablation_{cfg}_{q}.png")


if __name__ == "__main__":
    main()
