"""Final figure in the style of history_overlay.png (2x2: hit, d', VIP, SST vs paper-1 E),
restricted to paper-1's plotted window.

--curve "label|data_tags|map_tags|kappa_S|k|pool|colour"
  data_tags : runs whose trials are plotted (final sweep only)
  map_tags  : runs whose SST(a) fixes the SST-phase map (the SAME map that defined the
              declared windows: E31 -> kvb_std_confirm, E32c -> e32c_screen)
  pool      : number of adjacent levels pooled into one point (1 = none;
              0 = pool by 5 equal-width E bins across the window, point at the bins' mean E)
Error bars: 95% CI by bootstrap over SEEDS (per-seed mean over the pooled levels).
Seeds are shared across levels and outcomes are strongly seed-correlated (E31: r = 0.63),
so a binomial CI on the pooled trials (the earlier version) was ~1.5x too narrow. Labels = model arousal a.
"""
import argparse
import csv
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm

import plot_final as P


def rows(tags, ks):
    by = defaultdict(list)
    for t in tags:
        for r in csv.DictReader(open(P.RES / f"exp4_{t}_trials.csv")):
            if abs(float(r["kappa_s_scale"]) - ks) < 1e-6:
                by[round(float(r["a"]), 3)].append(r)
    return by


def seed_boot(R, key, B=4000, seed=0):
    """Mean, 95% percentile CI and n over seeds of the per-seed mean of key(r)."""
    by = defaultdict(list)
    for r in R:
        by[r["seed"]].append(key(r))
    x = np.array([np.mean(v) for v in by.values()])
    m = x[np.random.default_rng(seed).integers(0, len(x), (B, len(x)))].mean(1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return x.mean(), lo, hi, len(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--curve", action="append", required=True)
    ap.add_argument("--emin", type=float, default=0.30)
    ap.add_argument("--emax", type=float, default=0.52)
    ap.add_argument("--out", default="final_clean")
    ap.add_argument("--labels", action="store_true", help="annotate points with model a")
    ap.add_argument("--split", action="store_true", help="also save d', VIP and SST as separate figures (<out>_dprime/_vip/_sst)")
    ap.add_argument("--title", default="Beerendonk et al. (2024) vs spiking model (both brakes, A+B) in their plotted arousal window")
    args = ap.parse_args()
    pd = np.load(P.NPZ)
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.8))
    (ah, ad), (av, asst) = axs
    w = (pd["E"] >= args.emin - 1e-9) & (pd["E"] <= args.emax + 1e-9)
    Eg = np.linspace(args.emin, args.emax, 200)
    ah.plot(pd["E"][w], pd["hit"][w], "k-", lw=2.2, label="Beerendonk et al. (2024)")
    ad.plot(pd["E"][w], pd["dprime"][w], "k-", lw=2.2)
    av.plot(Eg, P.paper_vip(Eg), "k-", lw=2.2)
    asst.plot(Eg, P.paper_sst(Eg), "k-", lw=2.2)
    notes = []
    store = []
    for spec in args.curve:
        label, dtags, mtags, ks, k, pool, col = spec.split("|")
        ks, k, pool = float(ks), float(k), int(pool)
        m = P.load(mtags.split(","), ks)
        aa, fit, _ = P.smooth_sst(m["a"], m["vip_stim"], m["sst_stim"], k, m["n"])
        by = rows(dtags.split(","), ks)
        lv = np.array(sorted(by))
        E, _ = P.to_E(lv, aa, fit)
        keep = (E >= args.emin - 1e-9) & (E <= args.emax + 1e-9)   # paper's plotted window only
        lv, E = lv[keep], E[keep]
        if pool == 0:   # pool by equal-width bins on paper-1's E axis (5 bins across the window)
            edges = np.linspace(args.emin, args.emax, 6); bi = np.clip(np.digitize(E, edges) - 1, 0, 4)
            groups = [list(np.where(bi == b)[0]) for b in range(5) if np.any(bi == b)]
        else:
            groups = [list(range(i, min(i + pool, len(lv)))) for i in range(0, len(lv), pool)]
        X, H, CI, D, DCI, V, S, SS, LAB, N, NS = [], [], [], [], [], [], [], [], [], [], []
        for g in groups:
            R = [r for j in g for r in by[lv[j]]]
            n = len(R)
            h, lo, hi, ns = seed_boot(R, lambda r: r["choice"] == "1")
            X.append(E[g].mean()); H.append(h); N.append(n); NS.append(ns)
            CI.append((h - lo, hi - h))
            z = lambda q: 2 * norm.ppf(np.clip(q, 0.5 / n, 1 - 0.5 / n))
            D.append(z(h)); DCI.append((z(h) - z(lo), z(hi) - z(h)))
            V.append(np.mean([float(r["vip_stim"]) for r in R]))
            sm, slo, shi, _ = seed_boot(R, lambda r: float(r["sst_stim"]))
            S.append(sm); SS.append((sm - slo, shi - sm))
            LAB.append(f"{lv[g[0]]:g}" if len(g) == 1 else f"{lv[g[0]]:g}–{lv[g[-1]]:g}")
        nl = sorted({len(g) for g in groups})
        lab = label
        notes.append(f"{label.split(':')[0]}: {len(groups)} points, {min(NS)} seeds" +
                     (f" × {nl[0]}–{nl[-1]} pooled levels" if nl[-1] > 1 else "") + " per point")
        # shaded 95% bands instead of error bars (user request 16:10)
        Xa, Ha, Da, Sa = map(np.array, (X, H, D, S))
        CIa, DCIa, SSa = np.array(CI), np.array(DCI), np.array(SS)
        ah.plot(Xa, Ha, "o-", color=col, ms=5, lw=2.2, label=lab)
        ah.fill_between(Xa, Ha - CIa[:, 0], Ha + CIa[:, 1], facecolor=col, alpha=0.12, edgecolor=col, lw=0.8, ls="--")
        ad.plot(Xa, Da, "o-", color=col, ms=5, lw=2.2)
        ad.fill_between(Xa, Da - DCIa[:, 0], Da + DCIa[:, 1], facecolor=col, alpha=0.12, edgecolor=col, lw=0.8, ls="--")
        av.plot(X, V, "o-", color=col, ms=5, lw=2.2)
        store.append(dict(X=Xa, D=Da, DCI=DCIa, V=np.array(V), S=Sa, SS=SSa, col=col, lab=lab))
        asst.plot(Xa, Sa, "o-", color=col, ms=5, lw=2.2)
        asst.fill_between(Xa, Sa - SSa[:, 0], Sa + SSa[:, 1], facecolor=col, alpha=0.12, edgecolor=col, lw=0.8, ls="--")
        for x, y, t in ([] if not args.labels else zip(X, H, LAB)):
            ah.annotate(t, (x, y), textcoords="offset points", xytext=(5, -11), fontsize=7, color=col)
        print(f"{label}: " + "; ".join(f"a {t}: E {x:.3f} hit {h:.3f} d' {d:+.2f} n {n}"
                                       for t, x, h, d, n in zip(LAB, X, H, D, N)))
    for ax in axs.ravel():
        ax.axvline(0.40, color="k", ls=":", lw=0.8)
        ax.set_xlim(args.emin - 0.01, args.emax + 0.01)
        ax.set_xlabel("paper arousal E (model a placed by SST-phase map)")
    ah.set_ylabel("hit rate (E1 wins)"); ah.set_ylim(0.3, 0.85)
    ad.set_ylabel("d′ = 2·z(hit)"); ad.axhline(0, color="k", lw=0.6)
    av.set_ylabel("VIP rate (Hz), stimulus window"); av.set_ylim(bottom=0)
    asst.set_ylabel("SST rate (Hz), stimulus window")
    h_, l_ = ah.get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=len(l_), fontsize=9, frameon=False, bbox_to_anchor=(0.5, 0.035))
    fig.text(0.5, 0.008, "Shaded: 95% CI (seed bootstrap).  " + ";  ".join(notes), ha="center", fontsize=8, color="0.3")
    fig.suptitle(args.title + " ", fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(P.RES / f"{args.out}.{ext}", dpi=150)
    print(P.RES / f"{args.out}.png")
    if args.split:
        note = "Shaded: 95% CI (seed bootstrap).  " + ";  ".join(notes)
        for q, ylab in (("dprime", "d′  (detection sensitivity)"), ("vip", "VIP rate (Hz)"), ("sst", "SST rate (Hz)")):
            f2, ax = plt.subplots(figsize=(7.5, 5))
            if q == "dprime":
                ax.plot(pd["E"][w], pd["dprime"][w], "k-", lw=2.4, label="Beerendonk et al. (2024)")
                ax.axhline(0, color="k", lw=0.6)
            elif q == "vip":
                ax.plot(Eg, P.paper_vip(Eg), "k-", lw=2.4, label="Beerendonk et al. (2024)"); ax.set_ylim(0, 21)
            else:
                ax.plot(Eg, P.paper_sst(Eg), "k-", lw=2.4, label="Beerendonk et al. (2024)")
            for c in store:
                if q == "dprime":
                    ax.plot(c["X"], c["D"], "o-", color=c["col"], ms=5, lw=2.2, label=c["lab"])
                    ax.fill_between(c["X"], c["D"] - c["DCI"][:, 0], c["D"] + c["DCI"][:, 1], facecolor=c["col"],
                                    alpha=0.12, edgecolor=c["col"], lw=0.8, ls="--")
                elif q == "vip":
                    ax.plot(c["X"], c["V"], "o-", color=c["col"], ms=5, lw=2.2, label=c["lab"])
                else:
                    ax.plot(c["X"], c["S"], "o-", color=c["col"], ms=5, lw=2.2, label=c["lab"])
                    ax.fill_between(c["X"], c["S"] - c["SS"][:, 0], c["S"] + c["SS"][:, 1], facecolor=c["col"],
                                    alpha=0.12, edgecolor=c["col"], lw=0.8, ls="--")
            ax.axvline(0.40, color="k", ls=":", lw=0.8)
            ax.set_xlim(args.emin - 0.01, args.emax + 0.01)
            ax.set_xlabel("arousal E (Beerendonk et al. axis; model placed by SST phase)")
            ax.set_ylabel(ylab)
            ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
            h_, l_ = ax.get_legend_handles_labels()
            f2.legend(h_, l_, loc="lower center", ncol=1, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 0.04))
            if q != "vip":
                f2.text(0.5, 0.008, note, ha="center", fontsize=7.5, color="0.3")
            f2.tight_layout(rect=(0, 0.2, 1, 1))
            for ext in ("png", "pdf"):
                f2.savefig(P.RES / f"{args.out}_{q}.{ext}", dpi=160)
            plt.close(f2)
            print(P.RES / f"{args.out}_{q}.png")


if __name__ == "__main__":
    main()
