"""Presentation version of the final figure: smooth whole-curve fits instead of
15 noisy per-level points.

For each model curve (same --curve spec as plot_final.py):
  - levels are placed on paper-1's E axis by the smoothed SST-phase map;
  - hit is fitted over ALL trials in the window with a probit-quadratic in a
    (choice ~ Phi(b0 + b1 (a-a0) + b2 (a-a0)^2)); line = fit, band = 95% CI
    (delta method). d' = 2 * probit, so the d' band is exact from the same fit;
  - adjacent levels are pooled in threes (filled points, 95% CI);
  - raw per-level points are drawn faint.
The fit is DESCRIPTIVE / post-hoc (not in the 14:29 declaration). The
declared sign tests remain the confirmatory result.
"""
import argparse
import csv
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.stats import norm

import plot_final as P


def trials(tags, ks):
    a, y, sd = [], [], []
    for t in tags:
        for r in csv.DictReader(open(P.RES / f"exp4_{t}_trials.csv")):
            if abs(float(r["kappa_s_scale"]) - ks) < 1e-6:
                a.append(float(r["a"])); y.append(r["choice"] == "1"); sd.append(f"{t}:{r['seed']}")
    return np.array(a), np.array(y, float), np.array(sd)


def probit_quad(a, y, a0):
    X = np.c_[np.ones_like(a), a - a0, (a - a0) ** 2]
    nll = lambda b: -np.sum(y * norm.logcdf(X @ b) + (1 - y) * norm.logsf(X @ b))
    b = minimize(nll, np.zeros(3), method="BFGS").x
    e = X @ b; p = np.clip(norm.cdf(e), 1e-6, 1 - 1e-6)
    W = norm.pdf(e) ** 2 / (p * (1 - p))
    C = np.linalg.inv(X.T @ (X * W[:, None]))
    return b, C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--curve", action="append", required=True)
    ap.add_argument("--emin", type=float, default=0.30)
    ap.add_argument("--emax", type=float, default=0.52)
    ap.add_argument("--out", default="final_three_curves_fit")
    ap.add_argument("--clip-window", action="store_true", help="drop levels mapped outside [emin, emax]")
    ap.add_argument("--nboot", type=int, default=400)
    args = ap.parse_args()
    pd = np.load(P.NPZ)
    win = (pd["E"] >= args.emin - 1e-9) & (pd["E"] <= args.emax + 1e-9)
    fig, axs = plt.subplots(2, 2, figsize=(11, 8))
    (ah, ad), (av, asst) = axs
    Eg = np.linspace(args.emin, args.emax, 200)
    ah.plot(pd["E"][win], pd["hit"][win], "k-", lw=2.2, label="paper-1 (rate model, 3000 trials/level)")
    ad.plot(pd["E"][win], pd["dprime"][win], "k-", lw=2.2, label="paper-1")
    av.plot(Eg, P.paper_vip(Eg), "k-", lw=2.2, label="paper-1")
    asst.plot(Eg, P.paper_sst(Eg), "k-", lw=2.2, label="paper-1")
    xs = [args.emin, args.emax]
    for ci, spec in enumerate(args.curve):
        label, tags, ks, k = spec.split("|")
        tags = tags.split(","); ks = float(ks)
        d = P.load(tags, ks)
        aa, fit, rms = P.smooth_sst(d["a"], d["vip_stim"], d["sst_stim"], float(k), d["n"])
        E, amin = P.to_E(d["a"], aa, fit)
        # every level of the sweep is shown (declared windows are in model a, not E);
        # --clip-window restores the old E-window filter
        keep = ((E >= args.emin - 1e-9) & (E <= args.emax + 1e-9)) if args.clip_window \
            else np.ones_like(E, bool)
        c = P.COLS[ci % len(P.COLS)]
        lv = d["a"][keep]; El = E[keep]; o = np.argsort(El); lv, El = lv[o], El[o]
        a_t, y_t, s_t = trials(tags, ks)
        m = np.isin(np.round(a_t, 3), np.round(lv, 3))
        a_t, y_t, s_t = a_t[m], y_t[m], s_t[m]
        b, C = probit_quad(a_t, y_t, amin)
        # fine grid in a between the extreme kept levels, mapped to E
        ga = np.linspace(lv.min(), lv.max(), 300)
        gE, _ = P.to_E(ga, aa, fit)
        X = np.c_[np.ones_like(ga), ga - amin, (ga - amin) ** 2]
        eta = X @ b
        # seed-level (cluster) bootstrap: seeds are shared across levels
        useeds = np.unique(s_t); idx = {u: np.where(s_t == u)[0] for u in useeds}
        rng = np.random.default_rng(1); bs = []; b2s = []
        for _ in range(args.nboot):
            pick = np.concatenate([idx[u] for u in rng.choice(useeds, len(useeds))])
            bb, _ = probit_quad(a_t[pick], y_t[pick], amin); bs.append(X @ bb); b2s.append(bb[2])
        lo, hi = np.percentile(np.array(bs), [2.5, 97.5], axis=0)
        og = np.argsort(gE); gE, eta, lo, hi = gE[og], eta[og], lo[og], hi[og]
        ntot = int(m.sum())
        lab = f"{label}  [{len(lv)} levels, {ntot} trials]"
        ah.plot(gE, norm.cdf(eta), color=c, lw=2.2, label=lab)
        ah.fill_between(gE, norm.cdf(lo), norm.cdf(hi), color=c, alpha=0.2, lw=0)
        ad.plot(gE, 2 * eta, color=c, lw=2.2, label=lab)
        ad.fill_between(gE, 2 * lo, 2 * hi, color=c, alpha=0.2, lw=0)
        # raw (faint) and pooled-in-threes points
        hit = np.array([y_t[np.isclose(a_t, x)].mean() for x in lv])
        nlv = np.array([np.isclose(a_t, x).sum() for x in lv])
        ah.plot(El, hit, "o", color=c, ms=3, alpha=0.3)
        ad.plot(El, 2 * norm.ppf(np.clip(hit, 0.5 / nlv, 1 - 0.5 / nlv)), "o", color=c, ms=3, alpha=0.3)
        grp = [list(range(i, min(i + 3, len(lv)))) for i in range(0, len(lv), 3)] if len(lv) > 6 \
            else [[i] for i in range(len(lv))]
        for g in grp:
            mm = np.isin(np.round(a_t, 3), np.round(lv[g], 3))
            h, n = y_t[mm].mean(), mm.sum(); e0 = El[g].mean()
            s = 1.96 * np.sqrt(max(h * (1 - h), 1e-4) / n)
            hc = np.clip(h, 0.5 / n, 1 - 0.5 / n)
            ah.errorbar(e0, h, yerr=s, fmt="o", color=c, ms=6, mec="k", mew=0.6, capsize=3)
            ad.errorbar(e0, 2 * norm.ppf(hc), yerr=2 * s / max(norm.pdf(norm.ppf(hc)), 1e-3),
                        fmt="o", color=c, ms=6, mec="k", mew=0.6, capsize=3)
        for ax, col in ((av, "vip_stim"), (asst, "sst_stim")):
            ax.errorbar(El, d[col][keep][o], yerr=1.96 * d[col + "_se"][keep][o], fmt="o-",
                        color=c, ms=4, capsize=2, label=label)
        p_quad = float(np.mean(np.array(b2s) >= 0))  # seed-bootstrap one-sided
        xs.extend([gE.min(), gE.max()])
        print(f"{label}: SST fit rms {rms:.3f}, min a={amin:.2f}; probit-quad curvature "
              f"b2={b[2]:.3f} (seed-bootstrap P(b2>=0)={p_quad:.3f}); "
              f"fit d' range {2*eta.min():.2f}..{2*eta.max():.2f}; levels {np.round(lv,2).tolist()}")
    for ax in axs.ravel():
        ax.axvline(0.40, color="k", ls=":", lw=0.8)
        ax.set_xlim(min(xs) - 0.01, max(xs) + 0.01)
        ax.set_xlabel("paper-1 arousal E (model levels placed by SST phase, not measured E)")
        ax.grid(alpha=0.25)
    ah.set_ylabel("hit rate"); ad.set_ylabel("d′"); ad.axhline(0, color="k", lw=0.5)
    av.set_ylabel("VIP rate (Hz)"); av.set_ylim(bottom=0); asst.set_ylabel("SST rate (Hz)")
    ah.legend(fontsize=7, loc="lower center")
    fig.text(0.5, 0.005, "Lines: probit-quadratic fit over all trials (shaded: 95% seed-bootstrap CI; descriptive, post-hoc). "
             "Large points: pooled levels (95% CI). Faint points: single levels.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(P.RES / f"{args.out}.{ext}", dpi=150)
    print(P.RES / f"{args.out}.png")


if __name__ == "__main__":
    main()
