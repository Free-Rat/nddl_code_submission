"""Final 3-curve figure: paper-1, E31 (28 pA) and E32 (60 pA), on paper-1's E axis.

Each model curve may combine several result tags (e.g. a dense sweep inside the
paper window plus a=0 / a=5 anchor levels from an earlier run at the SAME
config). Levels are placed on the paper axis through a SMOOTH fit of SST(a)
(declared in EXPERIMENT_LOG E32): SST(a) = s0 - b*r/(1+k r) + g*a, where r is
the measured VIP rate and k = u*tau_rec of that config. The raw per-level SST
is still plotted in the SST panel.

Only levels whose mapped E lies in [--emin, --emax] are drawn (default: the
paper's plotted window 0.30-0.52), so the figure shows the paper's range.

Usage:
  python experiments/plot_final.py \
    --curve "E31: 28 pA, STD stronger than Pi allows|kvb_std_confirm,final_e31|0.27|0.0732" \
    --curve "E32: 60 pA, STD weaker than Pi allows|k60_screen,final_e32|0.30|0.0294"
  (fields: label | comma-separated tags | kappa_S | k = u*tau_rec in s)
"""
import argparse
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
COLS = ["#d95f02", "#1b9e77", "#7570b3"]


def paper_sst(E):
    d = 0.1 * np.asarray(E, float) + 0.36
    return np.maximum(20.0 * (-0.1 * np.minimum(50 * d, 20.0) + 2.0 * d) + 32.0, 0.0)


def paper_vip(E):
    return np.minimum(50.0 * (0.1 * np.asarray(E, float) + 0.36), 20.0)


def load(tags, ks):
    by = defaultdict(list)
    for t in tags:
        for r in csv.DictReader(open(RES / f"exp4_{t}_trials.csv")):
            if abs(float(r["kappa_s_scale"]) - ks) < 1e-6:
                by[float(r["a"])].append(r)
    a = np.array(sorted(by))
    n = np.array([len(by[x]) for x in a])
    hit = np.array([np.mean([x["choice"] == "1" for x in by[v]]) for v in a])
    out = {"a": a, "n": n, "hit": hit}
    for c in ("vip_stim", "sst_stim", "e1_stim"):
        v = [[float(x[c]) for x in by[l]] for l in a]
        out[c] = np.array([np.mean(x) for x in v])
        out[c + "_se"] = np.array([np.std(x) / np.sqrt(len(x)) for x in v])
    return out


def smooth_sst(a, vip, sst, k, n):
    X = np.c_[np.ones_like(a), -vip / (1 + k * vip), a]
    w = np.sqrt(n)
    coef, *_ = np.linalg.lstsq(X * w[:, None], sst * w, rcond=None)
    aa = np.linspace(a.min(), a.max(), 2001)
    vv = np.interp(aa, a, vip)
    fit = coef[0] - coef[1] * vv / (1 + k * vv) + coef[2] * aa
    rms = np.sqrt(np.mean((X @ coef - sst) ** 2))
    return aa, fit, rms


def to_E(a_lv, aa, fit, dipnorm=False):
    """SST-phase map through the smooth fit (fit endpoints = dip start / end).

    dipnorm=True: the rebound side is scaled by the model's DIP depth (not its
    own rebound), so a model rebound smaller than its dip maps to less than the
    paper's full right arm (keeps the model's rebound/dip asymmetry)."""
    s0, s1 = fit[0], fit[-1]
    i = int(np.argmin(fit)); smin = fit[i]; amin = aa[i]
    P0, Pm, P1 = paper_sst(0.25), paper_sst(0.40), paper_sst(0.60)
    Eg = np.linspace(0.25, 0.60, 3501); sg = paper_sst(Eg)
    out = []
    for a in a_lv:
        s = np.interp(a, aa, fit)
        if a <= amin:
            ph = (s0 - s) / max(s0 - smin, 1e-9)
            tgt, m = P0 - ph * (P0 - Pm), Eg <= 0.40
        else:
            if dipnorm:
                tgt = Pm + (s - smin) / max(s0 - smin, 1e-9) * (P0 - Pm)
            else:
                tgt = Pm + (s - smin) / max(s1 - smin, 1e-9) * (P1 - Pm)
            m = Eg >= 0.40
        out.append(Eg[m][np.argmin(np.abs(sg[m] - tgt))])
    return np.array(out), amin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--curve", action="append", required=True)
    ap.add_argument("--emin", type=float, default=0.30)
    ap.add_argument("--emax", type=float, default=0.52)
    ap.add_argument("--out", default="final_three_curves")
    ap.add_argument("--dipnorm", action="store_true",
                    help="robustness map: rebound scaled by dip depth")
    args = ap.parse_args()
    pd = np.load(NPZ)
    win = (pd["E"] >= args.emin - 1e-9) & (pd["E"] <= args.emax + 1e-9)
    fig, axs = plt.subplots(2, 2, figsize=(11, 8))
    (ah, ad), (av, asst) = axs
    Eg = np.linspace(args.emin, args.emax, 200)
    ah.plot(pd["E"][win], pd["hit"][win], "k-o", ms=3, lw=2, label="paper-1 (rate model, 3000 trials/level)")
    ad.plot(pd["E"][win], pd["dprime"][win], "k-o", ms=3, lw=2, label="paper-1")
    av.plot(Eg, paper_vip(Eg), "k-", lw=2, label="paper-1 (20 Hz cap)")
    asst.plot(Eg, paper_sst(Eg), "k-", lw=2, label="paper-1")
    for ci, spec in enumerate(args.curve):
        label, tags, ks, k = spec.split("|")
        d = load(tags.split(","), float(ks))
        aa, fit, rms = smooth_sst(d["a"], d["vip_stim"], d["sst_stim"], float(k), d["n"])
        E, amin = to_E(d["a"], aa, fit, args.dipnorm)
        keep = (E >= args.emin - 1e-9) & (E <= args.emax + 1e-9)
        c = COLS[ci % len(COLS)]
        n, hit = d["n"][keep], d["hit"][keep]
        se = np.sqrt(np.clip(hit * (1 - hit), 1e-4, None) / n)
        dp = 2 * norm.ppf(np.clip(hit, 0.5 / n, 1 - 0.5 / n))
        dpse = 2 * se / np.maximum(norm.pdf(norm.ppf(np.clip(hit, 0.5 / n, 1 - 0.5 / n))), 1e-3)
        o = np.argsort(E[keep]); Ek = E[keep][o]
        lab = f"{label} ({keep.sum()} levels, n≈{int(np.median(n))})"
        ah.errorbar(Ek, hit[o], yerr=1.96 * se[o], fmt="o-", color=c, ms=4, capsize=2, label=lab)
        ad.errorbar(Ek, dp[o], yerr=1.96 * dpse[o], fmt="o-", color=c, ms=4, capsize=2, label=lab)
        for ax, col in ((av, "vip_stim"), (asst, "sst_stim")):
            ax.errorbar(Ek, d[col][keep][o], yerr=1.96 * d[col + "_se"][keep][o], fmt="o-",
                        color=c, ms=4, capsize=2, label=lab)
        print(f"{label}: SST smooth-fit rms {rms:.3f} Hz, fitted SST min at a={amin:.2f}; "
              f"levels in window: {np.round(d['a'][keep], 2).tolist()}")
    for ax in axs.ravel():
        ax.axvline(0.40, color="k", ls=":", lw=0.8)
        ax.set_xlim(args.emin - 0.01, args.emax + 0.01)
        ax.set_xlabel("paper-1 arousal E (model levels placed by smoothed SST-phase map)")
        ax.grid(alpha=0.25)
    ah.set_ylabel("hit rate (E1 wins)")
    ad.set_ylabel("d′ = 2·z(hit)"); ad.axhline(0, color="k", lw=0.5)
    av.set_ylabel("VIP rate (Hz)"); av.set_ylim(bottom=0)
    asst.set_ylabel("SST rate (Hz)")
    ah.legend(fontsize=7, loc="lower center")
    fig.suptitle("Paper-1 vs spiking model at bounded (28 pA) and stronger (60 pA) VIP drive — "
                 "paper-1's plotted arousal window"
                 + (" [DIP-NORMALISED map: robustness]" if args.dipnorm else ""), fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(RES / f"{args.out}.{ext}", dpi=150)
    print(RES / f"{args.out}.png")


if __name__ == "__main__":
    main()
