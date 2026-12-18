"""Main presentation figure: the DECLARED windows (left / peak / right), not 15 noisy levels.

Per model curve: hit pooled over each declared window's levels (per-seed means,
95% CI = seed bootstrap), and the paired within-seed differences rise = peak-left,
fall = peak-right (95% CI = seed bootstrap; p = declared exact sign test).
Paper-1 reference = paper mean over the SAME E windows (declaration addendum 15:11:40):
left E 0.29-0.33, peak 0.38-0.42, right 0.47-0.52.

python experiments/plot_windows.py \
  --curve "E31 (28 pA)|final_e31|0.27|1.25,1.5|2.5,2.75,3,3.25,3.5,3.75|4.5,4.75" \
  --curve "E32c (60 pA)|final_e32c|0.23|0.7|2.6|4.45"
"""
import argparse, csv
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import binomtest, norm
import plot_final as P

PW = {"left": (0.29, 0.33), "peak": (0.38, 0.42), "right": (0.47, 0.52)}
XC = {"left": 0.31, "peak": 0.40, "right": 0.495}
COLS = ["#d95f02", "#1f77b4", "#7570b3"]


def per_seed(tag, ks, lv, col):
    H = defaultdict(dict)
    for t in tag.split(","):
        for r in csv.DictReader(open(P.RES / f"exp4_{t}_trials.csv")):
            if abs(float(r["kappa_s_scale"]) - ks) < 1e-6:
                v = (r["choice"] == "1") if col == "choice" else float(r[col])
                H[f"{t}:{r['seed']}"][round(float(r["a"]), 3)] = v
    seeds = sorted(H)
    return np.array([[H[s][round(x, 3)] for x in lv] for s in seeds], float).mean(1)


def boot_ci(x, rng, n=5000):
    bs = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return np.percentile(bs, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--curve", action="append", required=True)
    ap.add_argument("--out", default="final_windows")
    args = ap.parse_args()
    pd = np.load(P.NPZ); rng = np.random.default_rng(0)
    pref = {k: (pd["hit"][(pd["E"] >= lo - 1e-9) & (pd["E"] <= hi + 1e-9)].mean()) for k, (lo, hi) in PW.items()}
    fig, (ah, ad, asst) = plt.subplots(1, 3, figsize=(15, 4.8), gridspec_kw={"width_ratios": [1.3, 1, 1]})
    win = (pd["E"] >= 0.28) & (pd["E"] <= 0.53)
    ah.plot(pd["E"][win], pd["hit"][win], "-", color="0.75", lw=1.5, zorder=0, label="paper-1 curve")
    for k in PW:
        ah.hlines(pref[k], *PW[k], color="k", lw=4, zorder=1)
    ah.plot([], [], "k-", lw=4, label="paper-1, window mean")
    names = list(PW)
    lines = []
    for ci, spec in enumerate(args.curve):
        label, tag, ks, *wins = spec.split("|"); ks = float(ks)
        lv = {k: [float(x) for x in w.split(",")] for k, w in zip(names, wins)}
        c = COLS[ci]; off = (ci - (len(args.curve) - 1) / 2) * 0.008
        Hs = {k: per_seed(tag, ks, lv[k], "choice") for k in names}
        Ss = {k: per_seed(tag, ks, lv[k], "sst_stim") for k in names}
        n = len(Hs["peak"])
        m = [Hs[k].mean() for k in names]; ci_ = [boot_ci(Hs[k], rng) for k in names]
        xs = [XC[k] + off for k in names]
        ah.errorbar(xs, m, yerr=np.abs(np.array(ci_).T - m), fmt="o-", color=c, ms=9, lw=2.5,
                    capsize=5, mec="k", label=f"{label}  (n={n} seeds)")
        sm = [Ss[k].mean() for k in names]; sci = [boot_ci(Ss[k], rng) for k in names]
        asst.errorbar(xs, sm, yerr=np.abs(np.array(sci).T - sm), fmt="o-", color=c, ms=8, lw=2.5,
                      capsize=5, mec="k", label=label)
        for j, (nm, D) in enumerate((("rise", Hs["peak"] - Hs["left"]), ("fall", Hs["peak"] - Hs["right"]))):
            pos, neg = int((D > 0).sum()), int((D < 0).sum())
            p = binomtest(pos, pos + neg, 0.5, alternative="greater").pvalue if pos + neg else np.nan
            lo, hi = boot_ci(D, rng)
            x = j + off * 25
            ad.errorbar(x, D.mean(), yerr=[[D.mean() - lo], [hi - D.mean()]], fmt="o", color=c, ms=10,
                        capsize=6, mec="k", lw=2.5)
            ad.annotate(f"p={p:.3f}" if p >= 0.001 else f"p={p:.0e}", (x, hi), textcoords="offset points",
                        xytext=(0, 6), ha="center", fontsize=9, color=c, weight="bold")
            lines.append(f"{label}: {nm} Δhit {D.mean():+.3f} [{lo:+.3f},{hi:+.3f}] sign-test p={p:.3g}")
        lines.append(f"{label}: window hit {np.round(m,3).tolist()}  SST {np.round(sm,3).tolist()}")
    for j, (a, b) in enumerate((("peak", "left"), ("peak", "right"))):
        ad.hlines(pref[a] - pref[b], j - 0.3, j + 0.3, color="k", lw=4)
    ad.plot([], [], "k-", lw=4, label="paper-1 (same windows)")
    ad.axhline(0, color="k", lw=0.8, ls=":"); ad.margins(y=0.12)
    ad.set_xticks([0, 1]); ad.set_xticklabels(["rise\n(peak − left)", "fall\n(peak − right)"])
    ad.set_xlim(-0.6, 1.6); ad.set_ylabel("paired Δ hit rate (within seed)")
    ad.set_title("B  Declared tests: paired change in hit rate", loc="left", fontsize=11)
    ad.legend(fontsize=8, loc="upper right")
    ah.set_xticks([XC[k] for k in names])
    ah.set_xticklabels(["left\n(E ≈ 0.29–0.33)", "peak\n(E ≈ 0.38–0.42)", "right\n(E ≈ 0.47–0.52)"])
    ah.set_ylabel("hit rate"); ah.set_title("A  Hit rate in the declared arousal windows", loc="left", fontsize=11)
    ah.legend(fontsize=8, loc="lower center")
    asst.set_xticks([XC[k] for k in names]); asst.set_xticklabels(["left", "peak", "right"])
    asst.set_ylabel("SST rate (Hz)"); asst.set_title("C  SST in the same windows", loc="left", fontsize=11)
    for ax in (ah, ad, asst):
        ax.grid(alpha=0.25, axis="y")
    fig.text(0.5, 0.01, "Model levels assigned to windows by SST phase (declared before the sweeps). "
             "Error bars: 95% seed-bootstrap CI. p: pre-declared exact one-sided sign test.",
             ha="center", fontsize=8.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(P.RES / f"{args.out}.{ext}", dpi=150)
    print("\n".join(lines)); print(P.RES / f"{args.out}.png")


if __name__ == "__main__":
    main()
