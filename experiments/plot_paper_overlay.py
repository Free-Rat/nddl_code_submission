"""Overlay model curves on paper-1's Fig. 3E: hit, d', VIP, SST (2x2).

Model arousal levels are placed on the paper's E axis with the
behaviour-independent SST-phase map of paper_sst_map.py (inverse direction).
One curve per (tag, config). Usage:
  python experiments/plot_paper_overlay.py --tag rep_main --tag u_confirm \
      [--out NAME] [--title TEXT]
"""
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm

from paper_sst_map import NPZ, RES, load_model, load_rates, paper_sst

TAG_LABEL = {"rep_main": "E29 R2", "u_confirm": "E26 (g_VS 2.3, supra-data)"}
FIXED = {"u_confirm": "#9a9a9a", "rep_main": "#1f6fb4"}
CYCLE = ["#d95f02", "#1b9e77", "#7570b3", "#e7298a", "#66a61e", "#a6761d"]


def paper_vip(E):
    return np.minimum(50.0 * (0.1 * np.asarray(E, float) + 0.36), 20.0)


def model_to_E(sst):
    Eg = np.linspace(0.25, 0.60, 3501)
    sg = paper_sst(Eg)
    s0, smin, s1 = paper_sst(0.25), paper_sst(0.40), paper_sst(0.60)
    i = int(np.argmin(sst))
    out = []
    for k, s in enumerate(sst):
        if k <= i:
            ph = (sst[0] - s) / max(sst[0] - sst[i], 1e-9)
            target, m = s0 - ph * (s0 - smin), Eg <= 0.40
        else:
            ph = (s - sst[i]) / max(sst[-1] - sst[i], 1e-9)
            target, m = smin + ph * (s1 - smin), Eg >= 0.40
        out.append(Eg[m][np.argmin(np.abs(sg[m] - target))])
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", action="append", required=True)
    ap.add_argument("--out", default="paper_overlay")
    ap.add_argument("--title", default="Model vs paper-1 Fig. 3E")
    args = ap.parse_args()
    pd = np.load(NPZ)
    fig, axs = plt.subplots(2, 2, figsize=(11, 8))
    (ah, ad), (av, asst) = axs
    Eg = np.linspace(0.25, 0.60, 200)
    for ax in axs.ravel():
        ax.axvspan(0.30, 0.52, color="#f3e6c4", alpha=0.6, lw=0)
        ax.axvline(0.40, color="k", ls=":", lw=0.8)
        ax.set_xlabel("paper arousal E (model a placed by SST-phase map)")
    ah.plot(pd["E"], pd["hit"], "k-", lw=2.2, label="paper-1")
    ad.plot(pd["E"], pd["dprime"], "k-", lw=2.2, label="paper-1")
    av.plot(Eg, paper_vip(Eg), "k-", lw=2.2, label="paper-1 (20 Hz cap)")
    asst.plot(Eg, paper_sst(Eg), "k-", lw=2.2, label="paper-1")
    ci = 0
    for tag in args.tag:
        rates = load_rates(tag)
        for key, (a, sst, hit, n) in load_model(tag).items():
            if tag in FIXED and len(load_model(tag)) == 1:
                c = FIXED[tag]
            else:
                c = CYCLE[ci % len(CYCLE)]; ci += 1
            lab = TAG_LABEL.get(tag, tag)
            short = " ".join(w for w in key.split() if w.startswith(("arm", "kS", "gvs", "kV", "sig", "mu", "sstT"))
                             or w in ("AB", "A", "B", "none"))
            lab = f"{lab}: {short}"
            E = model_to_E(sst)
            se = np.sqrt(np.clip(hit * (1 - hit), 1e-4, None) / n)
            dp = 2 * norm.ppf(np.clip(hit, 0.5 / n, 1 - 0.5 / n))
            ah.errorbar(E, hit, yerr=1.96 * se, fmt="o-", color=c, ms=4, capsize=2, label=lab)
            ad.plot(E, dp, "o-", color=c, ms=4, label=lab)
            ar, d = rates[key]
            for ax, col in ((av, "vip_stim"), (asst, "sst_stim")):
                m, s = d[col]
                ax.errorbar(E, m, yerr=1.96 * s, fmt="o-", color=c, ms=4, capsize=2, label=lab)
            for x, y, aa in zip(E, hit, a):
                ah.annotate(f"{aa:g}", (x, y), textcoords="offset points",
                            xytext=(3, -9), fontsize=6, color=c)
    ah.set_ylabel("hit rate (E1 wins)"); ah.set_ylim(-0.02, 1.02)
    ad.set_ylabel("d′ = 2·z(hit)"); ad.set_ylim(-3.5, 3.5); ad.axhline(0, color="k", lw=0.5)
    av.set_ylabel("VIP rate (Hz), stimulus window"); av.set_ylim(bottom=0)
    asst.set_ylabel("SST rate (Hz), stimulus window"); asst.set_ylim(bottom=0)
    ah.legend(fontsize=6.5, loc="lower center")
    fig.suptitle(args.title + "   (shaded: paper's plotted window; numbers = model a)", fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(RES / f"{args.out}.{ext}", dpi=150)
    print(RES / f"{args.out}.png")


if __name__ == "__main__":
    main()
