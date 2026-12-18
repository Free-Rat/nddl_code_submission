"""Figures 1-3 of the report, drawn from the raw trial files in results/.
No simulation is run.

Run from the package root:
    python experiments/make_report_figures.py
Writes report_figures/fig1_circuit.pdf, fig2_arousal.pdf, fig3_ablation.pdf
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import plot_final as P                              # noqa: E402
from plot_final_clean import rows, seed_boot        # noqa: E402

OUT = HERE.parent / "report_figures"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.labelsize": 10, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
                     "legend.fontsize": 9.5, "font.family": "serif", "mathtext.fontset": "cm",
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
BLUE, ORANGE, GREEN, PURPLE = "#1f77b4", "#d95f02", "#2ca02c", "#7d3c98"
HIGH = dict(data=["final_e32c", "final_e32c_dense"], map=["e32c_screen"], ks=0.23, k=0.0495, col=BLUE,
            lab="High-drive (60 pA)")
BOUND = dict(data=["final_e31", "final_e31_fill", "final_e31_ext80"], map=["kvb_std_confirm"], ks=0.27, k=0.0732,
             col=ORANGE, lab="Bounded-drive (28 pA)")
XLAB = "Arousal level\n(rate-model units)"


def mapper(c):
    m = P.load(c["map"], c["ks"])
    aa, fit, _ = P.smooth_sst(m["a"], m["vip_stim"], m["sst_stim"], c["k"], m["n"])
    return lambda lv: P.to_E(np.array(lv), aa, fit)[0]


def curve(by, lv, q):
    key = {"d": lambda r: r["choice"] == "1", "vip": lambda r: float(r["vip_stim"]),
           "sst": lambda r: float(r["sst_stim"])}[q]
    out = []
    for a in lv:
        m, lo, hi, n = seed_boot(by[a], key)
        if q == "d":
            m, lo, hi = (2 * norm.ppf(np.clip(x, .5 / n, 1 - .5 / n)) for x in (m, lo, hi))
        out.append((m, lo, hi))
    return np.array(out).T


def full(c, emax=.52):
    by = rows(c["data"], c["ks"])
    lv = np.array(sorted(by)); E = mapper(c)(lv)
    k = (E >= .30 - 1e-9) & (E <= emax + 1e-9)
    return by, lv[k], E[k]


def draw(ax, x, y, col, mk="o", lab=None, ms=3, band=True, ls="-", **kw):
    ax.plot(x, y[0], ls, marker=mk, color=col, ms=ms, lw=1.5, label=lab, **kw)
    if band:
        ax.fill_between(x, y[1], y[2], color=col, alpha=.14, lw=0)


def tag(ax, t, x=-.2):
    ax.text(x, 1.04, t, transform=ax.transAxes, fontweight="bold", fontsize=11)


pub = np.load(P.NPZ); w = (pub["E"] >= .30 - 1e-9) & (pub["E"] <= .52 + 1e-9)
Eg = np.linspace(.30, .52, 221)

# ---------------------------------------------------------------- Fig 1
fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 3.35), gridspec_kw=dict(width_ratios=[1.45, 1]))
a.set_xlim(0, 10.6); a.set_ylim(-1.55, 6); a.set_aspect("equal"); a.axis("off")
N = {"VIP": (3.2, 4.9, "#0b7a75", "39"), "SST": (3.2, 1.3, "#c98f63", "57"), "A": (7.2, 2.75, "#555555", "240"),
     "B": (7.2, .75, "#a8a8a8", "240"), "I": (9.7, 1.7, "#d9d9d9", "400")}
for k, (x, y, c, n) in N.items():
    r = .95 if k in ("VIP", "SST") else .84
    a.add_patch(Circle((x, y), r, fc=c, ec="k", lw=.8, zorder=3))
    a.text(x, y + .2, k, ha="center", va="center", fontsize=10, fontweight="bold", zorder=4,
           color="w" if k in ("VIP", "A") else "k")
    a.text(x, y - .42, n, ha="center", va="center", fontsize=9.5, zorder=4, color="w" if k in ("VIP", "A") else "k")
exc = dict(arrowstyle="-|>", color="k", lw=1.1, shrinkA=0, shrinkB=0)
inh = dict(arrowstyle="|-|,widthA=0,widthB=.28", color="#b22222", lw=1.3, shrinkA=0, shrinkB=0)
def ar(p, q, s): a.annotate("", xy=q, xytext=p, arrowprops=s, zorder=2)
a.text(.0, 3.2, "Arousal", ha="left", va="center")
ar((.9, 3.55), (2.36, 4.5), exc); ar((.9, 2.85), (2.4, 1.85), exc)
a.text(1.35, 4.35, r"$\kappa_V$", ha="center", fontsize=10); a.text(1.35, 1.75, r"$\kappa_S$", ha="center", fontsize=10)
ar((3.2, 3.93), (3.2, 2.35), inh); a.text(3.4, 3.2, "depressing\nsynapse", va="center", fontsize=9.5); a.text(3.0, 3.2, r"$g_{\mathrm{VS}}$", ha="right", va="center", fontsize=10)
ar((4.16, 1.5), (6.26, 2.4), inh); ar((4.18, 1.2), (6.26, .88), inh)
a.text(5.15, 2.25, r"$g_{\mathrm{SE}}$", ha="center", fontsize=10)
ar((7.2, 4.6), (7.2, 3.63), exc); a.text(7.2, 4.75, "Stimulus", ha="center", va="bottom")
for y0, y1 in ((2.5, 2.05), (1.0, 1.45)):
    a.annotate("", xy=(8.9, y1), xytext=(8.07, y0), arrowprops=dict(arrowstyle="<|-|>", color=".45", lw=.9, shrinkA=0, shrinkB=0))
a.text(8.65, 3.1, "decision\nnetwork", ha="left", va="bottom", fontsize=9.5, color=".3")
yk = -.75                                             # key
ar((.1, yk), (.8, yk), exc); a.text(.95, yk, "excitation", va="center", fontsize=9)
ar((3.75, yk), (4.45, yk), inh); a.text(4.6, yk, "inhibition", va="center", fontsize=9)
a.annotate("", xy=(8.05, yk), xytext=(7.35, yk), arrowprops=dict(arrowstyle="<|-|>", color=".45", lw=.9, shrinkA=0, shrinkB=0))
a.text(8.2, yk, "both", va="center", fontsize=9)
a.text(.1, -1.4, "Numbers: cells per population", va="center", fontsize=9)
E = pub["E"]; f = lambda x: (x - x.min()) / (x.max() - x.min()); Ef = np.linspace(.25, .6, 400)
b.plot(Ef, f(P.paper_vip(Ef)), color="#0b7a75", lw=1.8); b.plot(Ef, f(P.paper_sst(Ef)), color="#a5673a", lw=1.8, ls="--")
b.plot(E, f(pub["dprime"]), color="k", lw=1.3)
b.axvline(.40, color="k", ls=":", lw=.8); b.set_ylim(-.04, 1.22)
b.text(.60, 1.04, "VIP (capped at 20 Hz)", color="#0b7a75", ha="right", fontsize=9.5)
b.text(.285, .86, "SST", color="#a5673a", ha="left", fontsize=9.5)
b.text(.605, .02, "sensitivity $d'$", color="k", ha="right", fontsize=9.5)
b.text(.407, .46, "cap\nonset", color="k", ha="left", va="center", fontsize=9)
b.set_xlabel(XLAB); b.set_ylabel("Normalised value"); b.set_yticks([0, .5, 1])
tag(a, "A", 0); tag(b, "B")
fig.tight_layout(w_pad=1); fig.savefig(OUT / "fig1_circuit.pdf"); plt.close(fig)

# ---------------------------------------------------------------- Fig 2
w2 = (pub["E"] >= .30 - 1e-9) & (pub["E"] <= .545); Eg = np.linspace(.30, .545, 250)
fig, ax = plt.subplots(1, 3, figsize=(6.3, 3.05), gridspec_kw=dict(width_ratios=[1.35, 1, 1]))
ax[0].plot(pub["E"][w2], pub["dprime"][w2], "k-", lw=1.8, label="Rate model")
ax[2].plot(Eg, P.paper_sst(Eg), "k-", lw=1.8)
ax[1].axhline(20, color="k", lw=1.8); ax[1].text(55, 18.2, "rate-model cap", fontsize=9.5, ha="right")
ax[1].axvspan(22, 29, color=".85", lw=0, zorder=0)
for c in (HIGH, BOUND):
    by, lv, e = full(c, .545)
    draw(ax[0], e, curve(by, lv, "d"), c["col"], lab=c["lab"])
    draw(ax[2], e, curve(by, lv, "sst"), c["col"])
    pa = np.array([np.mean([float(r["drive_pA"]) for r in by[a_]]) for a_ in lv])
    v = curve(by, lv, "vip")
    draw(ax[1], pa, v, c["col"], **(dict(ms=5.5, zorder=2) if c is BOUND else dict(ms=2.5, zorder=3)))
    print(c["lab"], len(lv), "levels; pA", pa.round(1), "VIP", v[0].round(1))
ax[0].axhline(0, color="k", lw=.5); ax[0].set_ylabel("Sensitivity $d'$"); ax[1].set_ylabel("VIP rate (Hz)")
ax[2].set_ylabel("SST rate (Hz)"); ax[1].set_ylim(0, 21.5); ax[1].set_xlim(0, 56); ax[1].set_xlabel("Drive to VIP (pA)")
for x, t in zip(ax, "ABC"):
    if t != "B": x.axvline(.40, color="k", ls=":", lw=.8); x.set_xlabel(XLAB)
    tag(x, t, -.28 if t != "A" else -.2)
h, l = ax[0].get_legend_handles_labels()
fig.legend([h[0], h[2], h[1]], [l[0], l[2], l[1]], loc="lower center", ncol=3, frameon=False, columnspacing=1.4)
fig.tight_layout(rect=(0, .08, 1, 1), w_pad=.8); fig.savefig(OUT / "fig2_arousal.pdf"); plt.close(fig)

# ---------------------------------------------------------------- Fig 3
fig, ax = plt.subplots(1, 3, figsize=(6.3, 3.05), gridspec_kw=dict(width_ratios=[1.2, 1, 1]))
M = mapper(HIGH)
arms = {k: {} for k in "AB"}
for a_, rs in rows(["e32c_ablate"], .23).items():
    for r in rs: arms[r["arm"]].setdefault(a_, []).append(r)
seeds = {r["seed"] for rs in arms["A"].values() for r in rs}
fullby = {a_: [r for r in rs if r["seed"] in seeds] for a_, rs in rows(["final_e32c"], .23).items() if a_ in arms["A"]}
assert all(len(v) == len(seeds) == 20 for v in fullby.values()) and len(fullby) == 3
for x, q in zip(ax, ("d", "vip", "sst")):
    for by_, col, mk, lab, ms, z in ((fullby, BLUE, "o", "Full model", 3.5, 5), (arms["A"], GREEN, "s", "No synaptic depression", 6, 3),
                                     (arms["B"], PURPLE, "^", "No VIP AHP", 5, 4)):
        la = sorted(by_); draw(x, M(la), curve(by_, la, q), col, mk, lab, ms=ms, zorder=z)
    if q == "d": print("Fig3 full (20 seeds) d'", curve(fullby, sorted(fullby), "d")[0].round(2))
top = 2 * norm.ppf(1 - .5 / 20)
ax[0].axhline(top, color=".5", ls=":", lw=1); ax[0].axhline(0, color="k", lw=.5); ax[0].set_ylim(-1.9, 4.6)
ax[0].text(.30, top + .12, "all hits", color=".35", fontsize=9.5)
ax[0].set_ylabel("Sensitivity $d'$"); ax[1].set_ylabel("VIP rate (Hz, log scale)"); ax[2].set_ylabel("SST rate (Hz)")
ax[1].set_yscale("log"); ax[1].set_yticks([3, 10, 30, 100]); ax[1].set_yticklabels(["3", "10", "30", "100"]); ax[1].minorticks_off()
for x, t in zip(ax, "ABC"):
    x.set_xlabel(XLAB); tag(x, t, -.28 if t != "A" else -.2)
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, columnspacing=1.4)
fig.tight_layout(rect=(0, .08, 1, 1), w_pad=.8); fig.savefig(OUT / "fig3_ablation.pdf"); plt.close(fig)
