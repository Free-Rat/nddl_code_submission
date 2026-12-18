"""Talk figures (2026-12-15): d' only, one model per panel, mechanism on the model-arousal axis,
redesigned ablation. Outputs results/talk_*.png/pdf.

  talk_1_target.png     paper-1 d' with the declared windows
  talk_2_e32c.png       E32c vs paper-1, declared tests as brackets
  talk_3_e31.png        E31 vs paper-1, same format
  talk_4_mechanism.png  E32c on model arousal a: VIP / change in SST (+ two-drive decomposition) / d'
  talk_5_ablation.png   E32c ablation: SST per arm + d' per arm vs paper-1's range and the ceiling
"""
import csv
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm

import plot_final as P

BLUE, ORANGE, GREY = "#1f77b4", "#d95f02", "0.55"
WIN = {"left": (0.29, 0.33), "peak": (0.38, 0.42), "right": (0.47, 0.52)}
EMIN, EMAX = 0.30, 0.52
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
pd = np.load(P.NPZ)
pw = (pd["E"] >= EMIN - 1e-9) & (pd["E"] <= EMAX + 1e-9)


def dp(h, n):
    return 2 * norm.ppf(np.clip(h, 0.5 / n, 1 - 0.5 / n))


def levels(tags, ks):
    by = defaultdict(list)
    for t in tags:
        for r in csv.DictReader(open(P.RES / f"exp4_{t}_trials.csv")):
            if abs(float(r["kappa_s_scale"]) - ks) < 1e-6:
                by[round(float(r["a"]), 3)].append(r)
    a = np.array(sorted(by))
    n = np.array([len(by[x]) for x in a])
    h = np.array([np.mean([r["choice"] == "1" for r in by[x]]) for x in a])
    f = lambda c: np.array([np.mean([float(r[c]) for r in by[x]]) for x in a])
    fse = lambda c: np.array([np.std([float(r[c]) for r in by[x]]) / np.sqrt(len(by[x])) for x in a])
    return dict(a=a, n=n, hit=h, vip=f("vip_stim"), sst=f("sst_stim"), sst_se=fse("sst_stim"))


def model_on_E(dtags, mtags, ks, k):
    m = P.load(mtags, ks)
    aa, fit, _ = P.smooth_sst(m["a"], m["vip_stim"], m["sst_stim"], k, m["n"])
    d = levels(dtags, ks)
    E, _ = P.to_E(d["a"], aa, fit)
    keep = (E >= EMIN - 1e-9) & (E <= EMAX + 1e-9)
    o = np.argsort(E[keep])
    out = {key: v[keep][o] for key, v in d.items()}
    out["E"] = E[keep][o]
    return out


def base_axes(ax, title):
    for lo, hi in WIN.values():
        ax.axvspan(lo, hi, color="0.92", zorder=0)
    ax.plot(pd["E"][pw], pd["dprime"][pw], "k-", lw=2.6, label="Beerendonk et al. (2024)", zorder=3)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlim(EMIN - 0.01, EMAX + 0.01)
    ax.set_xlabel("arousal E (Beerendonk et al. axis)")
    ax.set_ylabel("d′  (detection sensitivity)")
    ax.set_title(title, loc="left", fontsize=13)
    for nm, (lo, hi) in WIN.items():
        ax.text((lo + hi) / 2, 1.88, nm + " window", ha="center", va="top", fontsize=9.5, color="0.4")


def model_curve(ax, d, col, lab):
    h, n = d["hit"], d["n"]
    se = np.sqrt(np.clip(h * (1 - h), 1e-4, None) / n)
    lo, hi = dp(h - 1.96 * se, n), dp(h + 1.96 * se, n)
    ax.fill_between(d["E"], lo, hi, color=col, alpha=0.15, lw=0, zorder=1)
    ax.plot(d["E"], dp(h, n), "o-", color=col, lw=2.4, ms=6, label=lab, zorder=4)


def bracket(ax, x0, x1, y, txt, col):
    ax.plot([x0, x0, x1, x1], [y - 0.05, y, y, y - 0.05], color=col, lw=1.6)
    ax.text((x0 + x1) / 2, y + 0.03, txt, ha="center", va="bottom", fontsize=11, color=col, weight="bold")


def fig_dprime(name, d, col, lab, tests, ratio_txt):
    fig, ax = plt.subplots(figsize=(8, 5.2))
    base_axes(ax, "")
    if d is not None:
        model_curve(ax, d, col, lab)
        cx = {k: sum(v) / 2 for k, v in WIN.items()}
        bracket(ax, cx["left"], cx["peak"] - 0.004, 1.45, tests[0], col)
        bracket(ax, cx["peak"] + 0.004, cx["right"], 1.45, tests[1], col)
        if ratio_txt:
            fig.text(0.5, 0.01, ratio_txt.replace("\n", "   ·   "), ha="center", va="bottom", fontsize=9.5, color="0.3")
    ax.set_ylim(-1.0, 1.92)
    ax.legend(loc="lower left", fontsize=9.5, frameon=False)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(P.RES / f"{name}.{ext}", dpi=160)
    plt.close(fig)


# ---------- 1-3: d' figures ----------
e32c = model_on_E(["final_e32c", "final_e32c_dense"], ["e32c_screen"], 0.23, 0.0495)
e31 = model_on_E(["final_e31", "final_e31_fill", "final_e31_ext80"], ["kvb_std_confirm"], 0.27, 0.0732)
fig_dprime("talk_1_target", None, None, None, None, None)
fig_dprime("talk_2_e32c", e32c, BLUE, "E32c: 60 pA drive, measured VIP→SST synapse (80 seeds/point)",
           ("rise  p = 3·10⁻⁵", "fall  p = 0.002"),
           "pre-declared sign tests (within seed)\nfall/rise:  model 0.60   Beerendonk et al. 0.62  (post-hoc)")
fig_dprime("talk_3_e31", e31, ORANGE, "E31: 28 pA drive (within bound), stronger depression (80 seeds/point)",
           ("rise  p = 0.003", "fall  p = 0.21 (n.s.)"),
           "pre-declared sign tests at n=60 (within seed)\nfall/rise:  model 0.34   Beerendonk et al. 0.62  (post-hoc)")

# ---------- 4: mechanism on model arousal ----------
d = levels(["final_e32c", "final_e32c_dense"], 0.23)
k = 0.0495
X = np.c_[np.ones_like(d["a"]), -d["vip"] / (1 + k * d["vip"]), d["a"]]
w = np.sqrt(d["n"])
coef, *_ = np.linalg.lstsq(X * w[:, None], d["sst"] * w, rcond=None)
ag = np.linspace(d["a"].min(), d["a"].max(), 400)
vg = np.interp(ag, d["a"], d["vip"])
inh = -coef[1] * vg / (1 + k * vg); inh -= inh[0]
drv = coef[2] * ag; drv -= drv[0]
tot = inh + drv
amin = ag[np.argmin(tot)]
s0 = coef[0] - coef[1] * vg[0] / (1 + k * vg[0]) + coef[2] * ag[0]
dpm = dp(d["hit"], d["n"])
fig, axs = plt.subplots(3, 1, figsize=(7.5, 9), sharex=True, gridspec_kw={"height_ratios": [1, 1.4, 1.1]})
axs[0].plot(d["a"], d["vip"], "o-", color="#7570b3", lw=2.4, ms=6)
axs[0].set_ylabel("VIP (Hz)")
axs[0].set_title("VIP keeps rising: no saturation", loc="left", fontsize=12)
axs[1].plot(ag, inh, "--", color="#7570b3", lw=2, label="inhibition from VIP (depressing synapse: saturates)")
axs[1].plot(ag, drv, "--", color="#1b9e77", lw=2, label="direct arousal drive to SST (linear)")
axs[1].plot(ag, tot, "-", color="k", lw=2.2, label="sum (fit)")
axs[1].errorbar(d["a"], d["sst"] - s0, yerr=1.96 * d["sst_se"], fmt="o", color="k", ms=5, capsize=2,
                label="SST, measured (change from lowest arousal)")
axs[1].set_ylabel("Δ SST (Hz)")
axs[1].set_title("SST dips (≈0.2 Hz) then turns: depression lets the direct drive win", loc="left", fontsize=12)
axs[1].legend(fontsize=8.5, frameon=False, loc="lower left")
axs[2].plot(d["a"], dpm, "o-", color=BLUE, lw=2.4, ms=6)
axs[2].axhline(0, color="k", lw=0.6)
axs[2].set_ylabel("d′")
axs[2].set_xlabel("model arousal a  (not mapped)")
axs[2].set_title("Performance peaks near the SST minimum", loc="left", fontsize=12)
for ax in axs:
    ax.axvline(amin, color="0.4", ls=":", lw=1.4)
axs[0].text(amin, axs[0].get_ylim()[1], f" SST minimum (fit) a = {amin:.2f}", va="top", fontsize=9, color="0.35")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(P.RES / f"talk_4_mechanism.{ext}", dpi=160)
plt.close(fig)
print(f"mechanism: SST fit min a={amin:.2f}; d' max at a={d['a'][np.argmax(dpm)]:.2f}; "
      f"coef b={coef[1]:.3f} g={coef[2]:.3f}")

# ---------- 5: ablation (E32c) ----------
lv = [0.7, 2.6, 4.45]
by = defaultdict(list)
for r in csv.DictReader(open(P.RES / "exp4_e32c_ablate_trials.csv")):
    by[(r["arm"], round(float(r["a"]), 2))].append(r)
for r in csv.DictReader(open(P.RES / "exp4_final_e32c_trials.csv")):
    if round(float(r["a"]), 2) in lv:
        by[("AB", round(float(r["a"]), 2))].append(r)
ARMS = [("AB", "k", "both brakes (80 seeds)", "U"), ("A", ORANGE, "A only: no depression", "→ ceiling"),
        ("B", "#7570b3", "B only: no VIP adaptation", "→ ceiling")]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.8))
xs = np.arange(3)
for arm, c, lab, beh in ARMS:
    G = [by[(arm, l)] for l in lv]
    s = [np.mean([float(x["sst_stim"]) for x in g]) for g in G]
    v = [np.mean([float(x["vip_stim"]) for x in g]) for g in G]
    h = np.array([np.mean([x["choice"] == "1" for x in g]) for g in G]); n = np.array([len(g) for g in G])
    a1.plot(xs, s, "o-", color=c, lw=2.6, ms=8, label=lab)
    a1.annotate(f"VIP {v[-1]:.0f} Hz", (2, s[-1]), textcoords="offset points", xytext=(8, -4), fontsize=9.5, color=c)
    a2.plot(xs, dp(h, n), "o-", color=c, lw=2.6, ms=8, label=f"{lab}  {beh}")
a1.set_ylabel("SST rate (Hz)"); a1.set_title("SST: only both brakes give a turn", loc="left", fontsize=12)
ceil = dp(1.0, 20)
a2.axhspan(0.1, 1.0, color=BLUE, alpha=0.10)
a2.text(2.25, 0.55, "Beerendonk\net al.\nrange", fontsize=9, color=BLUE, va="center")
a2.axhline(ceil, color="0.5", ls=":", lw=1.2)
a2.text(0.0, ceil + 0.08, "ceiling: every trial a hit", fontsize=9, color="0.4")
a2.set_ylabel("d′"); a2.set_title("Performance: one brake alone saturates", loc="left", fontsize=12)
h_, l_ = a2.get_legend_handles_labels()
fig.legend(h_, l_, loc="lower center", ncol=3, fontsize=10, frameon=False)
a2.set_ylim(-1, ceil + 0.5)
for ax in (a1, a2):
    ax.set_xticks(xs); ax.set_xticklabels(["low", "middle", "high"]); ax.set_xlabel("arousal")
    ax.set_xlim(-0.3, 2.6)
fig.suptitle("Removing either brake from the E32c model (single-brake arms: 20 seeds per level, same seeds as the full model)", fontsize=11, y=0.99)
fig.tight_layout(rect=(0, 0.08, 1, 1))
for ext in ("png", "pdf"):
    fig.savefig(P.RES / f"talk_5_ablation.{ext}", dpi=160)
plt.close(fig)
print("done")

