"""Final ablation figure: AB vs A-only vs B-only at the declared left/peak/right levels of each final config
(n=20, AB taken from the same seeds of the sweep)."""
import csv, collections, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import plot_final as P
CFG = [("E31 (28 pA)", "e31_ablate", "final_e31", [1.25, 3.0, 4.75], 91020),
       ("E32c (60 pA)", "e32c_ablate", "final_e32c", [0.7, 2.6, 4.45], 93020)]
ARM = {"AB": ("k", "both brakes (A+B)"), "A": ("#d95f02", "A only (no STD)"), "B": ("#7570b3", "B only (no AHP)")}
fig, axs = plt.subplots(2, 3, figsize=(13, 7))
for i, (name, abl, ab, lv, smax) in enumerate(CFG):
    d = collections.defaultdict(list)
    for r in csv.DictReader(open(P.RES / f"exp4_{abl}_trials.csv")): d[(r["arm"], round(float(r["a"]), 2))].append(r)
    for r in csv.DictReader(open(P.RES / f"exp4_{ab}_trials.csv")):
        if int(r["seed"]) < smax and round(float(r["a"]), 2) in lv: d[("AB", round(float(r["a"]), 2))].append(r)
    for arm, (c, lab) in ARM.items():
        G = [d[(arm, l)] for l in lv]
        h = np.array([np.mean([x["choice"] == "1" for x in g]) for g in G]); n = np.array([len(g) for g in G])
        axs[i, 0].errorbar(range(3), h, yerr=1.96 * np.sqrt(np.clip(h * (1 - h), 1e-4, None) / n), fmt="o-",
                           color=c, lw=2.2, ms=7, capsize=4, label=lab)
        for j, col in ((1, "vip_stim"), (2, "sst_stim")):
            axs[i, j].plot(range(3), [np.mean([float(x[col]) for x in g]) for g in G], "o-", color=c, lw=2.2, ms=7)
    axs[i, 0].set_ylabel(f"{name}\nhit rate"); axs[i, 0].set_ylim(0.2, 1.05)
    axs[i, 1].set_ylabel("VIP rate (Hz)"); axs[i, 1].set_yscale("log"); axs[i, 2].set_ylabel("SST rate (Hz)")
    for j in range(3):
        axs[i, j].set_xticks(range(3)); axs[i, j].set_xticklabels([f"left\n(a={lv[0]:g})", f"peak\n(a={lv[1]:g})", f"right\n(a={lv[2]:g})"])
        axs[i, j].grid(alpha=0.25)
axs[0, 0].legend(fontsize=8, loc="lower right")
axs[0, 0].set_title("Task performance", loc="left"); axs[0, 1].set_title("VIP (log scale)", loc="left"); axs[0, 2].set_title("SST", loc="left")
fig.suptitle("Brake ablation at both final configs (n=20 paired seeds per arm and level)", fontsize=11)
fig.tight_layout()
for ext in ("png", "pdf"): fig.savefig(P.RES / f"final_ablation.{ext}", dpi=150)
print(P.RES / "final_ablation.png")
