"""Fig. 3C,D: psychometric and chronometric curves (translation of fig3CD.m)."""
import argparse
import numpy as np
import matplotlib.pyplot as plt
from ddl_model import parameters, trial

ap = argparse.ArgumentParser()
ap.add_argument("--ntrials", type=int, default=300)   # MATLAB: Ntrials = 300
args = ap.parse_args()

rng = np.random.default_rng(938195)
par = parameters()
Tpulse, mu0 = 1.5, 0.013
Iext = np.zeros(3)

Cvals = np.linspace(0, 0.2, 201)                      # Cmin:Cstep:Cmax = 0:0.001:0.2
perf = np.zeros(len(Cvals)); perfF = np.zeros(len(Cvals)); meanRT = np.zeros(len(Cvals))
for k, C in enumerate(Cvals):
    print(f"C = {C:.3f}", flush=True)
    Iext[0] = mu0 * (1 + C)
    choice, RT = trial(par, Iext, 0.3, 0.1, Tpulse, ntrials=args.ntrials, rng=rng)
    perf[k] = np.mean(choice == 1)        # "hit"
    perfF[k] = np.mean(choice == 0)       # "false hit" (no choice), as in the MATLAB code
    meanRT[k] = np.mean(RT)

fig, axs = plt.subplots(2, 2, figsize=(7, 6))
axs[0, 0].plot(Cvals, perf, lw=2); axs[0, 0].set_xlabel("Coherence"); axs[0, 0].set_ylabel("Performance (%)"); axs[0, 0].set_ylim(0.4, 1.1)
axs[0, 1].plot(Cvals, meanRT * 1000, lw=2); axs[0, 1].set_xlabel("Coherence"); axs[0, 1].set_ylabel("Mean RT (ms)")
axs[1, 0].plot(Cvals, perf - perfF, lw=2); axs[1, 0].set_xlabel("Coherence"); axs[1, 0].set_ylabel("Hits - False hits (%)"); axs[1, 0].set_ylim(0, 1.1)
axs[1, 1].axis("off")
for a in axs.ravel():
    for s in ("top", "right"): a.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig("fig3CD.png", dpi=200)
plt.show()
