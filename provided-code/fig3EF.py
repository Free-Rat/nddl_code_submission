"""Fig. 3E,F: d' and RT as a function of arousal (translation of fig3EF.m)."""
import argparse
import numpy as np
import matplotlib.pyplot as plt
from ddl_model import parameters, trial, dprime

ap = argparse.ArgumentParser()
ap.add_argument("--ntrials", type=int, default=3000)  # MATLAB: Ntrials = 3000
args = ap.parse_args()
Ntrials = args.ntrials

rng = np.random.default_rng(938195)
par = parameters()
Tpulse, mu0 = 1.5, 0.013
Iext = np.zeros(3)

E = np.linspace(0.25, 0.6, 36)        # Emin:Estep:Emax = 0.25:0.01:0.6
C, neurom = 0.02, 0.10
hit = np.zeros(len(E)); fa = np.zeros(len(E))
rt_hit = np.zeros(len(E)); rt_fa = np.zeros(len(E))
for j, Enow in enumerate(E):
    print(f"arousal = {Enow:.2f}", flush=True)
    Iext[0] = mu0 * (1 + C)
    choice, RT = trial(par, Iext, Enow, neurom, Tpulse, ntrials=Ntrials, rng=rng)
    hit[j] = np.sum(choice == 1) / Ntrials          # "hit": E1 wins
    fa[j] = np.sum(choice == 0) / Ntrials           # "false alarm": no choice (as in the MATLAB code)
    rt_hit[j] = np.sum(RT[choice == 1]) / Ntrials   # MATLAB averages meanRT over ALL trials (zeros included)
    rt_fa[j] = Tpulse * fa[j]

with np.errstate(divide="ignore"):
    dprima = dprime(hit, fa)
rt_plot = 400. + 1000. * np.mean([rt_hit, rt_fa], axis=0)   # mean over the 2 rows, default 400 ms added

fig, axs = plt.subplots(1, 2, figsize=(8, 3))
axs[0].plot(E, dprima, "o-"); axs[0].plot(E, np.zeros_like(E), "k--")
axs[0].set_xlabel("arousal"); axs[0].set_ylabel("d prime")
axs[1].plot(E, rt_plot, "o-"); axs[1].set_xlabel("arousal"); axs[1].set_ylabel("Reaction time (ms)")
fig.tight_layout(); fig.savefig("fig3EF.png", dpi=200)
np.savez("fig3EF_results.npz", E=E, hit=hit, fa=fa, dprime=dprima, rt_plot=rt_plot)
plt.show()
