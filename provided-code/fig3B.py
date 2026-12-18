"""Fig. 3B: example single trial (translation of fig3B.m)."""
import numpy as np
import matplotlib.pyplot as plt
from ddl_model import parameters, trial

rng = np.random.default_rng(938195)
par = parameters()
Tpulse, mu0 = 1.5, 0.013
Iext = np.zeros(3)

C = 0.02
Iext[0] = mu0 * (1 + C)              # sensory input (contrast C) to E1
rate, choice, RT = trial(par, Iext, 0.3, 0.1, Tpulse, ntrials=1, rng=rng, return_rate=True)
print("choice =", choice[0], " RT =", RT[0])

dt, N = par.dt, rate.shape[1]
time = dt * np.arange(1, N + 1) - 2   # Tmin=dt ... Tmax=triallength, shifted by 2 s
r1, r2 = rate[0], rate[1]
dt2 = 5                               # plot every 5th point
blue1, purple1 = (.1, .6, .8), (.6, 0, .5)

fig, ax = plt.subplots(figsize=(3.5, 2.8))
ax.plot(time[::dt2], r1[::dt2], color=blue1, lw=2)
ax.plot(time[::dt2], r2[::dt2], color=purple1, lw=2)
ax.axhline(par.threshold, ls="--", color="k", lw=1)
ax.set_xlim(0, 1); ax.set_ylim(-2, 25)
ax.set_xlabel("Time (s)"); ax.set_ylabel("Rate (sp/s)")
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig("fig3B.png", dpi=200)
plt.show()
