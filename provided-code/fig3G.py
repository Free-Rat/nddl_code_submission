"""Fig. 3G: simulated session with slowly fluctuating arousal (translation of fig3G.m)."""
import numpy as np
import matplotlib.pyplot as plt
from ddl_model import parameters, trial

rng = np.random.default_rng(938196)
par = parameters()
Tpulse, mu0 = 1.5, 0.013
Iext = np.zeros(3)

# slowly evolving arousal signal across trials (Ornstein-Uhlenbeck)
arousalmean, arousalstd, tauar, sessiondt, sessionlength = 0.4, 0.2, 20, 2, 200
Ntrials = round(sessionlength / sessiondt)            # 100
xi2 = rng.standard_normal(Ntrials)
arousal = np.zeros(Ntrials); hit = np.zeros(Ntrials)
tstep3 = sessiondt / tauar
tstep4 = arousalstd * (sessiondt / tauar) ** 0.5

hit[0] = -1; arousal[0] = arousalmean
for i in range(1, Ntrials):
    arousal[i] = arousal[i-1] + tstep3 * (arousalmean - arousal[i-1]) + tstep4 * xi2[i-1]
    Ipupil = arousal[i]
    C, neurom = 0.02, 0.1
    Iext[0] = mu0 * (1 + C)
    choice, RT = trial(par, Iext, Ipupil, neurom, Tpulse, ntrials=1, rng=rng)
    hit[i] = 0.05 if choice[0] == 1 else -1

def movmean_even(x, k):
    """MATLAB movmean with even window k: elements i-k/2 .. i+k/2-1, shrinking at the ends."""
    n = len(x); out = np.zeros(n)
    for i in range(n):
        lo, hi = max(0, i - k // 2), min(n, i + k // 2)
        out[i] = x[lo:hi].mean()
    return out

arousal2 = movmean_even(arousal, 4)
timesession = np.arange(sessiondt, sessionlength + 1, sessiondt)
hitcolor = (.1, .3, .8)
fig, ax = plt.subplots()
ax.plot(timesession, arousal2, "-", color=(.6, .3, .1), lw=2)
ax.plot(timesession, 2 * hit, "o", mfc=hitcolor, mec=hitcolor)
ax.axhline(arousalmean + 0.5 * arousalstd, ls="--", color="k", lw=1)
ax.axhline(arousalmean, color="k", lw=1)
ax.axhline(arousalmean - 0.5 * arousalstd, ls="--", color="k", lw=1)
ax.set_xlabel("Time (s)"); ax.set_ylabel("Arousal level"); ax.set_ylim(0.05, 0.7)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig("fig3G.png", dpi=200)
plt.show()
