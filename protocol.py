"""Trial readout and psychometrics.

Decision rule (paper-1's convention): a choice is made when a selective
pool's population rate (sliding flat window, 100 ms default) crosses
15 Hz; the first pool to cross wins; RT is crossing time minus stimulus
onset. If neither crosses within the decision window: no choice.

d-prime is computed under the paper's convention (false alarm = no
choice, i.e. E2-wins count as neither) for comparability with the
published curves, plus the clean convention (E2-wins = incorrect) as a
robustness check.
"""
import numpy as np
import brian2 as b2
from scipy.stats import norm

DECISION_THRESHOLD = 15 * b2.Hz
READOUT_WINDOW = 100 * b2.ms


def smoothed_rate(monitor, width=READOUT_WINDOW):
    """Return (t, rate) of a PopulationRateMonitor, flat-window smoothed."""
    return monitor.t, monitor.smooth_rate(window="flat", width=width)


def trial_readout(R1, R2, stim_on, threshold=DECISION_THRESHOLD,
                  window=READOUT_WINDOW):
    """First-crossing readout for one trial.

    Returns (choice, rt): choice in {0: none, 1: pool1 wins, 2: pool2 wins};
    rt is the crossing time relative to stimulus onset (None if no choice).
    """
    t1, r1 = smoothed_rate(R1, window)
    t2, r2 = smoothed_rate(R2, window)
    # after smoothing, t1 and t2 have equal length (same dt)
    post = t1 >= stim_on  # only crossings after stimulus onset are decisions
    above1 = (r1 > threshold) & post
    above2 = (r2 > threshold) & post
    i1 = int(np.argmax(above1)) if above1.any() else None
    i2 = int(np.argmax(above2)) if above2.any() else None
    if i1 is None and i2 is None:
        return 0, None
    if i2 is None or (i1 is not None and t1[i1] <= t2[i2]):
        return 1, float(t1[i1] - stim_on)
    return 2, float(t2[i2] - stim_on)


def dprime(hits, n, fas, n2):
    """d' = z(hit rate) - z(fa rate), with the paper's FA convention
    (FA = no choice). Edge cases (rate 0 or 1) are clipped to avoid inf,
    matching numpy/pandas-style practice; report clipped bins honestly.
    """
    eps = 1.0 / (2.0 * max(n, n2))
    hit = np.clip(hits / n, eps, 1 - eps)
    fa = np.clip(fas / n2, eps, 1 - eps)
    return float(norm.ppf(hit) - norm.ppf(fa))


def summarize_choices(choices, rts, stim_pool=1):
    """Per-bin summary for a set of trials with a unilateral stimulus.

    Returns dict with hit/miss/e2win/nochoice rates and RTs (paper's
    convention: E2-wins are neither hit nor false alarm).
    """
    n = len(choices)
    out = dict(
        n=n,
        hits=int(np.sum(choices == stim_pool)),
        e2wins=int(np.sum(choices == 2)),
        noch=int(np.sum(choices == 0)),
        rt_hit_mean=float(np.mean([r for c, r in zip(choices, rts)
                                   if c == stim_pool and r is not None]))
        if np.any([c == stim_pool for c in choices]) else None,
    )
    return out
