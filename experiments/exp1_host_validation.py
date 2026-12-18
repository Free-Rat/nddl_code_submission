"""Phase I — host validation: psychometric + chronometric behavior of the
Wang (2002) network across coherences, against the published-behavior
acceptance rows in IMPLEMENTATION.md.

Runs Wang's own 2AFC coherence task at six coherences x N trials
(8-process parallelism; each trial builds and simulates its own network,
~15-20 s). Outputs: printed acceptance table, results JSON, and a
two-panel figure (psychometric + chronometric).
"""
import json
import multiprocessing as mp
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

COHS = [0.0, 3.2, 6.4, 12.8, 25.6, 51.2]  # % coherence (Roitman-Shadlen / Wang grid)
NTRIALS = 24
BASE_SEED = 1000


def run_trial(task):
    """One full trial: build network, run, read out. Runs in a worker."""
    coh, seed = task
    import brian2 as b2
    b2.start_scope()
    import params as P
    from model import build_network
    from protocol import trial_readout

    P.runtime_config()
    cfg = P.host_config(seed=seed, stim="coherence", coh=coh,
                        record_spikes=False)
    m = build_network(cfg)
    m.net.run(cfg.runtime)  # no report in workers

    choice, rt = trial_readout(m.R1, m.R2, cfg.stim_on)
    r1 = m.R1.smooth_rate(window="flat", width=100 * b2.ms)
    r2 = m.R2.smooth_rate(window="flat", width=100 * b2.ms)
    t = m.R1.t
    pre = (t >= 200 * b2.ms) & (t < cfg.stim_on)
    stim = (t >= cfg.stim_on) & (t <= cfg.stim_off)

    return dict(
        coh=coh, seed=seed, choice=choice,
        rt_ms=None if rt is None else float(rt / b2.ms),
        spont1=float(np.mean(r1[pre]) / b2.Hz),
        spont2=float(np.mean(r2[pre]) / b2.Hz),
        peak1=float(np.max(r1[stim]) / b2.Hz),
        peak2=float(np.max(r2[stim]) / b2.Hz),
        spikes_E=int(m.SME_all.num_spikes),
        spikes_I=int(m.SMI_all.num_spikes),
    )


def main():
    t0 = time.time()
    tasks = [(coh, BASE_SEED + 1000 * ci + i)
            for ci, coh in enumerate(COHS) for i in range(NTRIALS)]
    nproc = min(8, os.cpu_count() or 1)
    with mp.get_context("fork").Pool(nproc) as pool:
        results = pool.map(run_trial, tasks)
    wall = time.time() - t0
    print(f"ran {len(results)} trials on {nproc} processes in {wall/60:.1f} min")

    os.makedirs("results", exist_ok=True)

    # ---- summarize per coherence ----
    summary = []
    for coh in COHS:
        rs = [r for r in results if r["coh"] == coh]
        n = len(rs)
        choices = np.array([r["choice"] for r in rs])
        rts = np.array([r["rt_ms"] for r in rs if r["rt_ms"] is not None])
        frac1 = float(np.mean(choices == 1))
        correct = frac1 if coh > 0 else None  # positive coherence -> pool 1
        win_peak = []
        for r in rs:
            if r["choice"] == 1:
                win_peak.append(r["peak1"])
            elif r["choice"] == 2:
                win_peak.append(r["peak2"])
        row = dict(
            coh=coh, n=n,
            frac_pool1=frac1,
            correct=correct,
            noch=float(np.mean(choices == 0)),
            med_rt_ms=None if len(rts) == 0 else float(np.median(rts)),
            n_rt=len(rts),
            win_peak_hz=float(np.mean(win_peak)) if win_peak else None,
            spont1=float(np.mean([r["spont1"] for r in rs])),
            spont2=float(np.mean([r["spont2"] for r in rs])),
        )
        summary.append(row)
        print(f"coh={coh:5.1f}%  pool1={frac1:.2f}  no-choice={row['noch']:.2f}"
              f"  medRT={row['med_rt_ms'] and round(row['med_rt_ms'])}ms"
              f"  winPeak={row['win_peak_hz'] and round(row['win_peak_hz'],1)}Hz"
              f"  spont={row['spont1']:.1f}/{row['spont2']:.1f}Hz")

    # ---- acceptance checks (IMPLEMENTATION.md, Phase I rows) ----
    by = {s["coh"]: s for s in summary}
    checks = []
    allspont = [r["spont1"] for r in results] + [r["spont2"] for r in results]
    checks.append(("spontaneous E rates 1-3 Hz",
                   1.0 <= np.mean(allspont) <= 3.0, f"mean {np.mean(allspont):.2f} Hz"))
    checks.append(("chance at 0% coherence",
                   0.35 <= by[0.0]["frac_pool1"] <= 0.65,
                   f"pool1 frac {by[0.0]['frac_pool1']:.2f}"))
    checks.append(("psychometric monotone rise",
                   (by[3.2]["correct"] <= by[51.2]["correct"] and
                    by[51.2]["correct"] - by[3.2]["correct"] >= 0.3),
                   f"3.2%: {by[3.2]['correct']:.2f} -> 51.2%: {by[51.2]['correct']:.2f}"))
    checks.append(("high-coherence performance >= 0.9",
                   by[51.2]["correct"] >= 0.9, f"{by[51.2]['correct']:.2f}"))
    hi_rts = [r["rt_ms"] for r in results
              if r["coh"] == 51.2 and r["rt_ms"] is not None]
    lo_rts = [r["rt_ms"] for r in results
              if r["coh"] == 3.2 and r["rt_ms"] is not None]
    checks.append(("RT decreases with coherence",
                   np.median(hi_rts) < np.median(lo_rts),
                   f"3.2%: {np.median(lo_rts):.0f} ms vs 51.2%: {np.median(hi_rts):.0f} ms"))
    checks.append(("RT range plausible (0.3-1.2 s)",
                   300 <= np.median(hi_rts) and np.median(lo_rts) <= 1200,
                   f"medians {np.median(hi_rts):.0f}-{np.median(lo_rts):.0f} ms"))
    wp = [s["win_peak_hz"] for s in summary if s["coh"] > 0 and s["win_peak_hz"]]
    checks.append(("winner peak 25-50 Hz",
                   25 <= np.mean(wp) <= 50, f"mean {np.mean(wp):.1f} Hz"))

    print("\n=== Phase I acceptance ===")
    allpass = True
    for name, ok, info in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}  ({info})")
        allpass = allpass and ok
    print(f"GATE I: {'PASSED' if allpass else 'FAILED'}")

    with open("results/exp1_results.json", "w") as f:
        json.dump(dict(summary=summary, trials=results,
                       wall_s=wall, checks=[(n, bool(o), i) for n, o, i in checks]),
                  f, indent=1)
    print("saved results/exp1_results.json")

    # ---- figure ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(8, 3))
    cohs_p = [s["coh"] for s in summary if s["coh"] > 0]
    corr = [s["correct"] for s in summary if s["coh"] > 0]
    axs[0].plot(cohs_p, corr, "o-")
    axs[0].axhline(0.5, ls="--", color="gray", lw=0.8)
    axs[0].set(xlabel="coherence (%)", ylabel="fraction correct",
               title="psychometric", ylim=(0, 1.05))
    mrt = [s["med_rt_ms"] for s in summary]
    axs[1].plot(COHS, mrt, "o-", color="darkred")
    axs[1].set(xlabel="coherence (%)", ylabel="median RT (ms)",
               title="chronometric")
    for ax in axs:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig("results/exp1_validation.png", dpi=150)
    print("saved results/exp1_validation.png")


if __name__ == "__main__":
    main()
