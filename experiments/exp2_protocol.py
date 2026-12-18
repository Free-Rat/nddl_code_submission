"""Phase II — paper-1 task protocol + stimulus-strength calibration.

Switches to the unilateral stimulus (Poisson drive to pool E1 only, E2
unstimulated — the detection-style structure of paper-1's fig-3EF sweep),
with paper-1's trial timing (2.0 s warm-up / 1.5 s stimulus / 1.5 s
post-stimulus decision window; stimulus constant, sigma = 0 — the paper's stimulus is a
constant current; trial variability comes from the network's own Poisson
background).

Structural property discovered in the first pass: E2-wins are absent —
the unstimulated pool never crosses 15 Hz within the 5 s trial (spontaneous ~2.3
Hz), and winner-take-all suppression keeps it down once E1 ramps. The
behavioral channels are therefore hit vs no-choice — which matches
paper-1's own d-prime convention (FA = no-choice), so comparability is
intact. The acceptance checks below use those channels.

Second pass: finer grid in the transition zone (first pass: 0% hits at
15 Hz -> 88% at 30 Hz, sharp transition near ~22-28 Hz), aiming for the
intermediate band (hits 0.6-0.8, no-choice 0.05-0.4) with room for the U
to express in both directions when the arousal layer arrives.
"""
import json
import multiprocessing as mp
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

MUS = [0.0, 18.0, 20.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0, 28.0]
NTRIALS = 24
BASE_SEED = 20000
HIT_BAND = (0.6, 0.8)
NOCH_BAND = (0.05, 0.4)


def run_trial(task):
    mu_hz, seed = task
    try:
        import brian2 as b2
        b2.start_scope()
        import params as P
        from model import build_network
        from protocol import trial_readout

        P.runtime_config()
        cfg = P.host_config(
            seed=seed, stim="unilateral", mu0=mu_hz * b2.Hz, sigma=0 * b2.Hz,
            stim_on=2000 * b2.ms, stim_off=3500 * b2.ms, runtime=5000 * b2.ms,
            record_spikes=False,
        )
        m = build_network(cfg)
        m.net.run(cfg.runtime)
        choice, rt = trial_readout(m.R1, m.R2, cfg.stim_on)
        r1 = m.R1.smooth_rate(window="flat", width=100 * b2.ms)
        t = m.R1.t
        pre = (t >= 200 * b2.ms) & (t < cfg.stim_on)
        return dict(
            mu=mu_hz, seed=seed, choice=choice,
            rt_ms=None if rt is None else float(rt / b2.ms),
            spont1=float(np.mean(r1[pre]) / b2.Hz),
        )
    except Exception as e:  # return the error instead of dying in pickling
        return dict(mu=mu_hz, seed=seed, error=f"{type(e).__name__}: {e}")


def main():
    t0 = time.time()
    tasks = [(mu, BASE_SEED + 1000 * mi + i)
             for mi, mu in enumerate(MUS) for i in range(NTRIALS)]
    nproc = min(8, os.cpu_count() or 1)
    with mp.get_context("fork").Pool(nproc) as pool:
        results = pool.map(run_trial, tasks)
    wall = time.time() - t0
    print(f"ran {len(results)} trials on {nproc} processes in {wall/60:.1f} min")

    errs = [r for r in results if "error" in r]
    if errs:
        print(f"{len(errs)}/{len(results)} trials FAILED; first error:")
        print(" ", errs[0]["error"])
        sys.exit(1)

    summary = []
    for mu in MUS:
        rs = [r for r in results if r["mu"] == mu]
        n = len(rs)
        ch = np.array([r["choice"] for r in rs])
        rts = np.array([r["rt_ms"] for r in rs
                        if r["choice"] == 1 and r["rt_ms"] is not None])
        row = dict(
            mu=mu, n=n,
            hit=float(np.mean(ch == 1)),
            e2win=float(np.mean(ch == 2)),
            noch=float(np.mean(ch == 0)),
            med_rt_ms=None if len(rts) == 0 else float(np.median(rts)),
        )
        summary.append(row)
        print(f"mu={mu:5.1f} Hz  hit={row['hit']:.2f}  E2win={row['e2win']:.2f}"
              f"  no-choice={row['noch']:.2f}  medRT(hit)="
              f"{row['med_rt_ms'] and round(row['med_rt_ms'])}ms")

    # ---- calibration recommendation ----
    in_band = [s for s in summary
               if HIT_BAND[0] <= s["hit"] <= HIT_BAND[1]
               and NOCH_BAND[0] <= s["noch"] <= NOCH_BAND[1]]
    catch = [s for s in summary if s["mu"] == 0.0][0]
    top = max(s["mu"] for s in summary)
    if in_band:
        best = min(in_band, key=lambda s: abs(s["hit"] - 0.7))
        rec = best["mu"]
        print(f"\ncalibration: mu = {rec} Hz is in the intermediate band "
              f"(hit {best['hit']:.2f}, no-choice {best['noch']:.2f})")
        gate = True
    else:
        rec = None
        print("\ncalibration: NO mu landed in the intermediate band — "
              "inspect the curve; a finer grid may be needed")
        gate = False

    # ---- Gate II checks (channels: hit vs no-choice; see module docstring) ----
    checks = [
        ("catch trials: spontaneous does not cross (no-choice >= 0.9)",
         catch["noch"] >= 0.9,
         f"no-choice {catch['noch']:.2f}, symmetric degenerate "
         f"(hit {catch['hit']:.2f} = E2win {catch['e2win']:.2f})"),
        ("above-threshold stimulus: predominant E1 wins",
         [s for s in summary if s["mu"] == top][0]["hit"] >= 0.85,
         f"hit at mu={top}: "
         f"{[s for s in summary if s['mu'] == top][0]['hit']:.2f}"),
        ("intermediate mu with hit/no-choice variability",
         bool(in_band),
         f"{len(in_band)} mu value(s) in band {HIT_BAND}x{NOCH_BAND}"),
    ]
    print("\n=== Phase II acceptance ===")
    allpass = gate
    for name, ok, info in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}  ({info})")
        allpass = allpass and ok
    print(f"GATE II: {'PASSED' if allpass else 'FAILED'}"
          f"{' — recommended stimulus mu = ' + str(rec) + ' Hz' if rec else ''}")

    os.makedirs("results", exist_ok=True)
    with open("results/exp2_results.json", "w") as f:
        json.dump(dict(summary=summary, trials=results, wall_s=wall,
                       recommended_mu_hz=rec,
                       checks=[(n, bool(o), i) for n, o, i in checks]), f,
                  indent=1)
    print("saved results/exp2_results.json")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.5, 3))
    ax.plot([s["mu"] for s in summary], [s["hit"] for s in summary], "o-",
            label="hit (E1 wins)")
    ax.plot([s["mu"] for s in summary], [s["e2win"] for s in summary], "s--",
            color="purple", label="E2 wins")
    ax.plot([s["mu"] for s in summary], [s["noch"] for s in summary], "^:",
            color="gray", label="no choice")
    ax.axhspan(*HIT_BAND, color="green", alpha=0.1)
    if rec is not None:
        ax.axvline(rec, color="green", ls="--", lw=1)
    ax.set(xlabel="stimulus rate mu (Hz, per neuron)", ylabel="fraction",
           title="unilateral protocol: calibration curve")
    ax.legend(frameon=False, fontsize=7)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig("results/exp2_calibration.png", dpi=150)
    print("saved results/exp2_calibration.png")


if __name__ == "__main__":
    main()
