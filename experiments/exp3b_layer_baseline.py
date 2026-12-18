"""Phase IIIb — Gate III row 3: the full model (host + VIP/SST layer) at
baseline arousal (a=0) still performs the task; quantify the tonic-SST
shift vs the bare host (by design — paper-1's SST is always present).

Configuration: the likely-real-biology arm (sfa_on=True, std_on=True —
both measured mechanisms present). At baseline VIP is near-silent, so the
tonic SST inhibition is the only active pathway. Bare-host reference:
mu=28 Hz -> hit 0.71 +/- 0.09, no-choice 0.29 (exp2).
"""
import json
import multiprocessing as mp
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

NTRIALS = 24
BASE_SEED = 40000


def run_trial(seed):
    try:
        import brian2 as b2
        b2.start_scope()
        import params as P
        from model import build_network
        from protocol import trial_readout

        P.runtime_config()
        prot = P.protocol_params()
        cfg = P.host_config(
            seed=seed, stim="unilateral", mu0=prot.mu_stim, sigma=prot.sigma,
            stim_on=prot.stim_on, stim_off=prot.stim_off,
            runtime=prot.runtime,
            with_layer=True, sfa_on=True, std_on=True,
            arousal=0.0,
            record_spikes=False,
        )
        m = build_network(cfg)
        m.net.run(cfg.runtime)
        choice, rt = trial_readout(m.R1, m.R2, cfg.stim_on)
        r_v = m.RV.smooth_rate(window="flat", width=100 * b2.ms)
        r_s = m.RS.smooth_rate(window="flat", width=100 * b2.ms)
        t = m.RV.t
        pre = (t >= 200 * b2.ms) & (t < cfg.stim_on)
        stim = (t >= cfg.stim_on) & (t <= cfg.stim_off)
        return dict(
            seed=seed, choice=choice,
            rt_ms=None if rt is None else float(rt / b2.ms),
            vip_spont=float(np.mean(r_v[pre]) / b2.Hz),
            sst_spont=float(np.mean(r_s[pre]) / b2.Hz),
            vip_stim=float(np.mean(r_v[stim]) / b2.Hz),
            sst_stim=float(np.mean(r_s[stim]) / b2.Hz),
        )
    except Exception as e:
        return dict(seed=seed, error=f"{type(e).__name__}: {e}")


def main():
    t0 = time.time()
    nproc = min(8, os.cpu_count() or 1)
    with mp.get_context("fork").Pool(nproc) as pool:
        results = pool.map(run_trial, [BASE_SEED + i for i in range(NTRIALS)])
    print(f"ran {len(results)} trials on {nproc} processes "
          f"in {(time.time()-t0)/60:.1f} min")
    errs = [r for r in results if "error" in r]
    if errs:
        print(f"{len(errs)}/{len(results)} FAILED; first: {errs[0]['error']}")
        sys.exit(1)

    ch = np.array([r["choice"] for r in results])
    hit, noch = float(np.mean(ch == 1)), float(np.mean(ch == 0))
    vs, ss = (np.mean([r["vip_spont"] for r in results]),
              np.mean([r["sst_spont"] for r in results]))
    vst, sst = (np.mean([r["vip_stim"] for r in results]),
                np.mean([r["sst_stim"] for r in results]))
    rts = [r["rt_ms"] for r in results if r["choice"] == 1]
    print(f"\nlayer ON, a=0, mu=28 Hz, sfa+std (measured config):")
    print(f"  hit = {hit:.2f}   no-choice = {noch:.2f}   "
          f"medRT(hit) = {np.median(rts):.0f} ms" if rts else "  no hits")
    print(f"  VIP spont {vs:.2f} Hz (anchor < 2)   "
          f"SST spont {ss:.2f} Hz (anchor 2.2 +/- 0.8)")
    print(f"  VIP stim {vst:.2f} Hz   SST stim {sst:.2f} Hz")
    print(f"\n  bare-host reference: hit 0.71 +/- 0.09, no-choice 0.29")
    shift = hit - 0.71
    print(f"  tonic-SST shift (by design, reported not tuned): "
          f"hit {shift:+.2f}")
    ok = 0.25 <= hit <= 0.95
    print(f"\n=== Gate III row 3: full model performs task at baseline ===")
    print(f"[{'PASS' if ok else 'FAIL'}] hit in [0.25, 0.95] "
          f"with task structure intact ({hit:.2f})")

    os.makedirs("results", exist_ok=True)
    with open("results/exp3b_results.json", "w") as f:
        json.dump(dict(hit=hit, noch=noch, vip_spont=vs, sst_spont=ss,
                       vip_stim=vst, sst_stim=sst,
                       med_rt_ms=float(np.median(rts)) if rts else None,
                       trials=results), f, indent=1)
    print("saved results/exp3b_results.json")


if __name__ == "__main__":
    main()
