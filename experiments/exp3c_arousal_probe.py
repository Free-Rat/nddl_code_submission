"""Phase IIIc — arousal probe of the full model at the locked protocol.

At a=0 the layer's tonic SST inhibition floors performance (exp3b: 0 hits).
This probe asks: where does rising arousal (VIP suppressing SST ->
disinhibition) restore performance, and what do the layer's rates do?

Runs the full model (sfa + std ON by default) across an arousal grid and
writes per-trial rows + a summary. Designed for the PRELIM_RUN:

    # smoke (2 min)
    python3 experiments/exp3c_arousal_probe.py --ntrials 8 --tag smoke

    # main (10-15 min)
    python3 experiments/exp3c_arousal_probe.py --ntrials 60 --tag n60

    # bounded kappa_V arm (PARAMETERS.md §7/§12: total cholinergic proxy at a=5)
    python3 experiments/exp3c_arousal_probe.py --ntrials 60 --kappa-v-scale 0.28 --tag bounded
    # fast-only kappa_V arm (~12 pA at a=5)
    python3 experiments/exp3c_arousal_probe.py --ntrials 60 --kappa-v-scale 0.12 --tag fast

Outputs: results/exp3c_<tag>_results.json (summary + per-trial rows),
         results/exp3c_<tag>_trials.csv
"""
import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

BASE_SEED = 60000


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ntrials", type=int, default=8,
                    help="trials per arousal level (default 8; PRELIM main = 60)")
    ap.add_argument("--arousals", type=str, default="0,1,2,3,4,5",
                    help="comma-separated arousal levels")
    ap.add_argument("--kappa-scale", type=float, default=1.0,
                    help="global multiplier on BOTH kappa_V and kappa_S "
                         "(1.0 = as-built). A sensitivity sweep, not a clean "
                         "bounded-kappa_V arm.")
    ap.add_argument("--kappa-v-scale", type=float, default=1.0,
                    help="multiplier on kappa_V only (0.28 => 28 pA total proxy "
                         "at a=5; 0.12 => fast-only ~12 pA). Multiplied by "
                         "--kappa-scale if both are given.")
    ap.add_argument("--kappa-s-scale", type=float, default=1.0,
                    help="multiplier on kappa_S only (1.0 = as-built assumed gain). "
                         "Multiplied by --kappa-scale if both are given.")
    ap.add_argument("--mu", type=float, default=0.0,
                    help="stimulus Poisson rate (Hz). 0 = protocol default (28 Hz, "
                         "bare-host calibration). Use 85 for the layer-present "
                         "recalibration (PRELIM_RUN: baseline hit ~0.25, rising arm).")
    ap.add_argument("--g-se-scale", type=float, default=1.0,
                    help="multiplier on SST->E unitary conductance (1.0 = measured; "
                         "0.5 = 2x convergence-uncertainty contingency)")
    ap.add_argument("--g-vs-scale", type=float, default=1.0,
                    help="multiplier on VIP->SST unitary conductance (1.0 = measured)")
    ap.add_argument("--tag", type=str, default="",
                    help="output tag: results/exp3c_<tag>_results.json")
    ap.add_argument("--no-sfa", action="store_true",
                    help="disable the VIP AHP (arm B configuration)")
    ap.add_argument("--no-std", action="store_true",
                    help="disable VIP->SST depression (arm A configuration)")
    ap.add_argument("--nproc", type=int, default=0,
                    help="worker processes (0 = min(8, cpu_count))")
    return ap.parse_args(argv)


def run_trial(task):
    (a, seed, kappa_v_scale, kappa_s_scale, sfa_on, std_on, mu_hz,
     g_se_scale, g_vs_scale) = task
    try:
        import brian2 as b2
        b2.start_scope()
        import params as P
        from model import build_network
        from protocol import trial_readout

        P.runtime_config()
        prot = P.protocol_params()
        mu = (mu_hz * b2.Hz) if mu_hz else prot.mu_stim
        cfg = P.host_config(
            seed=seed, stim="unilateral", mu0=mu, sigma=prot.sigma,
            stim_on=prot.stim_on, stim_off=prot.stim_off,
            runtime=prot.runtime,
            with_layer=True, sfa_on=sfa_on, std_on=std_on,
            arousal=a,
            kappa_v=P.KAPPA_V_AS_BUILT * kappa_v_scale,
            kappa_s=P.KAPPA_S_AS_BUILT * kappa_s_scale,
            g_se_scale=g_se_scale, g_vs_scale=g_vs_scale,
            record_spikes=False,
        )
        m = build_network(cfg)
        m.net.run(cfg.runtime)
        choice, rt = trial_readout(m.R1, m.R2, cfg.stim_on)

        r1 = m.R1.smooth_rate(window="flat", width=100 * b2.ms)
        r2 = m.R2.smooth_rate(window="flat", width=100 * b2.ms)
        rv = m.RV.smooth_rate(window="flat", width=100 * b2.ms)
        rs = m.RS.smooth_rate(window="flat", width=100 * b2.ms)
        t = m.RV.t
        pre = (t >= 200 * b2.ms) & (t < cfg.stim_on)
        stim = (t >= cfg.stim_on) & (t <= cfg.stim_off)

        def mean_rate(r, mask):
            return float(np.mean(r[mask]) / b2.Hz)

        return dict(
            a=a, seed=seed, choice=choice,
            rt_ms=None if rt is None else float(rt / b2.ms),
            e1_stim=mean_rate(r1, stim), e2_stim=mean_rate(r2, stim),
            vip_stim=mean_rate(rv, stim), sst_stim=mean_rate(rs, stim),
            vip_pre=mean_rate(rv, pre), sst_pre=mean_rate(rs, pre),
            kappa_v_pA=float(cfg.kappa_v / b2.pA),
            kappa_s_pA=float(cfg.kappa_s / b2.pA),
            mu_hz=float(cfg.mu0 / b2.Hz),
            g_se_scale=g_se_scale,
            n_spikes_E=int(m.SME_all.num_spikes),
        )
    except Exception as e:  # return the error as data (pickling-safe)
        return dict(a=a, seed=seed, error=f"{type(e).__name__}: {e}")


def summarize(results, arousals):
    summary = []
    for a in arousals:
        rs = [r for r in results if r["a"] == a]
        ch = np.array([r["choice"] for r in rs])
        hit = float(np.mean(ch == 1))
        noch = float(np.mean(ch == 0))
        n = len(rs)

        def ms(key):
            v = np.array([r[key] for r in rs], dtype=float)
            return float(v.mean()), float(v.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0

        vip_m, vip_e = ms("vip_stim")
        sst_m, sst_e = ms("sst_stim")
        e1_m, e1_e = ms("e1_stim")
        vpre_m, _ = ms("vip_pre")
        spre_m, _ = ms("sst_pre")
        rts = [r["rt_ms"] for r in rs if r["choice"] == 1 and r["rt_ms"] is not None]
        summary.append(dict(
            a=a, n=n, hit=hit, no_choice=noch,
            hit_sem=float(np.sqrt(hit * (1 - hit) / n)) if n else 0.0,
            e1_stim=e1_m, e1_stim_sem=e1_e,
            vip_stim=vip_m, vip_stim_sem=vip_e,
            sst_stim=sst_m, sst_stim_sem=sst_e,
            vip_pre=vpre_m, sst_pre=spre_m,
            med_rt_ms=float(np.median(rts)) if rts else None,
            n_hits=len(rts),
        ))
    return summary


def main(argv=None):
    args = parse_args(argv)
    arousals = [float(x) for x in args.arousals.split(",") if x.strip()]
    sfa_on, std_on = not args.no_sfa, not args.no_std
    tag = args.tag or ("smoke" if args.ntrials <= 8 else f"n{args.ntrials}")

    t0 = time.time()
    kappa_v_scale = args.kappa_scale * args.kappa_v_scale
    kappa_s_scale = args.kappa_scale * args.kappa_s_scale
    tasks = []
    for ai, a in enumerate(arousals):
        for i in range(args.ntrials):
            tasks.append((a, BASE_SEED + ai * 1000 + i, kappa_v_scale,
                          kappa_s_scale, sfa_on, std_on, args.mu,
                          args.g_se_scale, args.g_vs_scale))
    nproc = args.nproc or min(8, os.cpu_count() or 1)
    with mp.get_context("fork").Pool(nproc) as pool:
        results = pool.map(run_trial, tasks)
    wall = time.time() - t0
    print(f"ran {len(results)} trials on {nproc} processes in {wall/60:.1f} min "
          f"({wall/max(len(results),1):.1f} s/trial serial-equivalent)")

    errs = [r for r in results if "error" in r]
    if errs:
        print(f"{len(errs)}/{len(results)} trials FAILED; first error:")
        print(" ", errs[0]["error"])
        sys.exit(1)

    summary = summarize(results, arousals)
    mu_used = results[0].get("mu_hz", "?") if results else "?"
    print(f"\nfull model (sfa={'ON' if sfa_on else 'OFF'}, "
          f"std={'ON' if std_on else 'OFF'}), kappa_v_scale={kappa_v_scale:.3g}, "
          f"kappa_s_scale={kappa_s_scale:.3g}, "
          f"mu={mu_used} Hz, g_se_scale={args.g_se_scale}, "
          f"g_vs_scale={args.g_vs_scale}")
    print(f"{'a':>4} {'n':>3} {'hit':>6} {'noch':>6} {'VIPpre':>7} "
          f"{'VIPstim':>8} {'SSTpre':>7} {'SSTstim':>8} {'E1stim':>7} "
          f"{'medRT':>7}")
    for s in summary:
        rt = f"{s['med_rt_ms']:.0f}" if s["med_rt_ms"] is not None else "-"
        print(f"{s['a']:4.1f} {s['n']:3d} {s['hit']:6.2f} {s['no_choice']:6.2f} "
              f"{s['vip_pre']:7.2f} {s['vip_stim']:8.2f} "
              f"{s['sst_pre']:7.2f} {s['sst_stim']:8.2f} "
              f"{s['e1_stim']:7.2f} {rt:>7}")

    os.makedirs("results", exist_ok=True)
    jpath = f"results/exp3c_{tag}_results.json"
    with open(jpath, "w") as f:
        json.dump(dict(summary=summary, trials=results,
                       config=dict(ntrials=args.ntrials, arousals=arousals,
                                   kappa_scale=args.kappa_scale,
                                   kappa_v_scale=kappa_v_scale,
                                   kappa_s_scale=kappa_s_scale,
                                   mu_hz=mu_used,
                                   g_se_scale=args.g_se_scale,
                                   g_vs_scale=args.g_vs_scale,
                                   sfa_on=sfa_on, std_on=std_on,
                                   wall_s=wall)), f, indent=1)

    keys = ["a", "seed", "choice", "rt_ms", "e1_stim", "e2_stim",
            "vip_stim", "sst_stim", "vip_pre", "sst_pre",
            "kappa_v_pA", "kappa_s_pA", "mu_hz", "g_se_scale", "n_spikes_E"]
    cpath = f"results/exp3c_{tag}_trials.csv"
    with open(cpath, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(results)

    print(f"\nsaved {jpath}\nsaved {cpath}")
    return summary


if __name__ == "__main__":
    main()
