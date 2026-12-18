"""Calibrate constant tonic currents for the labelled E19 paper-baseline control.

This script is for the explicitly labelled control that shifts the in-network
a=0 VIP/SST firing rates toward paper-1's hand-set operating point
(VIP ~19-20 Hz, SST ~8-9 Hz). It is NOT a measured physiological drive and
must not enter the main-model parameterization.

It builds only the VIP/SST layer (the host does not project back in this
model), bisects the constant VIP current to hit a target VIP rate, then
bisects the constant SST current to hit a target SST rate, because VIP
inhibition acts on SST but SST does not feed back to VIP in this model.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import brian2 as b2

import params as P
from model import make_vip_group, make_sst_group


def layer_rates(tonic_vip_pa, tonic_sst_pa, arousal=0.0, seed=90000,
                kv_scale=0.6, ks_scale=2.0, g_vs_ns=2.3, g_se_scale=0.30,
                r_bg_s_hz=6.124, r_bg_v_hz=0.75, dg_ahp_vip_ns=1.3,
                tau_rec_ms=100.0):
    import logging
    logging.getLogger("brian2").setLevel(logging.ERROR)
    b2.start_scope()
    b2.seed(seed)
    b2.defaultclock.dt = 0.1 * b2.ms
    lpar = P.layer_params()
    popVIP = make_vip_group(sfa_on=True, dg=dg_ahp_vip_ns * b2.nS,
                            name="popVIP_cal")
    popSST = make_sst_group(name="popSST_cal")
    popVIP.I_input = (P.KAPPA_V_AS_BUILT * kv_scale * arousal
                      + tonic_vip_pa * b2.pA)
    popSST.I_input = (P.KAPPA_S_AS_BUILT * ks_scale * arousal
                      + tonic_sst_pa * b2.pA)
    # VIP->SST synapse (same TM-STD as the model)
    C_VS = b2.Synapses(
        popVIP, popSST,
        model="""w : siemens (constant)
                 u : 1 (constant)
                 tau_rec : second (constant)
                 dd/dt = (1 - d) / tau_rec : 1 (clock-driven)""",
        on_pre="s_GABA_post += w * d\n d -= u * d",
        delay=0.5 * b2.ms, method="euler", name="C_VS_cal")
    C_VS.connect(p=lpar.p_con_vs)
    C_VS.w = (1.5 * b2.nS) * (g_vs_ns / 1.5)
    C_VS.u = lpar.u_std
    C_VS.tau_rec = tau_rec_ms * b2.ms
    C_VS.d = 1.0
    # SST->E is NOT included in this layer-only calibration (no E population);
    # it does not feed back to VIP or SST in the model.
    bgV = b2.PoissonInput(popVIP, "s_bg", 100, r_bg_v_hz * b2.Hz, 2.0 * b2.nS)
    bgS = b2.PoissonInput(popSST, "s_bg", 100, r_bg_s_hz * b2.Hz, 2.0 * b2.nS)
    RV = b2.PopulationRateMonitor(popVIP, name="RV_cal")
    RS = b2.PopulationRateMonitor(popSST, name="RS_cal")
    net = b2.Network(popVIP, popSST, C_VS, bgV, bgS, RV, RS)
    net.run(5000 * b2.ms)

    def window_mean(mon):
        r = np.asarray(mon.smooth_rate(window="flat", width=100 * b2.ms)
                       / b2.Hz)
        t = np.asarray(mon.t / b2.ms)
        mask = (t >= 2000) & (t <= 3500)   # same window as exp4 output
        return float(np.mean(r[mask]))

    return window_mean(RV), window_mean(RS)


def mean_rates(tonic_vip_pa, tonic_sst_pa, seeds, **kw):
    vals = [layer_rates(tonic_vip_pa, tonic_sst_pa, seed=s, **kw)
            for s in seeds]
    return float(np.mean([v[0] for v in vals])), float(np.mean([v[1] for v in vals]))


def bisect(fn, target, lo, hi, iters=10):
    for i in range(iters):
        mid = 0.5 * (lo + hi)
        v = fn(mid)
        print(f"    trial {mid:.2f} pA -> {v:.2f} Hz (target {target:.2f})",
              flush=True)
        if v < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-vip-hz", type=float, default=19.5)
    ap.add_argument("--target-sst-hz", type=float, default=8.5)
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--seeds", type=str, default="90000,90001,90002")
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(",")]
    P.runtime_config()
    print(f"seeds={seeds}", flush=True)
    # VIP has no SST feedback; calibrate VIP first with SST tonic = 0.
    print("Calibrating tonic VIP current...", flush=True)
    tv = bisect(lambda x: mean_rates(x, 0.0, seeds)[0],
                args.target_vip_hz, 0.0, 400.0, args.iters)
    # Check VIP target; then calibrate SST tonic with VIP fixed.
    v_rate, _ = mean_rates(tv, 0.0, seeds)
    print(f"VIP tonic = {tv:.3f} pA -> VIP {v_rate:.2f} Hz", flush=True)
    print("Calibrating tonic SST current...", flush=True)
    ts = bisect(lambda x: mean_rates(tv, x, seeds)[1],
                args.target_sst_hz, 0.0, 1000.0, args.iters)
    v_rate, s_rate = mean_rates(tv, ts, seeds)
    print(f"RESULT tonic_vip={tv:.3f} pA tonic_sst={ts:.3f} pA "
          f"-> VIP {v_rate:.2f} Hz, SST {s_rate:.2f} Hz", flush=True)


if __name__ == "__main__":
    main()
