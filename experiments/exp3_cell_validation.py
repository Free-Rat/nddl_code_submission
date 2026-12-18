"""Phase IIIa — cell-level validation of the isolated VIP and SST
populations against the measured anchors (PARAMETERS.md
Sources 1 and 4), plus background-rate calibration for the spontaneous
anchors.

Anchors (mean ± SEM, measured):
  VIP (ref 55, n=60): rheobase 29.92 ± 2.62 pA; at 2x rheobase (~60 pA):
    initial ~19 Hz (peak ISI 52 ms), steady ~27 Hz (ss ISI 37.6 ms);
    SFA% = (F_init - F_ss)/F_init = 2.6 ± 14.5% population.
  SST (Xu 2013 L2/3 Martinotti, n=24): rheobase 59 ± 7 pA;
    Fss/Finit = 0.40 ± 0.02 at maximal current.
  Spontaneous (in vivo): VIP < 2 Hz; SST 2.2 ± 0.8 Hz (Li 2015).

Honest notes: a passive LIF with measured parameters cannot reproduce a
rheobase below its DC threshold current (VIP: gL*(Vth-VL) ~ 41 pA vs
measured 29.92 — real cells have subthreshold active conductances). The
rheobase offset is a documented LIF limitation; the mechanism-relevant
anchors are the rates and the AHP, which we measure directly. The AHP
conductance conversion is ambiguous (see params.py note) — we sweep the
band and select by the rate anchors.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import brian2 as b2

import params as P
P.runtime_config()  # numpy codegen (no compiler on this machine)
from model import make_vip_group, make_sst_group


def fi_curve(make_group, currents, dg_values, n_cells=60, T=600 * b2.ms):
    """Isolated-population f-I: for each (dg, I), fresh group, constant
    current, run T, return per-cell metrics. Returns dict keyed (dg, I)."""
    out = {}
    for dg in dg_values:
        for I in currents:
            b2.start_scope()
            b2.seed(3)
            g = make_group(n_cells=n_cells, dg=dg * b2.nS)
            g.I_input = I
            sm = b2.SpikeMonitor(g)
            stm = b2.StateMonitor(g, "V", record=5, dt=0.1 * b2.ms)
            b2.Network(g, sm, stm).run(T)
            init_f, ss_f, ahps = [], [], []
            for i in range(n_cells):
                tr = sorted(sm.spike_trains()[i] / b2.ms)
                if len(tr) >= 3:
                    isi = np.diff(tr)
                    init_f.append(1000.0 / isi[0])
                    ss_f.append(1000.0 / isi[-1])
            # AHP depth: pre-spike baseline vs trough after first spike
            v = np.array(stm.V[0] / b2.mV)
            t = np.array(stm.t / b2.ms)
            tr0 = sorted(sm.spike_trains()[0] / b2.ms)
            ahp = None
            if len(tr0) >= 1:
                base = np.mean(v[(t > 50) & (t < 90)])
                w = (t > tr0[0]) & (t < tr0[0] + 100)
                if w.any():
                    ahp = float(base - v[w].min())
            out[(dg, round(float(I / b2.pA)))] = dict(
                n_spiking=int(sum(len(s) >= 1 for s in sm.spike_trains().values())),
                f_init=float(np.mean(init_f)) if init_f else None,
                f_ss=float(np.mean(ss_f)) if ss_f else None,
                ahp_depth_mV=ahp,
            )
    return out


def main():
    results = {}

    # ---- VIP: rheobase grid, then anchor sweep at I = 60 pA ----
    dg_band_v = [1.3, 2.2, 3.1]
    print("=== VIP isolated f-I ===")
    rheo_v = {}
    for I_pA in range(0, 130, 10):
        b2.start_scope()
        b2.seed(3)
        g = make_vip_group(n_cells=60, dg=2.2 * b2.nS)
        g.I_input = I_pA * b2.pA
        sm = b2.SpikeMonitor(g)
        b2.Network(g, sm).run(500 * b2.ms)
        n_spk = sum(len(s) >= 1 for s in sm.spike_trains().values())
        rheo_v[I_pA] = n_spk
        if I_pA % 20 == 0:
            print(f"  I={I_pA:3d} pA -> {n_spk}/60 cells spike")
    rb_v = next(i for i in range(0, 130, 10) if rheo_v[i] > 0)
    print(f"  model rheobase = {rb_v} pA  (measured 29.92 +/- 2.62; "
          f"LIF DC threshold ~41 pA — documented limitation)")
    results["vip_rheobase_model_pA"] = rb_v

    I2x_v = 2 * rb_v
    vres = fi_curve(lambda n_cells, dg: make_vip_group(n_cells=n_cells,
                                                       sfa_on=True, dg=dg),
                    [I2x_v * b2.pA], dg_band_v)
    print(f"\n  dg sweep at I=2x rheobase = {I2x_v} pA "
          "(protocol-matched; anchors: F_init ~19 Hz, F_ss ~27 Hz):")
    best_v, best_err = None, 1e9
    for dg in dg_band_v:
        r = vres[(dg, I2x_v)]
        sfa = ((r["f_init"] - r["f_ss"]) / r["f_init"]
               if r["f_init"] else None)
        err = (abs(r["f_init"] - 19) + abs(r["f_ss"] - 27)
               if r["f_init"] else 1e9)
        if err < best_err:
            best_v, best_err = dg, err
        print(f"    dg={dg:.1f} nS: F_init={r['f_init'] and round(r['f_init'],1)}"
              f"  F_ss={r['f_ss'] and round(r['f_ss'],1)}"
              f"  SFA%={sfa and round(100*sfa,1)}"
              f"  AHP depth={r['ahp_depth_mV'] and round(r['ahp_depth_mV'],1)} mV")
    print(f"  -> recommended dg_AHP(VIP) = {best_v} nS")
    results["vip_dg_sweep"] = {f"{k[0]}": v for k, v in vres.items()}
    results["vip_dg_recommended_nS"] = best_v

    # ---- SST: rheobase, then anchor sweep at 2x and 4x ----
    print("\n=== SST isolated f-I ===")
    rheo_s = {}
    for I_pA in range(0, 170, 10):
        b2.start_scope()
        b2.seed(3)
        g = make_sst_group(n_cells=60, dg=3.7 * b2.nS)
        g.I_input = I_pA * b2.pA
        sm = b2.SpikeMonitor(g)
        b2.Network(g, sm).run(500 * b2.ms)
        rheo_s[I_pA] = sum(len(s) >= 1 for s in sm.spike_trains().values())
    rb_s = next(i for i in range(0, 170, 10) if rheo_s[i] > 0)
    print(f"  model rheobase = {rb_s} pA  (measured 59 +/- 7)")
    results["sst_rheobase_model_pA"] = rb_s

    dg_band_s = [2.3, 3.7, 5.2]
    I2x_s, I4x_s = 2 * rb_s, 4 * rb_s
    sres = fi_curve(lambda n_cells, dg: make_sst_group(n_cells=n_cells,
                                                       dg=dg),
                    [I2x_s * b2.pA, I4x_s * b2.pA], dg_band_s)
    print("  dg sweep (anchor: Fss/Finit ~ 0.40 at high current):")
    best_s, best_err = None, 1e9
    for dg in dg_band_s:
        r = sres[(dg, I4x_s)]
        ratio = r["f_ss"] / r["f_init"] if r["f_init"] else None
        err = abs(ratio - 0.40) if ratio else 1e9
        if err < best_err:
            best_s, best_err = dg, err
        r2 = sres[(dg, I2x_s)]
        print(f"    dg={dg:.1f} nS: @{I4x_s}pA F_init={r['f_init'] and round(r['f_init'])}"
              f" F_ss={r['f_ss'] and round(r['f_ss'])} ratio={ratio and round(ratio,2)}"
              f" | @{I2x_s}pA F_init={r2['f_init'] and round(r2['f_init'],1)}"
              f" F_ss={r2['f_ss'] and round(r2['f_ss'],1)}"
              f" AHP={r2['ahp_depth_mV'] and round(r2['ahp_depth_mV'],1)} mV")
    print(f"  -> recommended dg_AHP(SST) = {best_s} nS")
    results["sst_dg_sweep"] = {f"{k[0]}_{k[1]}": v for k, v in sres.items()}
    results["sst_dg_recommended_nS"] = best_s

    # ---- background calibration (spontaneous anchors) ----
    print("\n=== background calibration (a=0, no arousal) ===")
    bg_w = 2.0 * b2.nS

    def spont(group, rate, T=3 * b2.second):
        b2.start_scope()
        b2.seed(7)
        g = group
        pin = b2.PoissonInput(g, "s_bg", 100, rate, bg_w)
        sm = b2.SpikeMonitor(g)
        b2.Network(g, pin, sm).run(T)
        return float(sm.num_spikes / len(g) / (3 * b2.second / b2.Hz))

    print("  VIP (anchor < 2 Hz):")
    for r in [0.1, 0.3, 1.0, 3.0, 10.0]:
        b2.start_scope()
        g = make_vip_group(sfa_on=True, dg=best_v * b2.nS)
        print(f"    r_bg={r:5.1f} Hz -> spont {spont(g, r*b2.Hz):.2f} Hz")
    print("  SST (anchor 2.2 +/- 0.8 Hz):")
    for r in [0.1, 0.3, 1.0, 3.0, 10.0]:
        b2.start_scope()
        g = make_sst_group(dg=best_s * b2.nS)
        print(f"    r_bg={r:5.1f} Hz -> spont {spont(g, r*b2.Hz):.2f} Hz")

    os.makedirs("results", exist_ok=True)
    with open("results/exp3_results.json", "w") as f:
        json.dump(results, f, indent=1, default=str)
    print("\nsaved results/exp3_results.json")


if __name__ == "__main__":
    main()
