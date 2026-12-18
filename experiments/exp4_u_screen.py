"""Stage B — bounded-drive parameter screen for the arousal inverted-U.

This experiment fixes the arousal->VIP gain at the measured cholinergic
proxy (KAPPA_V_BOUNDED: 5.6 pA/unit -> 28 pA at a=5) and scans the two
parameters that control the SST balance:

  kappa_S : direct arousal -> SST gain.  This is the term that can make
            SST rise again at high arousal (the falling arm).  No measured
            value exists; the paper's alphaSST is a rate gain, not a
            current gain, so this is a declared guiderail.
  g_vs    : VIP -> SST unitary conductance.  This changes the *aggregate*
            VIP->SST strength without changing N_VIP.  CORRECTED 2026-12-14:
            the measured charge (0.69 pC at +10 mV, dV = 77 mV) gives
            0.50 nS, or 0.21 nS after the measured 8.4x rectification.  The
            old "1.1-2.3 nS" band re-divided the charge by the model's driving
            force and is 2-11x above the data (params.G_VS_DATA_*).

N_VIP / N_SST are fixed at 39 / 57.  N_VIP is anchored by Pi et al.'s
1-2% absolute VIP fraction (39/2000 = 1.95%); the plausible alternatives
(52, 78) fall outside that anchor, so the population is not varied.

What is measured per trial:
  choice, RT, VIP/SST/E1 population rates in the stimulus window, and
  the pre-stimulus rates.  The analysis script turns these into d',
  paper-convention RT, and inverted-U metrics.

Usage
-----
Smoke test (fast):
    python3 experiments/exp4_u_screen.py --ntrials 1 --arousals 0,2,5 \
        --kappa-s-values 0.75 --g-vs-values 1.533 --mu 65 --tag smoke

Multi-config calibration (one process pool, one progress bar, one total ETA):
    python3 experiments/exp4_u_screen.py \
        --mu-values 65,70,75,80 --g-se-scales 0.5,1.0 \
        --kappa-s-values 0.75 --g-vs-values 2.3 \
        --kappa-v-scales 0.28 --tau-rec-ms-values 100 \
        --ntrials 20 --arousals 0,2,4,5 --tag calib --no-zero

Single-config Stage B screen:
    python3 experiments/exp4_u_screen.py --tag stageB --mu 65

Budget: 12 combos x 8 arousals x 30 trials = 2,880 trials, ~2 h on
8 cores at the measured ~20 s/trial serial-equivalent (numpy codegen).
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

BASE_SEED = 90000
DEFAULT_AROUSALS = "0,0.5,1,1.5,2,3,4,5"
DEFAULT_KAPPA_S = "0.25,0.5,0.75,1.0"
DEFAULT_G_VS_NS = "1.1,1.5,2.3"
REFERENCE_G_VS_NS = 1.5


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", type=str, default="stageB",
                    help="output stem: results/exp4_<tag>_*")
    ap.add_argument("--mu", type=float, default=65.0,
                    help="single stimulus Poisson rate (Hz); task parameter")
    ap.add_argument("--mu-values", type=str, default=None,
                    help="comma-separated mu values; overrides --mu and runs "
                         "all combinations in one pool with one total ETA")
    ap.add_argument("--ntrials", type=int, default=30,
                    help="trials per (config, arousal) condition")
    ap.add_argument("--arousals", type=str, default=DEFAULT_AROUSALS,
                    help="comma-separated arousal levels")
    ap.add_argument("--kappa-v-scale", type=float, default=0.28,
                    help="multiplier on KAPPA_V_AS_BUILT (20 pA/unit). "
                         "0.28 -> 5.6 pA/unit -> 28 pA at a=5 (total proxy). "
                         "0.12 -> 2.4 pA/unit -> 12 pA at a=5 (fast-only).")
    ap.add_argument("--kappa-v-scales", type=str, default=None,
                    help="comma-separated kappa_V scales; overrides "
                         "--kappa-v-scale and runs all combinations")
    ap.add_argument("--kappa-s-values", type=str, default=DEFAULT_KAPPA_S,
                    help="comma-separated kappa_S scales (1.0 = 20 pA/unit)")
    ap.add_argument("--g-vs-values", type=str, default=DEFAULT_G_VS_NS,
                    help="comma-separated VIP->SST unitary conductances in nS; "
                         "converted to scales relative to the current 1.5 nS")
    ap.add_argument("--g-se-scale", type=float, default=1.0,
                    help="multiplier on SST->E unitary conductance "
                         "(1.0 measured; 0.5 declared 2x-uncertainty arm)")
    ap.add_argument("--g-se-scales", type=str, default=None,
                    help="comma-separated SST->E scales; overrides --g-se-scale")
    ap.add_argument("--g-vs-nominal-ns", type=float, default=1.5,
                    help="nominal VIP->SST conductance that --g-vs-values scale")
    ap.add_argument("--u-std", type=float, default=None,
                    help="override STD utilisation u (default 0.55, the measured "
                         "mid-band). Explicit values are declared sensitivity arms.")
    ap.add_argument("--u-std-values", type=str, default=None,
                    help="comma-separated u values; overrides --u-std")
    ap.add_argument("--tau-rec-ms", type=float, default=None,
                    help="override STD recovery time in ms (default 90, the "
                         "measured fast band). Larger values are declared "
                         "slow-STD arms, motivated by the measured slow component.")
    ap.add_argument("--tau-rec-ms-values", type=str, default=None,
                    help="comma-separated tau_rec values in ms; overrides "
                         "--tau-rec-ms")
    ap.add_argument("--tau-ahp-vip-ms-values", type=str, default=None,
                    help="comma-separated VIP AHP decay constants in ms "
                         "(default 63 ms). "
                         "The source reports a duration, so this is an "
                         "explicit model-form sensitivity.")
    ap.add_argument("--dg-ahp-vip", type=float, default=None,
                    help="override the VIP per-spike AHP increment (nS). Default "
                         "None -> 3.1 nS (the as-built value, selected by AHP "
                         "depth + initial rate). 1.3 nS is the lower edge of the "
                         "CONVENTION band [1.3, 3.1] (not measured); it gives "
                         "28.6 Hz steady at 2x MODEL rheobase (measured 26.6 Hz "
                         "at 2x measured rheobase) but loses the AHP-depth match.")
    ap.add_argument("--base-seed", type=int, default=90000,
                    help="first trial seed (seed = base + trial index, shared "
                         "across arousal levels and configs). 90000 = all runs "
                         "up to E26; use 90100+ for fresh-seed confirmations "
                         "(pilots P1 used 90000-90004).")
    ap.add_argument("--sst-target", type=str, default="selective",
                    choices=["selective", "all_E"],
                    help="SST->E targets: 'selective' = E1+E2 only (all runs "
                         "to date); 'all_E' = all E cells incl. non-selective.")
    ap.add_argument("--no-sst-input", action="store_true",
                    help="do not record the SST conductance onto E1/E2 or the "
                         "per-cell SST spikes (on by default; cheap)")
    ap.add_argument("--dg-ahp-vip-values", type=str, default=None,
                    help="comma-separated dg_AHP(VIP) values in nS; overrides "
                         "--dg-ahp-vip")
    ap.add_argument("--r-bg-s-hz", type=float, default=2.7,
                    help="SST background Poisson rate per source (Hz), 100 "
                         "sources. 2.7 -> ~2.2 Hz (Li 2015, urethane; the "
                         "current anchor). Prefer --sst-target-hz to set a "
                         "measured awake rate instead.")
    ap.add_argument("--r-bg-v-hz", type=float, default=0.75,
                    help="VIP background Poisson rate per source (Hz), 100 "
                         "sources; 0.75 -> ~1.4 Hz (a plausibility bound, not a "
                         "measurement)")
    ap.add_argument("--sst-target-hz", type=float, default=None,
                    help="if set, calibrate the SST background by bisection so "
                         "the IN-NETWORK SST rate at a=0 equals this value, "
                         "overriding --r-bg-s-hz. The literature values are "
                         "in-vivo rates: 6.3 Hz = awake L2/3 S1 (Urban-Ciecko & Barth 2016 T1), "
                         "8.9 Hz = paper-1 baseline, 1.0-1.1 Hz = the current "
                         "urethane-calibrated model.")
    ap.add_argument("--sigma-hz-values", type=str, default=None,
                    help="comma-separated stimulus-noise sigma values (Hz); "
                         "overrides --sigma-hz. Use 0 vs 4 to test the "
                         "decision-sigmoid compression directly.")
    ap.add_argument("--sigma-hz", type=float, default=0.0,
                    help="Gaussian standard deviation of the stimulus rate, "
                         "redrawn every 50 ms (Hz). 0 = constant stimulus "
                         "(the paper-1-fidelity default used so far). 4.0 = "
                         "Wang (2002)'s published value. Increasing sigma "
                         "BROADENS the decision sigmoid, i.e. a given E1 range "
                         "maps to a NARROWER hit range -- use it to compress "
                         "hit into the paper's 0.53-0.69 band.")
    ap.add_argument("--readout-window-ms", type=float, default=100.0,
                    help="decision-readout smoothing window in ms (default 100; "
                         "the paper uses an instantaneous rate)")
    ap.add_argument("--tonic-vip-pa", type=float, default=0.0,
                    help="[Asm] constant tonic current added to VIP I_input (pA). "
                         "Zero in the main model. Used for the labelled E19 "
                         "paper-baseline control; not a measured drive.")
    ap.add_argument("--tonic-sst-pa", type=float, default=0.0,
                    help="[Asm] constant tonic current added to SST I_input (pA). "
                         "Zero in the main model. Used for the labelled E19 "
                         "paper-baseline control; not a measured drive.")
    ap.add_argument("--readout-window-ms-values", type=str, default=None,
                    help="comma-separated readout windows in ms; overrides "
                         "--readout-window-ms")
    ap.add_argument("--no-zero", action="store_true",
                    help="do not add the kappa_S=0 reference condition")
    ap.add_argument("--arms", type=str, default=None,
                    help="comma-separated mechanism arms: A, B, AB, none. "
                         "A = AHP only, B = STD only, AB = both, none = neither. "
                         "Default: AB (or the legacy --no-sfa/--no-std flags).")
    ap.add_argument("--no-sfa", action="store_true",
                    help="legacy single-arm shortcut: disable VIP AHP (arm B)")
    ap.add_argument("--no-std", action="store_true",
                    help="legacy single-arm shortcut: disable VIP->SST depression (arm A)")
    ap.add_argument("--nproc", type=int, default=0,
                    help="worker processes (0 = min(8, cpu_count))")
    ap.add_argument("--no-progress", action="store_true",
                    help="disable the progress bar")
    return ap.parse_args(argv)


def _parse_values(raw, default):
    """Parse a comma-separated list, falling back to a single default."""
    if raw is None or not str(raw).strip():
        return [default]
    return [float(x) for x in str(raw).split(",") if x.strip()]


def _parse_arms(raw):
    """Map arm names to (name, sfa_on, std_on)."""
    arms = []
    for token in str(raw).split(","):
        t = token.strip().upper()
        if t in ("AB", "A+B", "BOTH"):
            arms.append(("AB", True, True))
        elif t == "A":
            arms.append(("A", True, False))
        elif t == "B":
            arms.append(("B", False, True))
        elif t in ("NONE", "N", "NONE"):
            arms.append(("none", False, False))
        elif t:
            raise ValueError(f"unknown arm {token!r}; use A, B, AB, or none")
    if not arms:
        arms = [("AB", True, True)]
    return arms


def _fmt_dur(seconds):
    seconds = int(round(max(seconds, 0)))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


class _Progress:
    """Minimal dependency-free progress bar (same style as exp3d)."""

    def __init__(self, total, stream=None, enabled=True, nproc=1):
        self.total = max(int(total), 1)
        self.n = 0
        self.nproc = max(int(nproc), 1)
        self.t0 = time.time()
        self.stream = stream if stream is not None else sys.stderr
        self.enabled = enabled
        self.isatty = bool(getattr(self.stream, "isatty", lambda: False)())
        self._last_draw = 0.0
        self._last_decile = -1

    def update(self, k=1):
        if not self.enabled:
            return
        self.n += k
        now = time.time()
        elapsed = now - self.t0
        # Account for the in-flight trials at the start of the run; in
        # steady state this converges to elapsed/n.
        done = max(self.n, min(self.nproc, self.total))
        rate = elapsed / done if done else 0.0
        eta = rate * (self.total - self.n)
        frac = self.n / self.total
        if self.isatty:
            if now - self._last_draw < 0.2 and self.n < self.total:
                return
            self._last_draw = now
            width = 28
            filled = min(width, int(round(width * frac)))
            bar = "\u2588" * filled + "\u2591" * (width - filled)
            self.stream.write(
                f"\r[{bar}] {100*frac:5.1f}%  {self.n}/{self.total}  "
                f"elapsed {_fmt_dur(elapsed)}  ETA {_fmt_dur(eta)}  "
                f"{rate:4.1f} s/trial")
            self.stream.flush()
            if self.n >= self.total:
                self.stream.write("\n")
                self.stream.flush()
        else:
            decile = int(10 * self.n / self.total)
            if decile > self._last_decile or self.n >= self.total:
                self._last_decile = decile
                self.stream.write(
                    f"progress {100*frac:5.1f}% ({self.n}/{self.total})  "
                    f"elapsed {_fmt_dur(elapsed)}  ETA {_fmt_dur(eta)}\n")
                self.stream.flush()


def calibrate_r_bg_s(target_hz, dg_ahp_vip=None, g_vs_scale=1.0,
                     seeds=(4242, 4243, 4244), iters=10, tau_rec_ms=None,
                     runtime_ms=3000, discard_ms=1000, sst_target="selective"):
    """Bisect the SST background per-source rate so that the SST population's
    **in-network** rate at a=0 equals `target_hz`.

    Audit fix (2026-12-14): the previous version averaged a single seed over
    0.5-1.0 s of a 1 s run, and calibrating to 6.3 Hz gave 6.94-7.01 Hz in the
    5 s trials.  Now: 3 seeds, 3 s runs, first 1 s discarded, the run's own
    tau_rec, and the achieved rate at the returned value is re-measured and
    printed so the run records what it actually got.

    The literature anchor (6.3-7.2 Hz awake, Urban-Ciecko & Barth 2016 T1) is an *in vivo*
    rate, i.e. it already includes the inhibition the cell receives.  So the
    calibration target must be the in-network rate, not the isolated one:
    an isolated 6.3 Hz corresponds to only ~4 Hz once VIP inhibition is
    present.

    At a=0 there is no arousal drive and (in this model) nothing projects
    from the host E cells onto VIP/SST, so the layer is stationary and a
    short run suffices.  Runs ONCE in the parent process."""
    import brian2 as b2
    import params as P
    from model import build_network

    prot = P.protocol_params()

    def rate_one(r_hz, seed):
        b2.start_scope()
        b2.seed(seed)
        b2.defaultclock.dt = 0.1 * b2.ms
        cfg = P.host_config(
            seed=seed, stim="unilateral", mu0=70 * b2.Hz,
            sigma=prot.sigma, stim_on=prot.stim_on, stim_off=prot.stim_off,
            runtime=runtime_ms * b2.ms, with_layer=True, sfa_on=True,
            std_on=True, arousal=0.0, kappa_v=P.KAPPA_V_AS_BUILT,
            kappa_s=P.KAPPA_S_AS_BUILT * 0.75, g_se_scale=1.0,
            g_vs_scale=g_vs_scale,
            tau_rec=None if tau_rec_ms is None else tau_rec_ms * b2.ms,
            dg_AHP_vip=(None if dg_ahp_vip is None else dg_ahp_vip * b2.nS),
            sst_target=sst_target, record_layer_spikes=True,
            r_bg_s=r_hz * b2.Hz)
        m = build_network(cfg)
        m.net.run(cfg.runtime)
        # spike count / (cells x time) after the transient: unbiased by
        # smoothing-window edge effects.
        spk_t = np.asarray(m.SMS.t / b2.ms)
        n_spk = int(np.sum(spk_t >= discard_ms))
        return n_spk / (len(m.popSST) * (runtime_ms - discard_ms) / 1000.0)

    def rate(r_hz):
        return float(np.mean([rate_one(r_hz, s) for s in seeds]))

    lo, hi = 0.1, 15.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        rm = rate(mid)
        print(f"  SST bg calibration: r_bg_s={mid:.3f} Hz -> "
              f"in-network SST(a=0) {rm:.2f} Hz", flush=True)
        if rm < target_hz:
            lo = mid
        else:
            hi = mid
    r = 0.5 * (lo + hi)
    achieved = rate(r)
    print(f"  -> r_bg_s = {r:.3f} Hz for in-network SST(a=0) "
          f"target {target_hz} Hz; achieved {achieved:.2f} Hz "
          f"({len(seeds)} seeds, {runtime_ms - discard_ms} ms each)",
          flush=True)
    return r


def run_trial(task):
    """One trial.  Returns a flat, pickling-safe dict (errors included)."""
    (cfg_idx, arm, kappa_s_scale, g_vs_scale, g_vs_nominal_ns, arousal, seed,
     mu_hz, kappa_v_scale, g_se_scale, sfa_on, std_on,
     u_std, tau_rec_ms, tau_ahp_vip_ms, readout_window_ms,
     dg_ahp_vip, r_bg_s_hz, r_bg_v_hz, sigma_hz,
     tonic_vip_pa, tonic_sst_pa, sst_target, record_sst_input) = task
    try:
        import logging
        import brian2 as b2
        logging.getLogger("brian2").setLevel(logging.ERROR)
        b2.start_scope()
        import params as P
        from model import build_network
        from protocol import trial_readout

        P.runtime_config()
        prot = P.protocol_params()
        cfg = P.host_config(
            seed=seed, stim="unilateral",
            mu0=mu_hz * b2.Hz, sigma=sigma_hz * b2.Hz,
            stim_on=prot.stim_on, stim_off=prot.stim_off,
            runtime=prot.runtime,
            with_layer=True, sfa_on=sfa_on, std_on=std_on,
            arousal=arousal,
            kappa_v=P.KAPPA_V_AS_BUILT * kappa_v_scale,
            kappa_s=P.KAPPA_S_AS_BUILT * kappa_s_scale,
            g_se_scale=g_se_scale, g_vs_scale=g_vs_scale,
            u_std=u_std,
            tau_rec=None if tau_rec_ms is None else tau_rec_ms * b2.ms,
            tau_AHP_vip=(None if tau_ahp_vip_ms is None
                         else tau_ahp_vip_ms * b2.ms),
            dg_AHP_vip=(None if dg_ahp_vip is None
                        else dg_ahp_vip * b2.nS),
            r_bg_s=r_bg_s_hz * b2.Hz,
            r_bg_v=r_bg_v_hz * b2.Hz,
            tonic_vip=tonic_vip_pa * b2.pA,
            tonic_sst=tonic_sst_pa * b2.pA,
            sst_target=sst_target,
            record_sst_input=bool(record_sst_input),
            record_spikes=False,
            record_layer_spikes=bool(record_sst_input),
        )
        m = build_network(cfg)
        m.net.run(cfg.runtime)
        choice, rt = trial_readout(
            m.R1, m.R2, cfg.stim_on,
            window=float(readout_window_ms) * b2.ms)

        # ---- decision-independent readouts (audit 2026-12-14) -------------
        # e1_stim (below) averages the whole stimulus window, so on hit
        # trials it includes the post-decision attractor state: it is partly
        # an OUTCOME.  e1_early (first 500 ms; min hit RT in E26 was 602 ms)
        # and e1_predec (stim onset -> decision, or stim offset) are not.
        on_ms = float(cfg.stim_on / b2.ms)
        off_ms = float(cfg.stim_off / b2.ms)
        dec_ms = off_ms if rt is None else on_ms + float(rt / b2.ms)
        t_e = np.asarray(m.R1.t / b2.ms)
        r_e = np.asarray(m.R1.smooth_rate(window="flat", width=50 * b2.ms)
                         / b2.Hz)

        def _wmean(t, x, t0, t1):
            sel = (t >= t0) & (t < t1)
            return float(np.mean(x[sel])) if np.any(sel) else None

        e1_early = _wmean(t_e, r_e, on_ms, on_ms + 500.0)
        e1_predec = _wmean(t_e, r_e, on_ms, max(dec_ms, on_ms + 1.0))
        extra = dict(e1_early=e1_early, e1_predec=e1_predec,
                     dec_ms=float(dec_ms))
        if record_sst_input:
            # SST conductance arriving at the decision pools (nS), mean over
            # a 24-cell sample per pool: the causal input, not a proxy.
            for mon, nm in ((m.GS1, "e1"), (m.GS2, "e2")):
                tt = np.asarray(mon.t / b2.ms)
                gg = np.asarray(mon.s_GABA_sst / b2.nS).mean(axis=0)
                extra[f"gsst_{nm}_stim"] = _wmean(tt, gg, on_ms, off_ms)
                extra[f"gsst_{nm}_early"] = _wmean(tt, gg, on_ms, on_ms + 500.0)
                extra[f"gsst_{nm}_pre"] = _wmean(tt, gg, 200.0, on_ms)
            # per-cell SST rates in the stimulus window: heterogeneity
            st = np.asarray(m.SMS.t / b2.ms)
            si = np.asarray(m.SMS.i)
            sel = (st >= on_ms) & (st < off_ms)
            cnt = np.bincount(si[sel], minlength=len(m.popSST))
            rates = cnt / ((off_ms - on_ms) / 1000.0)
            extra["sst_cell_sd"] = float(np.std(rates))
            extra["sst_cell_frac_active"] = float(np.mean(rates > 0.5))
            extra["sst_cell_rates"] = ";".join(f"{x:.2f}" for x in rates)

        def window_rate(monitor):
            r = monitor.smooth_rate(window="flat", width=100 * b2.ms)
            t = monitor.t
            stim = (t >= cfg.stim_on) & (t <= cfg.stim_off)
            pre = (t >= 200 * b2.ms) & (t < cfg.stim_on)
            return (float(np.mean(r[stim]) / b2.Hz),
                    float(np.mean(r[pre]) / b2.Hz))

        vip_stim, vip_pre = window_rate(m.RV)
        sst_stim, sst_pre = window_rate(m.RS)
        e1_stim, e1_pre = window_rate(m.R1)
        e2_stim, e2_pre = window_rate(m.R2)

        return dict(
            cfg_idx=int(cfg_idx),
            arm=str(arm),
            kappa_s_scale=float(kappa_s_scale),
            g_vs_scale=float(g_vs_scale),
            g_vs_ns=float(g_vs_scale * g_vs_nominal_ns),
            a=float(arousal), seed=int(seed),
            kappa_v_pA=float(cfg.kappa_v / b2.pA),
            kappa_s_pA=float(cfg.kappa_s / b2.pA),
            drive_pA=float(cfg.kappa_v / b2.pA) * float(arousal),
            mu_hz=float(cfg.mu0 / b2.Hz),
            g_se_scale=float(g_se_scale),
            sfa_on=bool(sfa_on), std_on=bool(std_on),
            u_std=None if u_std is None else float(u_std),
            tau_rec_ms=None if tau_rec_ms is None else float(tau_rec_ms),
            tau_ahp_vip_ms=(None if tau_ahp_vip_ms is None
                            else float(tau_ahp_vip_ms)),
            dg_ahp_vip=(None if dg_ahp_vip is None else float(dg_ahp_vip)),
            r_bg_s_hz=float(r_bg_s_hz), r_bg_v_hz=float(r_bg_v_hz),
            sigma_hz=float(sigma_hz),
            tonic_vip_pa=float(tonic_vip_pa),
            tonic_sst_pa=float(tonic_sst_pa),
            readout_window_ms=float(readout_window_ms),
            choice=int(choice),
            rt_ms=None if rt is None else float(rt / b2.ms),
            vip_stim=vip_stim, vip_pre=vip_pre,
            sst_stim=sst_stim, sst_pre=sst_pre,
            e1_stim=e1_stim, e1_pre=e1_pre,
            e2_stim=e2_stim, e2_pre=e2_pre,
            n_spikes_E=int(m.SME_all.num_spikes),
            sst_target=str(sst_target),
            **extra,
        )
    except Exception as e:  # return the error as data (pickling-safe)
        return dict(cfg_idx=int(cfg_idx), arm=str(arm), a=float(arousal),
                    seed=int(seed), error=f"{type(e).__name__}: {e}")


def _mean_sem(values):
    v = np.asarray([x for x in values if x is not None], dtype=float)
    if v.size == 0:
        return None, 0.0
    m = float(v.mean())
    sem = float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else 0.0
    return m, sem


def _dprime(hits, n, fas, n2):
    from scipy.stats import norm
    eps = 1.0 / (2.0 * max(n, n2, 1))
    hit = np.clip(hits / max(n, 1), eps, 1 - eps)
    fa = np.clip(fas / max(n2, 1), eps, 1 - eps)
    return float(norm.ppf(hit) - norm.ppf(fa))


def summarize(trials):
    """Per (config, arousal) summary, including d' and paper-convention RT."""
    groups = {}
    for t in trials:
        if "error" in t:
            continue
        key = (int(t["cfg_idx"]), round(float(t["a"]), 4))
        groups.setdefault(key, []).append(t)

    rows = []
    for (cfg_idx, a), rs in sorted(groups.items(),
                                   key=lambda kv: (kv[0][0], kv[0][1])):
        n = len(rs)
        ch = np.array([r["choice"] for r in rs], dtype=int)
        hits = int(np.sum(ch == 1))
        e2wins = int(np.sum(ch == 2))
        noch = int(np.sum(ch == 0))
        hit = hits / n
        fa = noch / n
        rt_hits = [r["rt_ms"] for r in rs
                   if r["choice"] == 1 and r["rt_ms"] is not None]
        # Paper fig3EF convention:
        #   rt_hit_row = sum RT over hits / N   (non-hits contribute 0)
        #   rt_fa_row  = Tpulse * FA            (Tpulse = 1.5 s)
        #   rt_plot    = 400 ms + mean of the two rows
        rt_hit_row = float(np.sum(rt_hits)) / n if rt_hits else 0.0
        rt_fa_row = 1500.0 * fa
        rt_paper_ms = 400.0 + 0.5 * (rt_hit_row + rt_fa_row)
        row = dict(
            cfg_idx=cfg_idx, a=a, n=n,
            arm=rs[0].get("arm", ""),
            kappa_s_scale=rs[0]["kappa_s_scale"],
            g_vs_scale=rs[0]["g_vs_scale"],
            g_vs_ns=rs[0]["g_vs_ns"],
            kappa_v_pA=rs[0]["kappa_v_pA"],
            kappa_s_pA=rs[0]["kappa_s_pA"],
            drive_pA=rs[0]["drive_pA"],
            mu_hz=rs[0]["mu_hz"],
            g_se_scale=rs[0]["g_se_scale"],
            u_std=rs[0].get("u_std"),
            tau_rec_ms=rs[0].get("tau_rec_ms"),
            tau_ahp_vip_ms=rs[0].get("tau_ahp_vip_ms"),
            dg_ahp_vip=rs[0].get("dg_ahp_vip"),
            r_bg_s_hz=rs[0].get("r_bg_s_hz"),
            r_bg_v_hz=rs[0].get("r_bg_v_hz"),
            tonic_vip_pa=rs[0].get("tonic_vip_pa", 0.0),
            tonic_sst_pa=rs[0].get("tonic_sst_pa", 0.0),
            sigma_hz=rs[0].get("sigma_hz"),
            readout_window_ms=rs[0].get("readout_window_ms", 100.0),
            sfa_on=rs[0]["sfa_on"], std_on=rs[0]["std_on"],
            hits=hits, e2wins=e2wins, no_choice=noch,
            hit=hit, no_choice_rate=fa, e2win=float(e2wins / n),
            dprime=_dprime(hits, n, noch, n),
            hit_sem=float(np.sqrt(hit * (1 - hit) / n)) if n else 0.0,
            no_choice_sem=float(np.sqrt(fa * (1 - fa) / n)) if n else 0.0,
            rt_paper_ms=rt_paper_ms,
            rt_hit_mean_ms=float(np.mean(rt_hits)) if rt_hits else None,
            rt_hit_median_ms=float(np.median(rt_hits)) if rt_hits else None,
            n_rt=len(rt_hits),
        )
        row["sst_target"] = rs[0].get("sst_target", "selective")
        for field in ("vip_stim", "vip_pre", "sst_stim", "sst_pre",
                      "e1_stim", "e1_pre", "e2_stim", "e2_pre",
                      "e1_early", "e1_predec",
                      "gsst_e1_stim", "gsst_e1_early", "gsst_e1_pre",
                      "gsst_e2_stim", "gsst_e2_early", "gsst_e2_pre",
                      "sst_cell_sd", "sst_cell_frac_active"):
            m, sem = _mean_sem([r.get(field) for r in rs])
            row[field] = m
            row[field + "_sem"] = sem
        tr = row["tau_rec_ms"]
        ta = row["tau_ahp_vip_ms"]
        dg = row.get("dg_ahp_vip")
        rbs = row.get("r_bg_s_hz")
        row["config_label"] = (
            f"[{row['arm']}] mu={row['mu_hz']:.0f} "
            f"gse={row['g_se_scale']:.2f} "
            f"kS={row['kappa_s_scale']:.2f} gv={row['g_vs_ns']:.1f} "
            f"tau={'def' if tr is None else f'{tr:.0f}'} "
            f"tauAHP={'def' if ta is None else f'{ta:.0f}'} "
            f"dgAHP={'def' if dg is None else f'{dg:.1f}'} "
            f"rbgS={'def' if rbs is None else f'{rbs:.2f}'} "
            f"tonicV={row.get('tonic_vip_pa', 0.0):.1f}pA "
            f"tonicS={row.get('tonic_sst_pa', 0.0):.1f}pA "
            f"sig={row.get('sigma_hz')} "
            f"ro={row['readout_window_ms']:.0f}"
            + ("" if row["sst_target"] == "selective"
               else f" sstT={row['sst_target']}"))
        rows.append(row)
    return rows


def _drive_label(kappa_v_scale):
    """Human-readable label for the arousal->VIP drive arm."""
    pa_per_unit = kappa_v_scale * 20.0
    at5 = pa_per_unit * 5.0
    if abs(kappa_v_scale - 0.28) < 1e-6:
        return f"bounded cholinergic proxy, {at5:.0f} pA at a=5"
    if abs(kappa_v_scale - 0.60) < 1e-6:
        return f"supra-proxy control (=2x rheobase numerically), {at5:.0f} pA at a=5"
    if abs(kappa_v_scale - 1.0) < 1e-6:
        return f"as-built supra-physiological, {at5:.0f} pA at a=5"
    return f"{at5:.0f} pA at a=5"


def _fmt_value_list(values):
    return ", ".join("default" if v is None else f"{v:g}" for v in values)


def write_summary_md(path, cfg, summary, wall_s):
    lines = []
    lines.append(f"# Stage B drive screen — `{cfg['tag']}`\n")
    multi = int(cfg.get("n_configs", 1)) > 1
    if multi:
        lines.append(
            f"Generated in {wall_s/60:.1f} min; **{cfg['n_configs']} configs**; "
            f"arms={[a[0] for a in cfg.get('arms', [])]}; "
            f"mu={_fmt_value_list(cfg.get('mu_values', [cfg['mu']]))} Hz; "
            f"kappa_V={_fmt_value_list(cfg.get('kappa_v_values', [cfg['kappa_v_scale']]))}; "
            f"g_se={_fmt_value_list(cfg.get('g_se_values', [cfg['g_se_scale']]))}; "
            f"tau_rec={_fmt_value_list(cfg.get('tau_rec_values', [cfg.get('tau_rec_ms')]))} ms; "
            f"tau_AHP_VIP={_fmt_value_list(cfg.get('tau_ahp_vip_values', [cfg.get('tau_ahp_vip_ms')]))} ms; "
            f"dg_AHP_VIP={_fmt_value_list(cfg.get('dg_ahp_vip_values', [cfg.get('dg_ahp_vip')]))} nS; "
            f"SST bg={cfg.get('r_bg_s_hz', '?')} Hz/source "
            f"(VIP {cfg.get('r_bg_v_hz', '?')}); "
            f"readout={_fmt_value_list(cfg.get('readout_window_values', [cfg.get('readout_window_ms')]))} ms; "
            f"kappa_S={_fmt_value_list(cfg.get('kappa_s_values', []))}; "
            f"g_vs={_fmt_value_list(cfg.get('g_vs_ns', []))} nS.\n")
        lines.append("## Calibration summary\n")
        lines.append("| config | kV pA | mu | g_se | tau | kS | g_vs | "
                     "hit low | hit peak | hit high | d' low | d' peak | d' high | n |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        groups = {}
        for r in summary:
            groups.setdefault(int(r["cfg_idx"]), []).append(r)
        for ci, rows in sorted(groups.items()):
            rows = sorted(rows, key=lambda r: r["a"])
            low, high = rows[0], rows[-1]
            peak = max(rows, key=lambda r: r["dprime"])
            tr = low.get("tau_rec_ms")
            tr_s = "def" if tr is None else f"{tr:.0f}"
            lines.append(
                f"| {low['config_label']} | {low['kappa_v_pA']:.1f} | "
                f"{low['mu_hz']:.0f} | {low['g_se_scale']:.2f} | {tr_s} | "
                f"{low['kappa_s_scale']:.2f} | {low['g_vs_ns']:.1f} | "
                f"{low['hit']:.2f} | {peak['hit']:.2f} | {high['hit']:.2f} | "
                f"{low['dprime']:.2f} | {peak['dprime']:.2f} | "
                f"{high['dprime']:.2f} | {low['n']} |")
        lines.append("")
        lines.append("Full per-condition table: see the CSV/JSON.\n")
    else:
        lines.append(f"Generated in {wall_s/60:.1f} min; mu={cfg['mu']} Hz; "
                     f"kappa_V scale={cfg['kappa_v_scale']} "
                     f"({cfg['kappa_v_scale']*20:.1f} pA/unit; "
                     f"{_drive_label(cfg['kappa_v_scale'])}); "
                     f"g_se_scale={cfg['g_se_scale']}; "
                     f"tau_AHP_VIP={_fmt_value_list([cfg.get('tau_ahp_vip_ms')])} ms; "
                     f"dg_AHP_VIP={_fmt_value_list(cfg.get('dg_ahp_vip_values', [cfg.get('dg_ahp_vip')]))} nS; "
                     f"SST bg={cfg.get('r_bg_s_hz', '?')} Hz/source; "
                     f"tonic_VIP={cfg.get('tonic_vip_pa', 0.0):.2f} pA; "
                     f"tonic_SST={cfg.get('tonic_sst_pa', 0.0):.2f} pA.\n")
        lines.append("| kappa_S | g_vs (nS) | a | n | hit | no-choice | d' | "
                     "RT paper (ms) | RT hit (ms) | VIP Hz | SST Hz | E1 Hz |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in summary:
            rt_hit = "-" if r["rt_hit_mean_ms"] is None else f"{r['rt_hit_mean_ms']:.0f}"
            lines.append(
                f"| {r['kappa_s_scale']:.2f} | {r['g_vs_ns']:.2f} | {r['a']:.1f} | "
                f"{r['n']} | {r['hit']:.2f} | {r['no_choice_rate']:.2f} | "
                f"{r['dprime']:.2f} | {r['rt_paper_ms']:.0f} | {rt_hit} | "
                f"{r['vip_stim']:.2f} | {r['sst_stim']:.2f} | {r['e1_stim']:.2f} |")
        lines.append("")

    lines.append("## Caveats\n")
    lines.append(f"- n={cfg.get('ntrials', '?')} per condition. This summary is written "
                 "automatically for every run, screens and final runs alike; "
                 "README.md lists the runs behind the report.")
    lines.append(
        f"- kappa_V drives: {_fmt_value_list(cfg.get('kappa_v_values', [cfg['kappa_v_scale']]))}. "
        "The 28 pA arm is the bounded proxy (a ceiling: 5 mM carbachol is "
        "saturating); 60 pA (numerically 2x rheobase, which is not a "
        "physiological drive bound) and 100 pA (as-built) are supra-proxy "
        "controls, not the default.")
    lines.append(
        f"- Tonic baseline currents: VIP={cfg.get('tonic_vip_pa', 0.0):.2f} pA, "
        f"SST={cfg.get('tonic_sst_pa', 0.0):.2f} pA. Zero in the main model; "
        "nonzero is a declared labelled control (E19 paper-baseline), not a "
        "measured physiological drive.")
    lines.append(
        f"- VIP->SST STD: u={_fmt_value_list(cfg.get('u_values', [cfg.get('u_std')]))}, "
        f"tau_rec={_fmt_value_list(cfg.get('tau_rec_values', [cfg.get('tau_rec_ms')]))} ms. "
        "Pi 2013 (PPR40 ~0.6, d_ss 0.3-0.4) couples u and tau_rec inversely: "
        "consistent pairs are u 0.49-0.55 with tau_rec 90-120 ms; same-end "
        "corners (0.61/120, 0.49/60) are outside the data (PARAMETERS.md §0 C1).")
    lines.append(
        f"- VIP AHP decay: "
        f"{_fmt_value_list(cfg.get('tau_ahp_vip_values', [cfg.get('tau_ahp_vip_ms')]))} ms. "
        "The source reports an AHP duration, not a decay constant; this is a "
        "model-form sensitivity, not a measured tau.")
    lines.append(
        f"- VIP AHP increment: "
        f"{_fmt_value_list(cfg.get('dg_ahp_vip_values', [cfg.get('dg_ahp_vip')]))} nS. "
        "Convention band 1.3-3.1 nS (a conversion choice, not a measurement). "
        "3.1 matches the AHP trough depth and the initial rate and adapts 31%; "
        "the measured SFA is 2.6 +/- 14.5% (mean +/- SEM; 95% CI ~[-26, +31]%), "
        "so 31% is at the CI edge. 1.3 matches the steady rate at 2x model "
        "rheobase but not the AHP depth.")
    lines.append(
        f"- VIP->SST conductance: {_fmt_value_list(cfg.get('g_vs_ns', []))} nS. "
        "Data-consistent value 0.21-0.50 nS (Pfeffer 2013 charge at its own "
        "driving force, with/without the measured rectification); values "
        "above 0.5 nS are supra-data and must be labelled as such.")
    lines.append(
        f"- SST->E targets: {cfg.get('sst_target', 'selective')} "
        "('selective' = E1+E2 only; non-selective E and I get no SST).")
    lines.append(
        f"- Seeds: {cfg.get('base_seed', 90000)} + trial index.")
    lines.append(
        f"- SST background: {cfg.get('r_bg_s_hz', '?')} Hz/source "
        f"(in-network a=0 target {cfg.get('sst_target_hz')} Hz). 2.7 -> ~1.0 Hz "
        "in-network is the URETHANE-anchored model (Li 2015); awake L2/3 SST "
        "fires at 6.3 Hz in quiet wakefulness, S1, falling to "
        "2.1 Hz during whisking; 7.2 Hz awake V1 (Polack 2013) — all via "
        "Urban-Ciecko & Barth 2016 Table 1. Check the ACHIEVED a=0 rate in "
        "the table; 6.124 Hz/source gave 7.0 Hz in E26, not 6.3. "
        "Tonic SST->E is ~11 pA per Hz, so this sets the brake's leverage.")
    lines.append(
        "- Seeds are now shared across arousal levels (trial-indexed), so "
        "adjacent-point differences are paired and not confounded with "
        "independent random samples.")
    lines.append(
        f"- Decision readout window: "
        f"{_fmt_value_list(cfg.get('readout_window_values', [cfg.get('readout_window_ms')]))} ms. "
        "The paper uses an instantaneous rate; the default 100 ms is a "
        "measurement choice, not a biological parameter.")
    lines.append("- N_VIP/N_SST are fixed at 39/57; N_VIP is anchored by the "
                 "Pi 1-2% absolute fraction.")
    lines.append("- d' uses the paper convention: false alarm = no choice. "
                 "RT_paper follows fig3EF (400 ms + mean of hit/no-choice rows).")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def main(argv=None):
    args = parse_args(argv)
    arousals = [float(x) for x in args.arousals.split(",") if x.strip()]
    kappa_s_values = [float(x) for x in args.kappa_s_values.split(",") if x.strip()]
    g_vs_ns = [float(x) for x in args.g_vs_values.split(",") if x.strip()]

    # All scalar axes can be lists.  The Cartesian product becomes one
    # flat task list, so one pool and one progress bar cover the whole run.
    mu_values = _parse_values(args.mu_values, args.mu)
    kappa_v_values = _parse_values(args.kappa_v_scales, args.kappa_v_scale)
    g_se_values = _parse_values(args.g_se_scales, args.g_se_scale)
    u_values = _parse_values(args.u_std_values, args.u_std)
    tau_values = _parse_values(args.tau_rec_ms_values, args.tau_rec_ms)
    tau_ahp_vip_values = _parse_values(args.tau_ahp_vip_ms_values, 63.0)
    dg_values = _parse_values(args.dg_ahp_vip_values, args.dg_ahp_vip)
    sigma_values = _parse_values(args.sigma_hz_values, args.sigma_hz)
    readout_values = _parse_values(args.readout_window_ms_values,
                                   args.readout_window_ms)
    if args.arms is None:
        # Backward-compatible legacy shortcuts.
        if args.no_sfa and args.no_std:
            arms = [("none", False, False)]
        elif args.no_sfa:
            arms = [("B", False, True)]
        elif args.no_std:
            arms = [("A", True, False)]
        else:
            arms = [("AB", True, True)]
    else:
        arms = _parse_arms(args.arms)
    nproc = args.nproc or min(8, os.cpu_count() or 1)
    os.makedirs("results", exist_ok=True)

    # ---- background calibration (parent process, once) -------------------
    # SST's spontaneous rate is the single largest lever on the brake's
    # leverage: the tonic SST->E inhibition is ~11 pA per Hz of SST rate.
    # The old 2.2 Hz anchor is a URETHANE value (Li 2015); awake L2/3 SST
    # fires at 6.3-7.2 Hz (Urban-Ciecko & Barth 2016 Table 1).
    r_bg_s_hz = float(args.r_bg_s_hz)
    r_bg_v_hz = float(args.r_bg_v_hz)
    if args.sst_target_hz is not None:
        print(f"calibrating the SST background so the IN-NETWORK SST rate at "
              f"a=0 is {args.sst_target_hz} Hz ...", flush=True)
        r_bg_s_hz = calibrate_r_bg_s(
            args.sst_target_hz,
            dg_ahp_vip=dg_values[0],
            g_vs_scale=g_vs_ns[0] / args.g_vs_nominal_ns,
            tau_rec_ms=tau_values[0],
            sst_target=args.sst_target)
    print(f"SST background: r_bg_s={r_bg_s_hz:.3f} Hz/source "
          f"(VIP r_bg_v={r_bg_v_hz:.2f} Hz/source)", flush=True)
    tonic_vip_pa = float(args.tonic_vip_pa)
    tonic_sst_pa = float(args.tonic_sst_pa)
    print(f"Tonic baseline currents: VIP={tonic_vip_pa:.2f} pA, "
          f"SST={tonic_sst_pa:.2f} pA (zero = main model; nonzero = labelled "
          "E19 paper-baseline control)", flush=True)

    g_vs_scales = [round(x / args.g_vs_nominal_ns, 6) for x in g_vs_ns]
    configs = []
    for arm_name, sfa_on, std_on in arms:
        for kv in kappa_v_values:
            for mu in mu_values:
                for gse in g_se_values:
                    for u in u_values:
                        for tr in tau_values:
                            for ta in tau_ahp_vip_values:
                                for dg in dg_values:
                                    for sg in sigma_values:
                                      for ro in readout_values:
                                        for ks in kappa_s_values:
                                          for gv, gv_ns in zip(g_vs_scales, g_vs_ns):
                                            configs.append(dict(
                                                    arm=arm_name,
                                                    sfa_on=sfa_on, std_on=std_on,
                                                    kappa_v_scale=kv, mu_hz=mu,
                                                    g_se_scale=gse, u_std=u,
                                                    tau_rec_ms=tr,
                                                    tau_ahp_vip_ms=ta,
                                                    dg_ahp_vip=dg,
                                                    r_bg_s_hz=r_bg_s_hz,
                                                    r_bg_v_hz=r_bg_v_hz,
                                                    tonic_vip_pa=tonic_vip_pa,
                                                    tonic_sst_pa=tonic_sst_pa,
                                                    sigma_hz=float(sg),
                                                    readout_window_ms=ro,
                                                    kappa_s_scale=ks,
                                                    g_vs_scale=gv, g_vs_ns=gv_ns))

    # The kappa_S=0 control is a single-config convenience.  In a
    # multi-config calibration it would add many redundant conditions, so
    # it is skipped; the user can run it separately if needed.
    if not args.no_zero:
        if len(configs) == 1:
            # kappa_S=0 control.  Audit fix 2026-12-14: it previously ALSO
            # reset g_vs to the 1.5 nS nominal, so the control differed from
            # the tested config in two parameters.  Only kappa_S changes now.
            ref = dict(configs[0])
            ref.update(kappa_s_scale=0.0)
            configs.append(ref)
        else:
            print("multi-config run: skipping the kappa_S=0 reference; "
                  "use a separate single-config control if needed.",
                  flush=True)

    tasks = []
    for ci, c in enumerate(configs):
        for ai, a in enumerate(arousals):
            for ti in range(args.ntrials):
                # Common random numbers: the SAME seed for a given trial index
                # across arousal levels AND configs, so that any a-difference
                # is not confounded with a different random sample.
                # (Previously `BASE_SEED + ai*1000 + ti` gave each arousal
                # level an independent seed block, which made adjacent-point
                # wiggles indistinguishable from noise at n<=100.)
                seed = args.base_seed + ti
                tasks.append((ci, c["arm"], c["kappa_s_scale"], c["g_vs_scale"],
                              args.g_vs_nominal_ns, a, seed,
                              c["mu_hz"], c["kappa_v_scale"], c["g_se_scale"],
                              c["sfa_on"], c["std_on"],
                              c["u_std"], c["tau_rec_ms"],
                              c["tau_ahp_vip_ms"],
                              c["readout_window_ms"],
                              c["dg_ahp_vip"], c["r_bg_s_hz"], c["r_bg_v_hz"],
                              c["sigma_hz"], c["tonic_vip_pa"],
                              c["tonic_sst_pa"], args.sst_target,
                              not args.no_sst_input))

    print(f"running {len(tasks)} trials on {nproc} processes | "
          f"{len(configs)} configs | {len(arousals)} arousal levels | "
          f"arms={[a[0] for a in arms]} | mu={mu_values} | "
          f"kappa_V={kappa_v_values} | g_se={g_se_values} | "
          f"tau_rec={tau_values} | tau_AHP_VIP={tau_ahp_vip_values} ms | "
          f"readout={readout_values} ms",
          flush=True)
    t0 = time.time()
    progress = _Progress(len(tasks), enabled=not args.no_progress, nproc=nproc)
    trials = []
    with mp.get_context("fork").Pool(nproc) as pool:
        for result in pool.imap(run_trial, tasks, chunksize=1):
            trials.append(result)
            progress.update()
    wall = time.time() - t0

    errs = [t for t in trials if "error" in t]
    if errs:
        print(f"{len(errs)}/{len(trials)} trials FAILED; first error:")
        print("  ", errs[0]["error"])
        sys.exit(1)

    summary = summarize(trials)
    cfg = dict(
        tag=args.tag, ntrials=args.ntrials,
        arousals=arousals,
        mu_values=mu_values, kappa_v_values=kappa_v_values,
        g_se_values=g_se_values, u_values=u_values,
        tau_rec_values=tau_values,
        tau_ahp_vip_values=tau_ahp_vip_values,
        dg_ahp_vip_values=dg_values,
        r_bg_s_hz=r_bg_s_hz, r_bg_v_hz=r_bg_v_hz,
        tonic_vip_pa=tonic_vip_pa, tonic_sst_pa=tonic_sst_pa,
        sigma_hz=float(sigma_values[0]), sigma_hz_values=sigma_values,
        sst_target_hz=args.sst_target_hz,
        sst_target=args.sst_target, base_seed=args.base_seed,
        record_sst_input=not args.no_sst_input,
        readout_window_values=readout_values,
        # Backward-compatible single-value aliases:
        mu=mu_values[0], kappa_v_scale=kappa_v_values[0],
        g_se_scale=g_se_values[0], u_std=u_values[0],
        tau_rec_ms=tau_values[0],
        tau_ahp_vip_ms=tau_ahp_vip_values[0],
        readout_window_ms=readout_values[0],
        kappa_s_values=kappa_s_values, g_vs_ns=g_vs_ns,
        g_vs_nominal_ns=args.g_vs_nominal_ns,
        arms=[(name, bool(sfa), bool(std)) for name, sfa, std in arms],
        sfa_on=bool(arms[0][1]), std_on=bool(arms[0][2]), nproc=nproc,
        n_configs=len(configs), n_trials=len(trials), wall_s=wall,
        configs=configs,
    )
    results_json = f"results/exp4_{args.tag}_results.json"
    with open(results_json, "w") as f:
        json.dump(dict(config=cfg, summary=summary, trials=trials), f, indent=1)

    keys = ["cfg_idx", "arm", "kappa_s_scale", "g_vs_scale", "g_vs_ns",
            "a", "seed",
            "choice", "rt_ms", "kappa_v_pA", "kappa_s_pA",
            "drive_pA", "mu_hz", "g_se_scale", "sfa_on", "std_on",
            "u_std", "tau_rec_ms", "tau_ahp_vip_ms", "readout_window_ms",
            "dg_ahp_vip", "r_bg_s_hz", "r_bg_v_hz",
            "tonic_vip_pa", "tonic_sst_pa", "sigma_hz",
            "vip_stim", "vip_pre", "sst_stim", "sst_pre",
            "e1_stim", "e1_pre", "e2_stim", "e2_pre", "n_spikes_E",
            "sst_target", "e1_early", "e1_predec", "dec_ms",
            "gsst_e1_stim", "gsst_e1_early", "gsst_e1_pre",
            "gsst_e2_stim", "gsst_e2_early", "gsst_e2_pre",
            "sst_cell_sd", "sst_cell_frac_active", "sst_cell_rates"]
    csv_path = f"results/exp4_{args.tag}_trials.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(trials)

    md_path = f"results/exp4_{args.tag}_summary.md"
    write_summary_md(md_path, cfg, summary, wall)

    print(f"ran {len(trials)} trials in {wall/60:.1f} min "
          f"({wall/max(len(trials),1)*nproc:.1f} s/trial serial-equivalent)")
    print(f"saved {results_json}\nsaved {csv_path}\nsaved {md_path}")

    # ---- compact headline table ------------------------------------------
    if len(configs) > 1:
        groups = {}
        for r in summary:
            groups.setdefault(int(r["cfg_idx"]), []).append(r)
        print(f"\nper-config summary (low / peak / high arousal):")
        print(f"{'config':<42} {'hit lo':>7} {'hit pk':>7} {'hit hi':>7} "
              f"{'dplo':>6} {'dppk':>6} {'dphi':>6}")
        for ci, rows in sorted(groups.items()):
            rows = sorted(rows, key=lambda r: r["a"])
            low, high = rows[0], rows[-1]
            peak = max(rows, key=lambda r: r["dprime"])
            print(f"{low['config_label']:<42} {low['hit']:7.2f} "
                  f"{peak['hit']:7.2f} {high['hit']:7.2f} "
                  f"{low['dprime']:6.2f} {peak['dprime']:6.2f} "
                  f"{high['dprime']:6.2f}")
    else:
        print(f"\n{'kS':>5} {'g_vs':>5} {'a':>4} {'n':>3} {'hit':>5} {'noch':>5} "
              f"{'dprime':>7} {'RTpaper':>8} {'RT hit':>7} {'VIP':>6} {'SST':>6}")
        for r in summary:
            rt_hit = "-" if r["rt_hit_mean_ms"] is None else f"{r['rt_hit_mean_ms']:.0f}"
            print(f"{r['kappa_s_scale']:5.2f} {r['g_vs_ns']:5.2f} {r['a']:4.1f} "
                  f"{r['n']:3d} {r['hit']:5.2f} {r['no_choice_rate']:5.2f} "
                  f"{r['dprime']:7.2f} {r['rt_paper_ms']:8.0f} {rt_hit:>7} "
                  f"{r['vip_stim']:6.2f} {r['sst_stim']:6.2f}")

    return dict(summary=summary, config=cfg)


if __name__ == "__main__":
    main()
