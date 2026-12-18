"""Phase IIId — kappa_V dose-response: is the high arousal drive needed for
VIP to fire at all?

The as-built arousal->VIP gain is kappa_V = 20 pA per arousal unit, i.e.
100 pA at the top of the arousal axis (a=5). The cholinergic data only
bound an *equivalent* drive at ~12 pA (fast nicotinic) to ~28 pA (total,
including slow muscarinic). This experiment asks the concrete question:

    Does VIP fire at the bounded drive, or does the layer need the
    as-built 100 pA to recruit VIP at all?

Design (kappa_V sweep; kappa_S is an assumed nuisance, so we run two arms):

  baseline  a=0, n=40  (drive is zero for every kappa_V/kappa_S, one condition)
  dose      a=5, kappa_V scale in DOSE_SCALES, for kappa_S scale 0 and 1,
            n=15 each.  kappa_S=0 isolates the VIP->SST->E arm; kappa_S=1 is
            the as-built direct SST drive.
  curves    a=1..4, kappa_V scale in CURVE_SCALES, at kappa_S=0, n=12 each.

Why two kappa_S arms: VIP firing is independent of kappa_S (kappa_S drives
SST, not VIP), so the VIP recruitment panels are clean either way. But the
*behaviour* is not: the as-built kappa_S=20 pA/unit also drives SST strongly
at a=5, and can mask the VIP-mediated disinhibition. Running kappa_S=0
separates "VIP needs a high drive" from "the assumed direct SST drive is
large". The old `--kappa-scale 0.28` multiplied BOTH gains and could not
make this distinction.

One command (writes data, figure, and a text summary, with a live progress
bar showing trial count, elapsed time and ETA):

    python3 experiments/exp3d_kappa_sweep.py --tag kappa_prelim

Budget: 532 trials (40 baseline + 2 arms x 10 doses x 15 + 4 scales x 4
arousals x 12). On this 8-core machine at ~20 s/trial this is ~24 min,
comfortably under an hour.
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

BASE_SEED = 73000

# kappa_V = 20 pA/unit as built. A scale s therefore means s*20 pA/unit,
# and s*100 pA at a=5.
DOSE_SCALES_DEFAULT = "0,0.06,0.12,0.18,0.24,0.28,0.30,0.40,0.60,1.0"
CURVE_SCALES_DEFAULT = "0.12,0.28,0.40,1.0"

# Cholinergic proxy bounds at a=5 (PARAMETERS.md §7 / §12).
PROXY_FAST_PA = 12.0
PROXY_TOTAL_PA = 28.0
MEASURED_RHEOBASE_PA = 30.0
MODEL_RHEOBASE_PA = 50.0   # exp3 isolated VIP rheobase (results/exp3_results.json)
AS_BUILT_PA = 100.0


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", type=str, default="kappa_prelim",
                    help="output stem: results/exp3d_<tag>_*")
    ap.add_argument("--mu", type=float, default=85.0,
                    help="stimulus Poisson rate (Hz). 85 is the layer-present "
                         "operating point (PRELIM_RUN); 28 floors the host.")
    ap.add_argument("--kappa-s-arm", type=float, action="append", default=None,
                    help="kappa_S scale for the a=5 dose scan; repeatable. "
                         "Default: 0 then 1 (0 isolates VIP->SST->E, 1 is the "
                         "as-built assumed direct SST drive).")
    ap.add_argument("--curve-kappa-s", type=float, default=0.0,
                    help="kappa_S scale used for the a=1..4 curves (default 0 "
                         "= isolate the VIP arm).")
    ap.add_argument("--dose-scales", type=str, default=DOSE_SCALES_DEFAULT,
                    help="comma-separated kappa_V scales at a=5")
    ap.add_argument("--curve-scales", type=str, default=CURVE_SCALES_DEFAULT,
                    help="comma-separated kappa_V scales for the a=1..4 curves")
    ap.add_argument("--curve-arousals", type=str, default="1,2,3,4",
                    help="comma-separated arousal levels for the curves")
    ap.add_argument("--dose-trials", type=int, default=15,
                    help="trials per (kappa_S arm, dose) condition (default 15)")
    ap.add_argument("--curve-trials", type=int, default=12,
                    help="trials per curve condition (default 12)")
    ap.add_argument("--baseline-trials", type=int, default=40,
                    help="trials for the a=0 baseline (default 40)")
    ap.add_argument("--nproc", type=int, default=0,
                    help="worker processes (0 = min(8, cpu_count))")
    ap.add_argument("--no-plot", action="store_true",
                    help="skip figure/summary generation (data only)")
    ap.add_argument("--no-progress", action="store_true",
                    help="disable the progress bar / progress log lines")
    ap.add_argument("--replot", action="store_true",
                    help="skip simulation; re-plot an existing results file")
    return ap.parse_args(argv)


def _fmt_dur(seconds):
    seconds = int(round(max(seconds, 0)))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


class _Progress:
    """Minimal dependency-free progress bar.

    On a TTY: a single redrawn line with bar, count, elapsed and ETA.
    Otherwise: one line per 10% so logs stay readable.
    """

    def __init__(self, total, stream=None, enabled=True):
        self.total = max(int(total), 1)
        self.n = 0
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
        rate = elapsed / self.n if self.n else 0.0
        eta = rate * (self.total - self.n)
        frac = self.n / self.total

        if self.isatty:
            if now - self._last_draw < 0.2 and self.n < self.total:
                return
            self._last_draw = now
            width = 28
            filled = min(width, int(round(width * frac)))
            bar = "\u2588" * filled + "\u2591" * (width - filled)
            line = (f"\r[{bar}] {100*frac:5.1f}%  {self.n}/{self.total}  "
                    f"elapsed {_fmt_dur(elapsed)}  ETA {_fmt_dur(eta)}  "
                    f"{rate:4.1f} s/trial")
            self.stream.write(line)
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


def run_trial(task):
    """One trial. Returns a flat, pickling-safe dict (errors included)."""
    kind, scale, a, seed, mu_hz, kappa_s_scale = task
    try:
        import logging
        import brian2 as b2
        # Silence Brian2's per-process INFO/WARNING noise so the progress bar
        # (written to stderr by the parent) is not shredded by workers.
        logging.getLogger("brian2").setLevel(logging.ERROR)
        b2.start_scope()
        import params as P
        from model import build_network
        from protocol import trial_readout

        P.runtime_config()
        prot = P.protocol_params()
        cfg = P.host_config(
            seed=seed, stim="unilateral",
            mu0=mu_hz * b2.Hz, sigma=prot.sigma,
            stim_on=prot.stim_on, stim_off=prot.stim_off,
            runtime=prot.runtime,
            with_layer=True, sfa_on=True, std_on=True,
            arousal=a,
            kappa_v=P.KAPPA_V_AS_BUILT * scale,
            kappa_s=P.KAPPA_S_AS_BUILT * kappa_s_scale,
            record_spikes=False,
            record_layer_spikes=True,
        )
        m = build_network(cfg)
        m.net.run(cfg.runtime)
        choice, rt = trial_readout(m.R1, m.R2, cfg.stim_on)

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

        def cell_spikes(monitor):
            """(# spikes in stim window, # distinct cells spiking)."""
            t = np.asarray(monitor.t / b2.ms)
            idx = np.asarray(monitor.i)
            if t.size == 0:
                return 0, 0
            on = float(cfg.stim_on / b2.ms)
            off = float(cfg.stim_off / b2.ms)
            mask = (t >= on) & (t <= off)
            n = int(mask.sum())
            n_cells = int(np.unique(idx[mask]).size) if n else 0
            return n, n_cells

        n_vip_spk, n_vip_cells = cell_spikes(m.SMV)
        n_sst_spk, n_sst_cells = cell_spikes(m.SMS)
        n_vip_total = int(m.popVIP.N)
        n_sst_total = int(m.popSST.N)

        return dict(
            kind=kind, scale=scale, a=a, seed=seed,
            kappa_v_pA=float(cfg.kappa_v / b2.pA),
            drive_pA=float(cfg.kappa_v / b2.pA) * a,
            kappa_s_pA=float(cfg.kappa_s / b2.pA),
            kappa_s_scale=kappa_s_scale,
            mu_hz=float(cfg.mu0 / b2.Hz),
            choice=choice,
            rt_ms=None if rt is None else float(rt / b2.ms),
            vip_stim=vip_stim, vip_pre=vip_pre,
            sst_stim=sst_stim, sst_pre=sst_pre,
            e1_stim=e1_stim, e1_pre=e1_pre,
            n_vip_spikes=n_vip_spk, n_vip_cells=n_vip_cells,
            n_sst_spikes=n_sst_spk, n_sst_cells=n_sst_cells,
            vip_frac=n_vip_cells / n_vip_total if n_vip_total else 0.0,
            sst_frac=n_sst_cells / n_sst_total if n_sst_total else 0.0,
            n_vip_total=n_vip_total, n_sst_total=n_sst_total,
            vip_spikes_per_cell=(n_vip_spk / n_vip_total) if n_vip_total else 0.0,
            sst_spikes_per_cell=(n_sst_spk / n_sst_total) if n_sst_total else 0.0,
            n_spikes_E=int(m.SME_all.num_spikes),
        )
    except Exception as e:  # return the error as data (pickling-safe)
        return dict(kind=kind, scale=scale, a=a, seed=seed,
                    error=f"{type(e).__name__}: {e}")


def _mean_sem(values):
    v = np.asarray([x for x in values if x is not None], dtype=float)
    if v.size == 0:
        return None, 0.0
    m = float(v.mean())
    sem = float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else 0.0
    return m, sem


def summarize(trials):
    groups = {}
    for t in trials:
        if "error" in t:
            continue
        key = (round(float(t["scale"]), 4), round(float(t["a"]), 4),
               round(float(t.get("kappa_s_scale", 1.0)), 4))
        groups.setdefault(key, []).append(t)

    rows = []
    for (scale, a, ks), rs in sorted(
            groups.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
        out = dict(kind=rs[0]["kind"], scale=scale, a=a, n=len(rs),
                   kappa_s_scale=ks,
                   drive_pA=a * 20.0 * scale,
                   kappa_v_pA=20.0 * scale)
        for field, sem_field in (
            ("vip_stim", "vip_stim_sem"), ("vip_pre", "vip_pre_sem"),
            ("sst_stim", "sst_stim_sem"), ("sst_pre", "sst_pre_sem"),
            ("e1_stim", "e1_stim_sem"), ("e1_pre", "e1_pre_sem"),
            ("vip_frac", "vip_frac_sem"), ("sst_frac", "sst_frac_sem"),
            ("vip_spikes_per_cell", "vip_spikes_per_cell_sem"),
            ("n_vip_spikes", "n_vip_spikes_sem"),
            ("n_vip_cells", "n_vip_cells_sem"),
            ("n_sst_spikes", "n_sst_spikes_sem"),
            ("n_sst_cells", "n_sst_cells_sem"),
            ("n_spikes_E", "n_spikes_E_sem"),
        ):
            m, sem = _mean_sem([r[field] for r in rs])
            out[field] = m
            out[sem_field] = sem
        hit = float(np.mean([1.0 if r["choice"] == 1 else 0.0 for r in rs]))
        noch = float(np.mean([1.0 if r["choice"] == 0 else 0.0 for r in rs]))
        n = len(rs)
        out["hit"] = hit
        out["no_choice"] = noch
        out["hit_sem"] = float(np.sqrt(hit * (1 - hit) / n)) if n else 0.0
        out["no_choice_sem"] = float(np.sqrt(noch * (1 - noch) / n)) if n else 0.0
        rows.append(out)
    return rows


def derive(summary, primary_kappa_s=0.0):
    """Turn the summary rows into the one-sentence answer + key numbers.

    VIP firing is independent of kappa_S, so the VIP thresholds are read from
    the primary (kappa_S=0) dose arm. Behaviour is reported per kappa_S arm,
    because the assumed direct SST drive changes how much kappa_V is needed to
    see hits.
    """
    baseline = [r for r in summary if abs(r["a"]) < 1e-9 and r.get("kind") == "baseline"]
    if not baseline:
        baseline = [r for r in summary if abs(r["a"]) < 1e-9]
    base = baseline[0] if baseline else None
    dose_all = [r for r in summary if abs(r["a"] - 5.0) < 1e-9]
    arms = sorted({round(r.get("kappa_s_scale", 1.0), 4) for r in dose_all})
    primary = round(primary_kappa_s, 4)

    def dose_for(arm):
        return sorted([r for r in dose_all
                       if round(r.get("kappa_s_scale", 1.0), 4) == arm],
                      key=lambda r: r["drive_pA"])

    def first_drive(rows, key, threshold):
        for r in rows:
            v = r.get(key)
            if v is not None and v >= threshold:
                return r["drive_pA"]
        return None

    def at_drive(rows, target):
        return min(rows, key=lambda r: abs(r["drive_pA"] - target)) if rows else None

    prows = dose_for(primary)
    # VIP already fires on Poisson background (~1.4 Hz, most cells over a
    # 1.5 s window), so "fires at all" must be scored relative to baseline.
    base_rate = (base or {}).get("vip_stim", 0.0) or 0.0
    base_sem = (base or {}).get("vip_stim_sem", 0.0) or 0.0
    above_bg = base_rate + max(2.0 * base_sem, 0.5)
    out = dict(
        baseline=base,
        primary_kappa_s=primary,
        kappa_s_arms=arms,
        baseline_vip_rate=base_rate,
        above_bg_threshold=above_bg,
        min_drive_above_bg=first_drive(prows, "vip_stim", above_bg),
        min_drive_2x_bg=first_drive(prows, "vip_stim", 2.0 * base_rate),
        at_12=at_drive(prows, PROXY_FAST_PA),
        at_28=at_drive(prows, PROXY_TOTAL_PA),
        at_60=at_drive(prows, 60.0),
        at_100=at_drive(prows, AS_BUILT_PA),
    )
    out["hit_by_arm"] = {}
    for arm in arms:
        rows = dose_for(arm)
        out["hit_by_arm"][str(arm)] = dict(
            min_drive_any_hit=first_drive(rows, "hit", 0.05),
            at_12=at_drive(rows, PROXY_FAST_PA),
            at_28=at_drive(rows, PROXY_TOTAL_PA),
            at_60=at_drive(rows, 60.0),
            at_100=at_drive(rows, AS_BUILT_PA),
        )

    # One-sentence reading of the VIP dose-response, plus the behaviour caveat.
    r28 = out["at_28"]
    if r28 is None:
        verdict = "No dose rows were produced; run failed."
    elif r28["vip_stim"] >= 2.0 * base_rate:
        vip_part = ("VIP is already recruited at the total cholinergic proxy "
                    f"(~28 pA): {r28['vip_stim']:.1f} Hz vs "
                    f"{base_rate:.1f} Hz at a=0 "
                    f"({r28['vip_spikes_per_cell']:.1f} spikes/cell in the "
                    "stimulus window). The as-built 100 pA drive is not required "
                    "for VIP to fire in this model.")
    elif r28["vip_stim"] >= above_bg:
        vip_part = ("At ~28 pA VIP is above background but only moderately "
                    f"({r28['vip_stim']:.1f} Hz vs {base_rate:.1f} Hz); rates "
                    f"clear 2x background near "
                    f"{_fmt_pa(out['min_drive_2x_bg'])}.")
    else:
        vip_part = ("At ~28 pA VIP is not distinguishable from its "
                    f"{base_rate:.1f} Hz background; the drive must reach "
                    f"~{_fmt_pa(out['min_drive_above_bg'])} before VIP is "
                    "recruited above background.")
    hit0 = out["hit_by_arm"].get("0.0", {}).get("min_drive_any_hit")
    hit1 = out["hit_by_arm"].get("1.0", {}).get("min_drive_any_hit")
    if hit0 is not None and hit1 is not None and hit0 < hit1:
        beh_part = (" With the assumed direct SST drive removed (kappa_S=0), "
                    f"hits appear from ~{hit0:.0f} pA; with the as-built kappa_S=1 "
                    f"they need ~{hit1:.0f} pA, so the high drive is partly "
                    "compensating an assumed SST drive, not VIP recruitment.")
    elif hit0 is not None:
        beh_part = (f" With kappa_S=0, hits appear from ~{hit0:.0f} pA.")
    else:
        beh_part = ""
    out["verdict"] = vip_part + beh_part
    return out


def _fmt_pa(v):
    return "not reached in the tested grid" if v is None else f"{v:.0f} pA"


def _write_summary_md(path, cfg, summary, derived, wall_s):
    base = derived.get("baseline") or {}
    arms = derived.get("kappa_s_arms", [])
    lines = []
    lines.append(f"# kappa_V dose-response — `{cfg['tag']}`\n")
    lines.append(f"Generated in {wall_s/60:.1f} min; mu={cfg['mu']} Hz; "
                 f"kappa_S arms={arms}; curves at kappa_S={cfg['curve_kappa_s']}.\n")
    lines.append("## Headline\n")
    lines.append(f"**{derived['verdict']}**\n")
    if base:
        lines.append(f"- Baseline (a=0): VIP {base['vip_stim']:.2f} Hz, "
                     f"{base['vip_spikes_per_cell']:.1f} spikes/cell, "
                     f"{100*base['vip_frac']:.0f}% of VIP cells with a spike, "
                     f"SST {base['sst_stim']:.2f} Hz, hit {base['hit']:.2f}.")
    lines.append(f"- VIP is scored relative to this background: "
                 f"'above background' = {derived['above_bg_threshold']:.2f} Hz "
                 f"(baseline + max(2 SEM, 0.5 Hz)).")
    lines.append(f"- First tested VIP drive above background (a=5): "
                 f"{_fmt_pa(derived['min_drive_above_bg'])}.")
    lines.append(f"- First tested VIP drive at >=2x background rate: "
                 f"{_fmt_pa(derived['min_drive_2x_bg'])}.")
    for arm, h in derived.get("hit_by_arm", {}).items():
        lines.append(f"- First tested VIP drive with hit > 0.05 (kappa_S={arm}): "
                     f"{_fmt_pa(h.get('min_drive_any_hit'))}.")
    lines.append("")

    lines.append("## Dose-response at a=5\n")
    lines.append("| kappa_S | VIP drive (pA) | kappa_V (pA/unit) | VIP Hz | "
                 "VIP spikes/cell | VIP % cells | SST Hz | E1 Hz | hit | n |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in sorted([x for x in summary if abs(x["a"] - 5.0) < 1e-9],
                    key=lambda x: (x.get("kappa_s_scale", 1.0), x["drive_pA"])):
        lines.append(
            f"| {r.get('kappa_s_scale', 1.0):.0f} | {r['drive_pA']:.0f} | "
            f"{r['kappa_v_pA']:.1f} | "
            f"{r['vip_stim']:.2f} | {r['vip_spikes_per_cell']:.1f} | "
            f"{100*r['vip_frac']:.0f}% | "
            f"{r['sst_stim']:.2f} | {r['e1_stim']:.2f} | "
            f"{r['hit']:.2f} | {r['n']} |")
    lines.append("")

    lines.append("## Arousal curves\n")
    lines.append("| kappa_V scale | a | VIP drive (pA) | VIP Hz | "
                 "VIP spikes/cell | SST Hz | hit | n |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in sorted([x for x in summary if x["kind"] == "curve"],
                    key=lambda x: (x["scale"], x["a"])):
        lines.append(
            f"| {r['scale']:.2f} | {r['a']:.0f} | {r['drive_pA']:.0f} | "
            f"{r['vip_stim']:.2f} | {r['vip_spikes_per_cell']:.1f} | "
            f"{r['sst_stim']:.2f} | {r['hit']:.2f} | {r['n']} |")
    lines.append("")
    lines.append("## Caveats\n")
    lines.append("- The drive current is injected from t=0 and held constant; "
                 "the model has no E->VIP feedback, so VIP recruitment is a "
                 "noisy f-I measurement in the network.")
    lines.append("- VIP firing is independent of kappa_S (kappa_S drives SST, "
                 "not VIP). The behaviour panels are shown for both kappa_S "
                 "arms because the assumed direct SST drive changes how much "
                 "kappa_V is needed to see hits.")
    lines.append("- kappa_S has no measured bound; kappa_S=0 is a declared "
                 "counterfactual that isolates the VIP->SST->E arm, not a "
                 "biological claim.")
    lines.append("- 'First tested drive' means the first grid point, not an "
                 "interpolated threshold.")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def main(argv=None):
    args = parse_args(argv)
    dose_scales = [float(x) for x in args.dose_scales.split(",") if x.strip()]
    curve_scales = [float(x) for x in args.curve_scales.split(",") if x.strip()]
    curve_arousals = [float(x) for x in args.curve_arousals.split(",") if x.strip()]
    nproc = args.nproc or min(8, os.cpu_count() or 1)
    os.makedirs("results", exist_ok=True)

    results_json = f"results/exp3d_{args.tag}_results.json"
    out_png = f"results/exp3d_{args.tag}.png"
    out_md = f"results/exp3d_{args.tag}_summary.md"

    if args.replot:
        with open(results_json) as f:
            d = json.load(f)
        if not args.no_plot:
            import plot_kappa_sweep
            plot_kappa_sweep.make_figures(d, out_png)
        print(f"replotted {out_png}")
        return d

    # ---- build the task list ------------------------------------------------
    kappa_s_arms = (args.kappa_s_arm if args.kappa_s_arm is not None
                    else [0.0, 1.0])
    curve_kappa_s = args.curve_kappa_s
    # Baseline: drive is kappa_V * 0 = 0 for every scale and arm, so this is
    # one shared condition; n = baseline_trials.
    tasks = [("baseline", 1.0, 0.0, BASE_SEED + i, args.mu, curve_kappa_s)
             for i in range(args.baseline_trials)]
    cond = 1
    for ks in kappa_s_arms:
        for s in dose_scales:
            for i in range(args.dose_trials):
                tasks.append(("dose", s, 5.0, BASE_SEED + cond * 1000 + i,
                              args.mu, ks))
            cond += 1
    for s in curve_scales:
        for a in curve_arousals:
            for i in range(args.curve_trials):
                tasks.append(("curve", s, a, BASE_SEED + cond * 1000 + i,
                              args.mu, curve_kappa_s))
            cond += 1

    print(f"running {len(tasks)} trials on {nproc} processes "
          f"(mu={args.mu} Hz, kappa_S arms={kappa_s_arms}) ...", flush=True)
    t0 = time.time()
    progress = _Progress(len(tasks), enabled=not args.no_progress)
    trials = []
    with mp.get_context("fork").Pool(nproc) as pool:
        # imap (not map) yields results as workers finish, so the bar moves
        # during the run instead of only at the end.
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
    derived = derive(summary, primary_kappa_s=curve_kappa_s)
    print(f"ran {len(trials)} trials in {wall/60:.1f} min "
          f"({wall/max(len(trials),1)*nproc:.1f} s/trial serial-equivalent)")

    cfg = dict(tag=args.tag, mu=args.mu, kappa_s_arms=kappa_s_arms,
               curve_kappa_s=curve_kappa_s,
               dose_scales=dose_scales, curve_scales=curve_scales,
               curve_arousals=curve_arousals,
               dose_trials=args.dose_trials, curve_trials=args.curve_trials,
               baseline_trials=args.baseline_trials,
               nproc=nproc, wall_s=wall, n_trials=len(trials))

    with open(results_json, "w") as f:
        json.dump(dict(config=cfg, summary=summary, derived=derived,
                       trials=trials), f, indent=1)

    keys = ["kind", "scale", "a", "drive_pA", "kappa_v_pA", "kappa_s_pA",
            "kappa_s_scale", "seed", "choice", "rt_ms", "vip_stim", "vip_pre",
            "sst_stim", "sst_pre", "e1_stim", "e1_pre", "vip_frac", "sst_frac",
            "vip_spikes_per_cell", "sst_spikes_per_cell",
            "n_vip_spikes", "n_vip_cells", "n_sst_spikes", "n_sst_cells",
            "n_vip_total", "n_sst_total", "n_spikes_E", "mu_hz"]
    csv_path = f"results/exp3d_{args.tag}_trials.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(trials)

    _write_summary_md(out_md, cfg, summary, derived, wall)
    print(f"\nsaved {results_json}\nsaved {csv_path}\nsaved {out_md}")

    # ---- headline table -----------------------------------------------------
    print(f"\n{'k_S':>4} {'VIPdrv':>6} {'k_V':>5} {'n':>3} {'VIP':>6} "
          f"{'spk/c':>6} {'SST':>6} {'E1':>6} {'hit':>5}")
    for r in sorted([x for x in summary if abs(x["a"] - 5.0) < 1e-9],
                    key=lambda x: (x.get("kappa_s_scale", 1.0), x["drive_pA"])):
        print(f"{r.get('kappa_s_scale', 1.0):4.0f} {r['drive_pA']:6.0f} "
              f"{r['kappa_v_pA']:5.1f} {r['n']:3d} "
              f"{r['vip_stim']:6.2f} {r['vip_spikes_per_cell']:6.1f} "
              f"{r['sst_stim']:6.2f} {r['e1_stim']:6.2f} {r['hit']:5.2f}")
    base = derived.get("baseline")
    if base:
        print(f"\nbaseline a=0: VIP {base['vip_stim']:.2f} Hz, "
              f"{base['vip_spikes_per_cell']:.1f} spikes/cell, "
              f"SST {base['sst_stim']:.2f} Hz, hit {base['hit']:.2f}")
    print(f"\nANSWER: {derived['verdict']}")

    if not args.no_plot:
        import plot_kappa_sweep
        plot_kappa_sweep.make_figures(json.load(open(results_json)), out_png)
        print(f"saved {out_png}")

    return dict(summary=summary, derived=derived, config=cfg)


if __name__ == "__main__":
    main()
