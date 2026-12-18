"""Analyze the Stage B bounded-drive U screen (exp4).

Reads results/exp4_<tag>_results.json, computes d', paper-convention RT,
bootstrap confidence intervals, and inverted-U metrics, then writes a
figure and a metrics JSON.

The key quantities:
  U_d   = d'(peak) - 0.5*(d'(a_min) + d'(a_max))
          positive means the d' curve has an interior maximum.
  U_RT  = 0.5*(RT(a_min) + RT(a_max)) - RT(trough)
          positive means the RT curve has an interior minimum.
  U_quad: the same contrast evaluated at the vertex of a quadratic fit,
          which is less sensitive to the discrete grid.

A candidate U must have an interior d' peak and an **interior** SST minimum
at (nearly) the same arousal (an edge minimum means the brake has not turned
around at all).  `p_fall_paired` / `p_rise_paired` test the peak-vs-last and
first-vs-peak hit contrasts within trial (seeds are shared across arousal
levels).  With n=30 this is a screening criterion, not a final claim.

Audit changes (2026-12-14):
  * RT is no longer part of `aligned`.  The paper-convention RT is
    400 + 0.5*(hit*RT_hit + 1500*(1-hit)), i.e. dominated by the hit rate,
    so its trough is not independent evidence of the d' peak.  It is still
    reported (`trough_a`, `rt_aligned`), together with the trough of the
    mean RT on hit trials only (`rt_hit_trough_a`).
  * `sst_min_vs_neighbors`: paired (same-seed) SST differences between the
    minimum and each neighbouring level; `sst_min_resolved` is True only if
    both exceed 2 SEM.
  * `sst_order_violations`: pairs of levels in which SST is (paired-)
    indistinguishable but the decision-independent E1 rate (e1_early if
    recorded, else e1_stim — which is outcome-contaminated) or the hit
    rate differs significantly.  A non-empty list means the population SST
    rate does NOT explain performance at those levels.

Usage:
    python3 experiments/analyze_u_screen.py --tag stageB
"""
import argparse
import json
import os
import sys

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", type=str, default="stageB")
    ap.add_argument("--infile", type=str, default="",
                    help="default: results/exp4_<tag>_results.json")
    ap.add_argument("--out", type=str, default="",
                    help="default: results/exp4_<tag>_u_screen.png")
    ap.add_argument("--metrics-out", type=str, default="",
                    help="default: results/exp4_<tag>_u_metrics.json")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=12345)
    return ap.parse_args(argv)


def _dprime(hits, n, fas, n2):
    from scipy.stats import norm
    eps = 1.0 / (2.0 * max(n, n2, 1))
    hit = np.clip(np.asarray(hits, dtype=float) / max(n, 1), eps, 1 - eps)
    fa = np.clip(np.asarray(fas, dtype=float) / max(n2, 1), eps, 1 - eps)
    return norm.ppf(hit) - norm.ppf(fa)


def _stats(choices, rts):
    """Return hit, fa, d', RT_paper, RT_hit for one sample."""
    choices = np.asarray(choices, dtype=int)
    n = len(choices)
    hits = int(np.sum(choices == 1))
    noch = int(np.sum(choices == 0))
    hit = hits / n
    fa = noch / n
    dp = float(_dprime(hits, n, noch, n))
    rt_hits = [r for c, r in zip(choices, rts)
               if c == 1 and r is not None]
    rt_hit_row = float(np.sum(rt_hits)) / n if rt_hits else 0.0
    rt_fa_row = 1500.0 * fa
    rt_paper = 400.0 + 0.5 * (rt_hit_row + rt_fa_row)
    rt_hit = float(np.mean(rt_hits)) if rt_hits else np.nan
    return dict(hit=hit, fa=fa, dprime=dp, rt_paper=rt_paper,
                rt_hit=rt_hit, n=n, n_hits=len(rt_hits))


def _bootstrap(choices, rts, n_boot, rng):
    choices = np.asarray(choices, dtype=int)
    rts = np.asarray([np.nan if r is None else r for r in rts], dtype=float)
    n = len(choices)
    out = dict(dprime=np.empty(n_boot), rt_paper=np.empty(n_boot),
               rt_hit=np.empty(n_boot), hit=np.empty(n_boot),
               fa=np.empty(n_boot))
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        c = choices[idx]
        r = rts[idx]
        s = _stats(c, [None if np.isnan(x) else x for x in r])
        out["dprime"][b] = s["dprime"]
        out["rt_paper"][b] = s["rt_paper"]
        out["rt_hit"][b] = s["rt_hit"]
        out["hit"][b] = s["hit"]
        out["fa"][b] = s["fa"]
    return out


def _pq(v, q=5):
    v = v[np.isfinite(v)]
    if v.size == 0:
        return np.nan, np.nan
    return float(np.percentile(v, q)), float(np.percentile(v, 100 - q))


def _quadratic_vertex(a, y):
    """Return (vertex, interior, curvature) for a quadratic fit y(a)."""
    a = np.asarray(a, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(a) < 3 or not np.all(np.isfinite(y)):
        return np.nan, False, np.nan
    c2, c1, _ = np.polyfit(a, y, 2)
    if abs(c2) < 1e-12:
        return np.nan, False, c2
    v = -c1 / (2 * c2)
    interior = (a.min() < v < a.max())
    return float(v), bool(interior), float(c2)


def _metrics_for_config(rows, trials, cfg, n_boot, rng):
    """rows: summary rows for one config; trials: per-trial rows for one config."""
    rows = sorted(rows, key=lambda r: r["a"])
    a = np.array([r["a"] for r in rows], dtype=float)
    dp = np.array([r["dprime"] for r in rows], dtype=float)
    rt = np.array([r["rt_paper_ms"] for r in rows], dtype=float)
    vip = np.array([r["vip_stim"] for r in rows], dtype=float)
    sst = np.array([r["sst_stim"] for r in rows], dtype=float)
    e1 = np.array([r["e1_stim"] for r in rows], dtype=float)
    hit = np.array([r["hit"] for r in rows], dtype=float)
    noch = np.array([r["no_choice_rate"] for r in rows], dtype=float)
    # A point is saturated when the task is perfect (hit=1, no-choice=0).
    # d' is then clipped at the finite-sample ceiling, so a plateau there is
    # not evidence of a peak.  Keep the flag explicit.
    sat = np.array([bool(r["hit"] >= 0.999 and r["no_choice_rate"] <= 0.001)
                    for r in rows])

    # Bootstrap per arousal level.
    boot = {}
    g = {}
    for t in trials:
        if "error" in t:
            continue
        g.setdefault(round(float(t["a"]), 4), []).append(t)
    for ai, av in enumerate(a):
        rs = g.get(round(float(av), 4), [])
        if not rs:
            continue
        boot[round(float(av), 4)] = _bootstrap(
            [r["choice"] for r in rs],
            [r["rt_ms"] for r in rs],
            n_boot, rng)

    # Point estimates and bootstrap CIs per arousal.
    ci_dp = []
    ci_rt = []
    for av in a:
        b = boot.get(round(float(av), 4))
        if b is None:
            ci_dp.append((np.nan, np.nan))
            ci_rt.append((np.nan, np.nan))
            continue
        ci_dp.append(_pq(b["dprime"]))
        ci_rt.append(_pq(b["rt_paper"]))

    # Discrete U contrasts.
    i_peak = int(np.argmax(dp))
    i_trough = int(np.argmin(rt))
    i_sst_min = int(np.argmin(sst))
    u_d = float(dp[i_peak] - 0.5 * (dp[0] + dp[-1]))
    u_rt = float(0.5 * (rt[0] + rt[-1]) - rt[i_trough])
    sst_depth = float(0.5 * (sst[0] + sst[-1]) - sst[i_sst_min])

    # Quadratic versions.
    v_d, int_d, c2_d = _quadratic_vertex(a, dp)
    v_rt, int_rt, c2_rt = _quadratic_vertex(a, rt)
    if np.isfinite(v_d):
        u_d_quad = float(np.polyval(np.polyfit(a, dp, 2), v_d)
                         - 0.5 * (dp[0] + dp[-1]))
    else:
        u_d_quad = np.nan
    if np.isfinite(v_rt):
        u_rt_quad = float(0.5 * (rt[0] + rt[-1])
                          - np.polyval(np.polyfit(a, rt, 2), v_rt))
    else:
        u_rt_quad = np.nan

    # Bootstrap distributions of the discrete U contrasts.
    b_d = []
    b_rt = []
    for av in a:
        b = boot.get(round(float(av), 4))
        if b is not None:
            b_d.append(b["dprime"])
            b_rt.append(b["rt_paper"])
    if b_d:
        b_d = np.vstack(b_d)          # (n_a, n_boot)
        b_rt = np.vstack(b_rt)
        # Discrete contrast for each bootstrap sample, using the same
        # argmax/argmin rule as the point estimate.
        boot_u_d = np.empty(n_boot)
        boot_u_rt = np.empty(n_boot)
        for k in range(n_boot):
            row_d = b_d[:, k]
            row_rt = b_rt[:, k]
            boot_u_d[k] = row_d[np.argmax(row_d)] - 0.5 * (row_d[0] + row_d[-1])
            boot_u_rt[k] = 0.5 * (row_rt[0] + row_rt[-1]) - row_rt[np.argmin(row_rt)]
        u_d_lo, u_d_hi = _pq(boot_u_d)
        u_rt_lo, u_rt_hi = _pq(boot_u_rt)
    else:
        u_d_lo = u_d_hi = u_rt_lo = u_rt_hi = np.nan

    step = float(np.median(np.diff(a))) if len(a) > 1 else 1.0
    tol = max(step, 0.5)
    # The SST minimum must be INTERIOR: an edge minimum means the brake is
    # still monotone on the axis, i.e. the mechanism has not turned around.
    # (Previously an edge minimum at a=5 was accepted as 'aligned' whenever
    # the d' peak sat at a=4, because tol >= 1.0.)
    interior_sst_min = 0 < i_sst_min < len(a) - 1
    # RT is excluded from `align`: RT_paper is hit-dominated (see docstring).
    align = (interior_sst_min
             and abs(a[i_peak] - a[i_sst_min]) <= tol)
    rt_aligned = bool(abs(a[i_peak] - a[i_trough]) <= tol)
    rt_hit = np.array([np.nan if r.get("rt_hit_mean_ms") is None
                       else r["rt_hit_mean_ms"] for r in rows], dtype=float)
    rt_hit_trough_a = (float(a[int(np.nanargmin(rt_hit))])
                       if np.any(np.isfinite(rt_hit)) else np.nan)
    interior_peak = 0 < i_peak < len(a) - 1
    interior_trough = 0 < i_trough < len(a) - 1
    peak_saturated = bool(sat[i_peak])
    fall_non_saturated = bool(np.any((a > a[i_peak]) & (~sat)))
    genuine_u = bool(
        interior_peak and interior_sst_min and align
        and np.isfinite(u_d_lo) and u_d_lo > 0
        and not peak_saturated and fall_non_saturated and u_d > 0)

    # ---- paired test of the falling arm --------------------------------
    # Seeds are shared across arousal levels, so the peak-vs-last contrast
    # can be tested within trial (McNemar).  This is the contrast that has
    # repeatedly turned out to be a few-trial fluctuation.
    p_fall_paired = np.nan
    try:
        from scipy.stats import binomtest
        per_level = {av: {int(t["seed"]): (int(t["choice"]) == 1)
                          for t in rs}
                     for av, rs in g.items()}
        common = set.intersection(*[set(d) for d in per_level.values()]) \
            if per_level else set()
        k_peak = round(float(a[i_peak]), 4)
        k_last = round(float(a[-1]), 4)
        if len(common) >= 10 and k_peak in per_level and k_last in per_level:
            common = sorted(common)
            hp = np.array([per_level[k_peak][s] for s in common])
            hl = np.array([per_level[k_last][s] for s in common])
            b = int(np.sum(hp & ~hl))
            c = int(np.sum(~hp & hl))
            n_disc = b + c
            if n_disc > 0:
                p_fall_paired = float(
                    binomtest(min(b, c), n_disc, 0.5).pvalue)
    except Exception:
        p_fall_paired = np.nan

    # ---- paired rising arm, SST-minimum resolution, SST/E1 consistency --
    from scipy.stats import binomtest
    by_seed = {av: {int(t["seed"]): t for t in rs} for av, rs in g.items()}
    seeds_all = (sorted(set.intersection(*[set(d) for d in by_seed.values()]))
                 if by_seed else [])

    def _paired(av1, av2, field):
        """mean and SEM of field(av2) - field(av1) over shared seeds."""
        k1, k2 = round(float(av1), 4), round(float(av2), 4)
        d = [by_seed[k2][s].get(field) - by_seed[k1][s].get(field)
             for s in seeds_all
             if by_seed[k1][s].get(field) is not None
             and by_seed[k2][s].get(field) is not None]
        if len(d) < 3:
            return np.nan, np.nan
        d = np.asarray(d, dtype=float)
        return float(d.mean()), float(d.std(ddof=1) / np.sqrt(d.size))

    def _mcnemar(av1, av2):
        k1, k2 = round(float(av1), 4), round(float(av2), 4)
        h1 = np.array([int(by_seed[k1][s]["choice"]) == 1 for s in seeds_all])
        h2 = np.array([int(by_seed[k2][s]["choice"]) == 1 for s in seeds_all])
        b, c = int(np.sum(h1 & ~h2)), int(np.sum(~h1 & h2))
        p = float(binomtest(min(b, c), b + c, 0.5).pvalue) if b + c else 1.0
        return b, c, p

    p_rise_paired = np.nan
    if len(seeds_all) >= 10 and i_peak > 0:
        p_rise_paired = _mcnemar(a[0], a[i_peak])[2]

    sst_min_vs_neighbors = []
    sst_min_resolved = False
    if len(seeds_all) >= 10 and interior_sst_min:
        res = []
        for j in (i_sst_min - 1, i_sst_min + 1):
            m_, s_ = _paired(a[i_sst_min], a[j], "sst_stim")
            sst_min_vs_neighbors.append(dict(a=float(a[j]), diff=m_, sem=s_))
            res.append(np.isfinite(m_) and m_ > 2 * s_)
        sst_min_resolved = bool(all(res))

    e1_field = ("e1_early" if any(t.get("e1_early") is not None
                                  for t in trials) else "e1_stim")
    sst_order_violations = []
    if len(seeds_all) >= 10:
        for i in range(len(a)):
            for j in range(i + 1, len(a)):
                ds, ss = _paired(a[i], a[j], "sst_stim")
                if not (np.isfinite(ds) and abs(ds) < 2 * ss):
                    continue          # SST differs: not a matched pair
                de, se = _paired(a[i], a[j], e1_field)
                b, c, p = _mcnemar(a[i], a[j])
                if (np.isfinite(de) and abs(de) > 2 * se) or p < 0.05:
                    sst_order_violations.append(dict(
                        a1=float(a[i]), a2=float(a[j]),
                        d_sst=ds, d_sst_sem=ss,
                        d_e1=de, d_e1_sem=se, e1_field=e1_field,
                        hit_lost=b, hit_gained=c, p_hit=p))

    return dict(
        arm=str(cfg.get("arm", "")),
        kappa_s_scale=float(cfg["kappa_s_scale"]),
        g_vs_scale=float(cfg["g_vs_scale"]),
        g_vs_ns=float(cfg["g_vs_ns"]),
        kappa_v_pA=float(cfg.get("kappa_v_pA", 0.0)),
        mu_hz=float(cfg.get("mu_hz", 0.0)),
        g_se_scale=float(cfg.get("g_se_scale", 1.0)),
        tau_rec_ms=cfg.get("tau_rec_ms"),
        tau_ahp_vip_ms=cfg.get("tau_ahp_vip_ms"),
        readout_window_ms=float(cfg.get("readout_window_ms", 100.0)),
        config_label=str(cfg.get("config_label", "")),
        n=len(a), arousals=a.tolist(),
        dprime=dp.tolist(), dprime_ci=ci_dp,
        rt_paper=rt.tolist(), rt_paper_ci=ci_rt,
        vip=vip.tolist(), sst=sst.tolist(), e1=e1.tolist(),
        hit=hit.tolist(), no_choice=noch.tolist(),
        peak_a=float(a[i_peak]), peak_dprime=float(dp[i_peak]),
        trough_a=float(a[i_trough]), trough_rt=float(rt[i_trough]),
        sst_min_a=float(a[i_sst_min]), sst_min=float(sst[i_sst_min]),
        u_d=u_d, u_d_ci=[u_d_lo, u_d_hi],
        u_rt=u_rt, u_rt_ci=[u_rt_lo, u_rt_hi],
        u_d_quad=u_d_quad, u_rt_quad=u_rt_quad,
        quad_vertex_d=v_d, quad_vertex_rt=v_rt,
        quad_interior_d=int_d, quad_interior_rt=int_rt,
        sst_depth=sst_depth,
        saturated=sat.tolist(),
        interior_peak=bool(interior_peak),
        interior_trough=bool(interior_trough),
        interior_sst_min=bool(interior_sst_min),
        p_fall_paired=p_fall_paired,
        p_rise_paired=p_rise_paired,
        rt_aligned=rt_aligned,
        rt_hit=[None if not np.isfinite(x) else float(x) for x in rt_hit],
        rt_hit_trough_a=rt_hit_trough_a,
        sst_min_vs_neighbors=sst_min_vs_neighbors,
        sst_min_resolved=sst_min_resolved,
        sst_order_violations=sst_order_violations,
        aligned=bool(align),
        peak_saturated=peak_saturated,
        fall_non_saturated=fall_non_saturated,
        genuine_u=genuine_u,
    )


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def make_figures(metrics, cfg, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ks_vals = sorted({m["kappa_s_scale"] for m in metrics})
    gv_vals = sorted({m["g_vs_ns"] for m in metrics})
    colors = {ks: c for ks, c in zip(ks_vals, plt.cm.viridis(
        np.linspace(0.05, 0.9, max(len(ks_vals), 1))))}
    styles = {gv: s for gv, s in zip(gv_vals, ["-", "--", ":", "-."])}
    markers = {gv: m for gv, m in zip(gv_vals, ["o", "s", "^", "D"])}

    # Best *genuine* candidate: interior peak, aligned RT trough and SST
    # minimum, positive bootstrap U_d, not a saturated d' ceiling, and at
    # least one non-saturated point on the falling side.  This avoids the
    # failure mode where a monotonic rise to hit=1 looks like a U.
    genuine = [m for m in metrics if m.get("genuine_u")]
    non_sat_interior = [m for m in metrics
                        if m.get("interior_peak") and not m.get("peak_saturated")]
    if genuine:
        best = max(genuine, key=lambda m: m["u_d"])
        best_label = "best genuine U"
    elif non_sat_interior:
        best = max(non_sat_interior, key=lambda m: m["u_d"])
        best_label = "best non-saturated interior peak"
    else:
        best = max(metrics, key=lambda m: m["u_d"])
        best_label = "best by U_d (no genuine U)"

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.4))
    fig.subplots_adjust(hspace=0.32, wspace=0.26)

    # ---- A: d' vs arousal, all configs ----
    ax = axes[0, 0]
    for m in metrics:
        ax.errorbar(m["arousals"], m["dprime"],
                    yerr=np.array([
                        [m["dprime"][i] - m["dprime_ci"][i][0]
                         for i in range(len(m["arousals"]))],
                        [m["dprime_ci"][i][1] - m["dprime"][i]
                         for i in range(len(m["arousals"]))]
                    ]),
                    color=colors[m["kappa_s_scale"]],
                    ls=styles[m["g_vs_ns"]], marker=markers[m["g_vs_ns"]],
                    ms=3.5, lw=1.0, capsize=2, alpha=0.75)
    ax.axhline(0, color="0.4", lw=0.8, ls="--")
    ax.set(xlabel="arousal (a.u.)", ylabel="d'")
    ax.set_title("A  d' vs arousal (all configs)", loc="left", fontweight="bold")
    _style(ax)
    # legend: colors = kappa_S, styles = g_vs
    for ks in ks_vals:
        ax.plot([], [], color=colors[ks], lw=2,
                label=f"kappa_S {ks:.2f}")
    for gv in gv_vals:
        ax.plot([], [], color="0.3", ls=styles[gv],
                marker=markers[gv], ms=4, label=f"g_vs {gv:.1f} nS")
    ax.legend(frameon=False, fontsize=6.5, ncol=2, loc="best")

    # ---- B: RT vs arousal, all configs ----
    ax = axes[0, 1]
    for m in metrics:
        ax.plot(m["arousals"], m["rt_paper"], color=colors[m["kappa_s_scale"]],
                ls=styles[m["g_vs_ns"]], marker=markers[m["g_vs_ns"]],
                ms=3.5, lw=1.0, alpha=0.75)
    ax.set(xlabel="arousal (a.u.)", ylabel="RT paper convention (ms)")
    ax.set_title("B  RT vs arousal (all configs)", loc="left", fontweight="bold")
    _style(ax)

    # Candidate set for the mechanism panels: up to two genuine U configs
    # plus the kappa_S=0 control.  Avoid plotting the same curve twice.
    # kappa_S=0 control (since 2026-12-14 it keeps the tested g_vs; older
    # runs reset it to 1.5 nS — accept either).
    ref = next((m for m in metrics if m["kappa_s_scale"] == 0.0), None)
    plot_set = []
    if genuine:
        for m in sorted(genuine, key=lambda x: x["u_d"], reverse=True)[:2]:
            plot_set.append((m, "genuine U"))
    if all(m is not best for m, _ in plot_set):
        plot_set.append((best, best_label))
    if ref is not None and all(m is not ref for m, _ in plot_set):
        plot_set.append((ref, "kappa_S=0 control"))
    plot_colors = ["tab:blue", "tab:green", "tab:purple", "tab:orange"]
    plot_styles = ["-", "-", "-", "--"]

    # ---- C: E1 decision rate vs arousal, candidate(s) + control ----
    # VIP is common across configs (it is driven only by kappa_V, which is
    # fixed), so the informative continuous readout is the E1 population
    # rate: it shows the decision drive without d' clipping.
    ax = axes[0, 2]
    for i, (m, lab) in enumerate(plot_set):
        ax.plot(m["arousals"], m["e1"], marker="o", ms=4, lw=1.6,
                color=plot_colors[i % len(plot_colors)],
                ls=plot_styles[i % len(plot_styles)],
                label=f"{lab}: kS={m['kappa_s_scale']:.2f}, "
                      f"g_vs={m['g_vs_ns']:.1f}")
    ax.axhline(15, color="0.4", ls=":", lw=0.9, label="decision threshold 15 Hz")
    ax.set(xlabel="arousal (a.u.)", ylabel="E1 rate, stimulus (Hz)")
    ax.set_title("C  E1 decision rate vs arousal", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=7)
    _style(ax)

    # ---- D: SST vs arousal, candidate(s) + control ----
    ax = axes[1, 0]
    for i, (m, lab) in enumerate(plot_set):
        ax.plot(m["arousals"], m["sst"], marker="o", ms=4, lw=1.6,
                color=plot_colors[i % len(plot_colors)],
                ls=plot_styles[i % len(plot_styles)],
                label=f"{lab}: kS={m['kappa_s_scale']:.2f}, "
                      f"g_vs={m['g_vs_ns']:.1f}")
    ax.set(xlabel="arousal (a.u.)", ylabel="SST rate, stimulus (Hz)")
    ax.set_title("D  SST vs arousal (the brake)", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=7)
    _style(ax)

    # ---- E: phase diagram of U_d over (kappa_S, g_vs) ----
    ax = axes[1, 1]
    # Keep these 1-D.  A (1, 4) array is interpreted by Matplotlib as a
    # single RGBA colour, which crashes when n_configs == 4.
    X = np.array([m["kappa_s_scale"] for m in metrics], dtype=float)
    Y = np.array([m["g_vs_ns"] for m in metrics], dtype=float)
    Z = np.array([m["u_d"] for m in metrics], dtype=float)
    # Use a scatter with color; a true heatmap needs a complete grid.
    zmin = min(-1.0, float(np.nanmin(Z)))
    zmax = max(1.0, float(np.nanmax(Z)))
    sc = ax.scatter(X, Y, c=Z, cmap="RdBu_r", vmin=zmin, vmax=zmax,
                    s=140, edgecolor="k", linewidth=0.5)
    for m in metrics:
        if m.get("peak_saturated"):
            ax.scatter([m["kappa_s_scale"]], [m["g_vs_ns"]], marker="x",
                       s=90, color="k", linewidth=2)
        ax.annotate(f"{m['peak_a']:.1f}", (m["kappa_s_scale"], m["g_vs_ns"]),
                    ha="center", va="center", fontsize=6, color="black",
                    bbox=dict(boxstyle="round,pad=0.08", fc="white",
                              ec="none", alpha=0.75))
    plt.colorbar(sc, ax=ax, label="U_d")
    ax.set(xlabel="kappa_S scale", ylabel="g_vs (nS)")
    ax.set_title("E  U_d phase diagram (label = peak a; X = saturated)",
                 loc="left", fontweight="bold")
    _style(ax)

    # ---- F: reference paper curve ----
    ax = axes[1, 2]
    try:
        paper = np.load(os.path.join(REPO_ROOT, "provided-code",
                                     "fig3EF_results.npz"))
        mask = ((paper["E"] >= 0.30) & (paper["E"] <= 0.52))
        ax.plot(paper["E"][mask], paper["dprime"][mask], "o-", ms=3, lw=1.2,
                color="0.2", label="paper d'")
        ax.set(xlabel="paper arousal E", ylabel="paper d'")
        ax.set_title("F  Paper-1 Fig 3E (plotted window)", loc="left",
                     fontweight="bold")
        ax.text(0.03, 0.05,
                "full simulation E=0.25-0.60\nhas negative d' tails\n"
                "outside the plotted window",
                transform=ax.transAxes, fontsize=6.5, color="0.4", va="bottom")
        ax.legend(frameon=False, fontsize=7)
    except Exception:
        ax.text(0.5, 0.5, "paper reference not found", ha="center",
                va="center", transform=ax.transAxes)
    _style(ax)

    verdict = (f"{best_label}: U_d={best['u_d']:.2f} "
               f"[{best['u_d_ci'][0]:.2f},{best['u_d_ci'][1]:.2f}] "
               f"at kS={best['kappa_s_scale']:.2f}, "
               f"g_vs={best['g_vs_ns']:.1f} nS; "
               f"peak a={best['peak_a']:.1f}, RT trough a={best['trough_a']:.1f}, "
               f"SST min a={best['sst_min_a']:.1f}; "
               f"{len(genuine)} genuine U config(s)")
    kv_scale = float(cfg.get("kappa_v_scale", 0))
    fig.suptitle(
        f"Stage B drive screen | mu={cfg.get('mu', '?')} Hz, "
        f"kV scale={kv_scale:.2f} "
        f"({kv_scale*20:.1f} pA/unit, {kv_scale*100:.0f} pA at a=5), "
        f"n={cfg.get('ntrials', '?')}/condition\n{verdict}",
        fontsize=9.5, color="0.2")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_png, dpi=160)
    out_pdf = out_png[:-4] + ".pdf" if out_png.endswith(".png") else out_png + ".pdf"
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"saved {out_png}\nsaved {out_pdf}")


def make_calibration_figure(metrics, cfg, out_png):
    """Faceted calibration view: d' and hit vs arousal for each config.

    The blue band is the paper's d' range; the orange band is the paper's
    hit range.  A green subplot title means the config is in the paper's
    operating regime (low/high hit ~0.4-0.6, peak hit ~0.6-0.8).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    try:
        paper = np.load(os.path.join(REPO_ROOT, "provided-code",
                                     "fig3EF_results.npz"))
        # Fig 3E plots only the central arousal window (E ~ 0.30-0.52).
        # The full simulation extends to E=0.25-0.60 and has negative d'
        # tails there; those tails are not in the published figure.
        mask = ((paper["E"] >= 0.30) & (paper["E"] <= 0.52))
        dp_min = float(paper["dprime"][mask].min())
        dp_max = float(paper["dprime"][mask].max())
        hit_min = float(paper["hit"][mask].min())
        hit_max = float(paper["hit"][mask].max())
    except Exception:
        dp_min, dp_max = 0.14, 0.98
        hit_min, hit_max = 0.53, 0.69

    n = len(metrics)
    ncols = min(4, max(n, 1))
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.2 * nrows),
                             squeeze=False)

    for i, m in enumerate(metrics):
        ax = axes[i // ncols][i % ncols]
        a = np.asarray(m["arousals"], dtype=float)
        dp = np.asarray(m["dprime"], dtype=float)
        hit = np.asarray(m["hit"], dtype=float)
        ax.plot(a, dp, "o-", color="tab:blue", ms=4, lw=1.4, label="d'")
        ax.axhspan(dp_min, dp_max, color="tab:blue", alpha=0.08)
        ax.axhline(0, color="0.5", ls="--", lw=0.8)
        ax.set_ylim(min(-2.0, float(np.nanmin(dp)) - 0.2),
                    max(2.0, float(np.nanmax(dp)) + 0.2))
        ax.set_xlabel("arousal (a.u.)")
        ax.set_ylabel("d'", color="tab:blue")
        ax.tick_params(axis="y", colors="tab:blue")
        _style(ax)

        ax2 = ax.twinx()
        ax2.plot(a, hit, "s--", color="tab:orange", ms=3.5, lw=1.1, alpha=0.8,
                 label="hit")
        ax2.axhspan(hit_min, hit_max, color="tab:orange", alpha=0.08)
        ax2.set_ylim(0, 1)
        ax2.set_ylabel("hit rate", color="tab:orange")
        ax2.tick_params(axis="y", colors="tab:orange")
        for side in ("top",):
            ax2.spines[side].set_visible(False)

        ilow, ihigh = 0, len(a) - 1
        ipeak = int(np.argmax(dp))
        # Paper Fig 3E plotted window: low/high hit ~0.53-0.55,
        # peak hit ~0.69.  Allow a small tolerance.
        ok = (0.50 <= hit[ilow] <= 0.60 and 0.50 <= hit[ihigh] <= 0.60
              and 0.62 <= hit[ipeak] <= 0.75)
        color = "tab:green" if ok else "tab:red"
        label = m.get("config_label", "")
        ax.set_title(label, loc="left", fontsize=7.5, color=color,
                     fontweight="bold")
        ax.text(0.02, 0.96,
                f"hit {hit[ilow]:.2f}/{hit[ipeak]:.2f}/{hit[ihigh]:.2f}\n"
                f"d' {np.nanmin(dp):.2f}..{np.nanmax(dp):.2f}",
                transform=ax.transAxes, fontsize=6.5, va="top")

    for j in range(n, nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")

    fig.suptitle(
        "Calibration: blue = paper Fig 3E d' range (E=0.30-0.52), "
        "orange = paper hit range; green title = in the paper's operating regime",
        fontsize=9.5, color="0.2")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_png, dpi=160)
    fig.savefig(out_png[:-4] + ".pdf")
    plt.close(fig)
    print(f"saved {out_png}\nsaved {out_png[:-4] + '.pdf'}")


def main(argv=None):
    args = parse_args(argv)
    infile = args.infile or f"results/exp4_{args.tag}_results.json"
    out_png = args.out or f"results/exp4_{args.tag}_u_screen.png"
    metrics_out = args.metrics_out or f"results/exp4_{args.tag}_u_metrics.json"

    with open(infile) as f:
        d = json.load(f)
    summary = d["summary"]
    trials = d["trials"]
    cfg = d["config"]

    # group summary rows and trials by config index
    rows_by_cfg = {}
    for r in summary:
        rows_by_cfg.setdefault(int(r["cfg_idx"]), []).append(r)
    trials_by_cfg = {}
    for t in trials:
        if "error" in t:
            continue
        trials_by_cfg.setdefault(int(t["cfg_idx"]), []).append(t)

    rng = np.random.default_rng(args.seed)
    metrics = []
    for ci in sorted(rows_by_cfg):
        rows = rows_by_cfg[ci]
        if not rows:
            continue
        # config metadata is in each row
        cfg_row = dict(rows[0])
        metrics.append(_metrics_for_config(
            rows, trials_by_cfg.get(ci, []), cfg_row, args.n_boot, rng))

    with open(metrics_out, "w") as f:
        json.dump(dict(config=cfg, metrics=metrics), f, indent=1)
    print(f"saved {metrics_out}")

    outer = {(m.get("arm", ""),
              round(m.get("mu_hz", 0.0), 3),
              round(m.get("g_se_scale", 1.0), 3),
              m.get("tau_rec_ms"),
              m.get("tau_ahp_vip_ms"),
              round(m.get("readout_window_ms", 100.0), 1),
              round(m.get("kappa_v_pA", 0.0), 2)) for m in metrics}
    if len(outer) > 1:
        cal_out = (out_png[:-4] + "_calibration.png"
                   if out_png.endswith(".png") else out_png + "_calibration.png")
        make_calibration_figure(metrics, cfg, cal_out)
        best = max(metrics, key=lambda m: (bool(m.get("genuine_u")), m["u_d"]))
        make_figures([best], cfg, out_png)
    else:
        make_figures(metrics, cfg, out_png)

    # print headline ranking
    print("\nrank by U_d (interior d' peak):")
    for m in sorted(metrics, key=lambda x: x["u_d"], reverse=True):
        print(f"  {m.get('config_label', ''):<40} "
              f"U_d={m['u_d']:+.2f} [{m['u_d_ci'][0]:+.2f},"
              f"{m['u_d_ci'][1]:+.2f}]  peak_a={m['peak_a']:.1f}  "
              f"U_RT={m['u_rt']:+.0f}  trough_a={m['trough_a']:.1f}  "
              f"SST_min_a={m['sst_min_a']:.1f}  "
              f"sst_int={m.get('interior_sst_min')}  "
              f"p_fall={m.get('p_fall_paired')}  "
              f"p_rise={m.get('p_rise_paired')}  "
              f"sst_min_resolved={m.get('sst_min_resolved')}  "
              f"rt_hit_trough_a={m.get('rt_hit_trough_a')}  "
              f"n_sst_violations={len(m.get('sst_order_violations', []))}  "
              f"aligned={m['aligned']}  "
              f"genuine={m['genuine_u']}  peak_sat={m['peak_saturated']}  "
              f"fall_non_sat={m['fall_non_saturated']}")

    return dict(metrics=metrics)


if __name__ == "__main__":
    main()
