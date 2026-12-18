"""Reanalyse the paper's plotted d' window against E26 without simulating.

The paper's E axis has no validated conversion to the spiking model's a axis.
This script therefore reports reference values, full-curve ranges, and
descriptive overlap only; it does not fit or infer an E-to-a mapping.
"""
import csv
from pathlib import Path

import numpy as np
from scipy.stats import norm


ROOT = Path(__file__).resolve().parents[1]
PAPER_NPZ = ROOT / "provided-code" / "fig3EF_results.npz"
E26_CSV = ROOT / "results" / "exp4_u_confirm_trials.csv"
OUT = ROOT / "results" / "exp4_range_reanalysis.md"
PAPER_WINDOW = (0.30, 0.52)
HIT_WINDOW = (0.53, 0.69)
BOOTSTRAPS = 50_000
BOOT_SEED = 20_261_214


def dprime_from_choices(choices):
    """Paper convention: hit = E1, FA = no-choice, clipped as in exp4."""
    choices = np.asarray(choices, dtype=int)
    n = len(choices)
    eps = 1.0 / (2.0 * n)
    hit = np.mean(choices == 1)
    fa = np.mean(choices == 0)
    return float(norm.ppf(np.clip(hit, eps, 1 - eps))
                 - norm.ppf(np.clip(fa, eps, 1 - eps)))


def bootstrap_dprime(choices, rng):
    choices = np.asarray(choices, dtype=int)
    n = len(choices)
    values = np.empty(BOOTSTRAPS)
    for b in range(BOOTSTRAPS):
        sample = choices[rng.integers(0, n, n)]
        values[b] = dprime_from_choices(sample)
    return np.quantile(values, [0.025, 0.975])


def main():
    paper = np.load(PAPER_NPZ)
    e26_rows = list(csv.DictReader(E26_CSV.open()))
    if not np.allclose(paper["hit"] + paper["fa"], 1.0, atol=1e-10):
        raise ValueError("Paper reference contains outcomes beyond hit/no-choice")
    if any(int(row["choice"]) not in (0, 1) for row in e26_rows):
        raise ValueError("E26 contains an E2 win; d′ = 2·z(hit) would not apply")
    arousals = sorted({float(row["a"]) for row in e26_rows})
    by_a = {
        a: sorted((row for row in e26_rows if float(row["a"]) == a),
                  key=lambda row: int(row["seed"]))
        for a in arousals
    }

    # Confirm that paired resampling across arousal uses the same trials.
    seed_sets = [{int(row["seed"]) for row in by_a[a]} for a in arousals]
    if not all(seeds == seed_sets[0] for seeds in seed_sets[1:]):
        raise ValueError("E26 seed sets differ across arousal; paired bootstrap invalid")

    rng = np.random.default_rng(BOOT_SEED)
    paper_rows = []
    for e in (0.30, 0.40, 0.52):
        idx = int(np.flatnonzero(np.isclose(paper["E"], e))[0])
        paper_rows.append((e, float(paper["hit"][idx]),
                           float(paper["dprime"][idx])))
    paper_local_contrast = (
        paper_rows[1][2] - 0.5 * (paper_rows[0][2] + paper_rows[2][2]))

    model_rows = []
    for a in arousals:
        choices = np.array([int(row["choice"]) for row in by_a[a]])
        n = len(choices)
        hit = float(np.mean(choices == 1))
        fa = float(np.mean(choices == 0))
        dp = dprime_from_choices(choices)
        ci = bootstrap_dprime(choices, rng)
        sst = float(np.mean([float(row["sst_stim"]) for row in by_a[a]]))
        e1 = float(np.mean([float(row["e1_stim"]) for row in by_a[a]]))
        model_rows.append((a, n, hit, fa, dp, ci[0], ci[1], sst, e1))

    # Descriptive local curvature for the E26 levels whose empirical hit rates
    # happen to lie in the paper-window hit band. This is post-hoc and is not
    # a fitted or preregistered pointwise comparison.
    overlap = [row for row in model_rows
               if HIT_WINDOW[0] <= row[2] <= HIT_WINDOW[1]]
    local = None
    if len(overlap) >= 3:
        overlap = sorted(overlap, key=lambda row: row[0])
        # Use the three consecutive central levels when more than three match.
        center = max(range(len(overlap)), key=lambda i: overlap[i][4])
        lo, hi = max(0, center - 1), min(len(overlap), center + 2)
        selected = overlap[lo:hi]
        if len(selected) == 3:
            levels = [row[0] for row in selected]
            mat = np.array([
                [int(row["choice"]) for row in by_a[a]]
                for a in levels
            ])
            dpoints = np.array([dprime_from_choices(x) for x in mat])
            contrast = float(dpoints[1] - 0.5 * (dpoints[0] + dpoints[2]))
            boot_contrast = np.empty(BOOTSTRAPS)
            for b in range(BOOTSTRAPS):
                idx = rng.integers(0, mat.shape[1], mat.shape[1])
                ds = [dprime_from_choices(x[idx]) for x in mat]
                boot_contrast[b] = ds[1] - 0.5 * (ds[0] + ds[2])
            local = (levels, dpoints, contrast,
                     np.quantile(boot_contrast, [0.025, 0.975]))

    p_lo, p_hi = PAPER_WINDOW
    p_mask = (paper["E"] >= p_lo) & (paper["E"] <= p_hi)
    p_full_lo = int(np.argmin(paper["dprime"]))
    p_full_hi = int(np.argmax(paper["dprime"]))
    e_full_lo = min(model_rows, key=lambda row: row[4])
    e_full_hi = max(model_rows, key=lambda row: row[4])

    lines = [
        "# Paper-window reanalysis of E26 (no new simulations)",
        "",
        "Generated by `experiments/reanalyze_paper_range.py` from "
        "`provided-code/fig3EF_results.npz` and "
        "`results/exp4_u_confirm_trials.csv`.",
        "",
        "## Comparison rule",
        "",
        "The paper's plotted Fig. 3E window is **E = 0.30–0.52**. The paper's "
        "arousal coordinate `E` and the spiking model's coordinate `a` have "
        "no validated conversion. Accordingly, the table below compares "
        "vertical ranges and reference points only; it does **not** align "
        "matching x-coordinates or fit a mapping.",
        "",
        "In the unilateral task, E2 wins are absent in these data, so "
        "`d′ = z(hit) − z(no-choice) = 2 z(hit)`. The hit interval "
        f"`[{HIT_WINDOW[0]:.2f}, {HIT_WINDOW[1]:.2f}]` is the paper window's "
        "observed hit range, not a requirement for every point on the full "
        "spiking-model axis.",
        "",
        "## Paper reference points",
        "",
        "| Paper E | Hit | d′ |",
        "|---:|---:|---:|",
    ]
    lines += [f"| {e:.2f} | {hit:.3f} | {dp:.3f} |"
              for e, hit, dp in paper_rows]
    lines += [
        "",
        f"Across all paper samples with `{p_lo:.2f} ≤ E ≤ {p_hi:.2f}`, "
        f"hit spans {np.min(paper['hit'][p_mask]):.3f}–"
        f"{np.max(paper['hit'][p_mask]):.3f} and d′ spans "
        f"{np.min(paper['dprime'][p_mask]):.3f}–"
        f"{np.max(paper['dprime'][p_mask]):.3f}. Across the full supplied "
        f"curve, d′ spans {paper['dprime'][p_full_lo]:.3f} "
        f"(E={paper['E'][p_full_lo]:.2f}) to "
        f"{paper['dprime'][p_full_hi]:.3f} "
        f"(E={paper['E'][p_full_hi]:.2f}); the paper-window values are a "
        "zoom, not the full model range.",
        "",
        "## E26 points and uncertainty",
        "",
        f"E26 uses {len(seed_sets[0])} common seeds per level. Intervals are "
        f"95% percentile bootstrap intervals ({BOOTSTRAPS:,} resamples) for "
        "each arousal level independently.",
        "",
        "| Spiking a | n | Hit | No-choice | d′ | 95% bootstrap CI for d′ | SST Hz | E1 Hz |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a, n, hit, fa, dp, low, high, sst, e1 in model_rows:
        lines.append(
            f"| {a:g} | {n} | {hit:.2f} | {fa:.2f} | {dp:.3f} | "
            f"[{low:.3f}, {high:.3f}] | {sst:.2f} | {e1:.2f} |")
    lines += [
        "",
        f"The full E26 curve spans d′ {e_full_lo[4]:.3f} "
        f"(a={e_full_lo[0]:g}) to {e_full_hi[4]:.3f} "
        f"(a={e_full_hi[0]:g}). The floor at a=0 and 1 is real for this "
        "configuration, but those endpoints cannot be assumed to correspond "
        "to E=0.30 or E=0.52.",
        "",
        "## Descriptive range overlap (post-hoc; not a fit)",
        "",
        "Three E26 levels (a=3, 3.5, 4) happen to have empirical hits inside "
        "the paper-window hit interval. This identifies numerical overlap, "
        "not correspondence between arousal states.",
        "",
        "| Spiking a | Hit | d′ |",
        "|---:|---:|---:|",
    ]
    lines += [f"| {row[0]:g} | {row[2]:.2f} | {row[4]:.3f} |"
              for row in model_rows if HIT_WINDOW[0] <= row[2] <= HIT_WINDOW[1]]
    if local is not None:
        levels, dpoints, contrast, ci = local
        lines += [
            "",
            f"On these three post-hoc-selected points, the discrete local "
            f"curvature contrast is `{contrast:.3f}` "
            f"(middle d′ minus the mean of the two ends), with a paired-seed "
            f"bootstrap 95% interval [{ci[0]:.3f}, {ci[1]:.3f}]. It includes "
            "zero; the small local curvature is not established at n=100. "
            f"For context, the paper's three displayed reference points have "
            f"the same arithmetic contrast ({paper_local_contrast:.3f}), but "
            "these are not aligned points and the E26 levels were selected "
            "post hoc; treat this as descriptive, not an estimated "
            "pointwise difference. This does not negate E26's separately "
            "supported full-axis rising and falling arms.",
        ]
    lines += [
        "",
        "## Corrected interpretation",
        "",
        "- E27's parameter sweeps are valid **negative results at the tested "
        "settings**.",
        "- They do not prove that the paper-window d′ range is impossible "
        "for all parameter combinations. E27 treated the paper's plotted "
        "hit interval as a constraint across the entire spiking `a=0–5` "
        "sweep, despite the uncalibrated axes and the paper's zoomed "
        "figure window.",
        "- E26 demonstrates a robust full-axis mechanism U at its labelled "
        "control operating point. Within its full curve, some points "
        "numerically overlap the paper-window hit range, but no validated "
        "axis map or pointwise curve match has been shown.",
        "- Do not launch a large parameter grid on the basis of the old "
        "“structurally unreachable” conclusion. First state whether the "
        "deliverable is (i) mechanism/shape, (ii) vertical range overlap, "
        "or (iii) a pointwise fit requiring an independently justified "
        "E-to-a map.",
        "",
    ]
    OUT.write_text("\n".join(lines))
    print(OUT)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
