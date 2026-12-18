"""Behaviour-independent mapping of paper-1's arousal axis E onto model a.

Paper-1 never defines how its E maps onto our arousal coordinate a, so any
pointwise d' comparison needs a mapping chosen WITHOUT looking at behaviour.
This script uses the SST trajectory, the variable both models share:

  * paper SST(E) comes analytically from provided-code/ddl_model.py:
      drive = 0.1 E + 0.36 (neurom 0.10 + 0.26), Rvip = min(50 drive, 20),
      Rsst = 20 (-0.1 Rvip + 2 drive) + 32.
    SST falls until the VIP cap (E = 0.40, the paper's d' peak), then rises.
  * model SST(a) is the trial-mean stimulus-window SST rate.
  * Mapping: piecewise in SST "phase". On the falling side, the fraction of
    the dip completed (paper: E 0.25 -> 0.40; model: a_min_left -> a_SSTmin).
    On the rising side, the fraction of the rebound (paper: 0.40 -> 0.60;
    model: a_SSTmin -> a_max).

The endpoints of the paper's simulated axis (0.25, 0.60) are themselves
arbitrary, so this is ONE declared mapping, not a validated one. Its value is
that it is fixed before any behaviour is compared.

Usage:  python experiments/paper_sst_map.py --tag u_confirm [--tag ...]
Writes results/exp4_<tag>_paper_sst_map.md
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
NPZ = ROOT / "provided-code" / "fig3EF_results.npz"
WINDOW = (0.30, 0.40, 0.52)   # paper Fig. 3E plotted window: left, peak, right


def paper_sst(E):
    drive = 0.1 * np.asarray(E, float) + 0.36
    rvip = np.minimum(50.0 * drive, 20.0)
    return np.maximum(20.0 * (-0.1 * rvip + 2.0 * drive) + 32.0, 0.0)


def dprime(hit, n):
    h = np.clip(hit, 0.5 / n, 1 - 0.5 / n)
    return 2.0 * norm.ppf(h)


def load_model(tag, config_filter=None):
    groups = load_groups(tag)
    return _summarise(groups, config_filter)


def load_groups(tag):
    rows = list(csv.DictReader(open(RES / f"exp4_{tag}_trials.csv")))
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        key = (f"{r['arm']} kS={float(r['kappa_s_scale']):g} "
               f"gvs={float(r['g_vs_ns']):.2f} kV={float(r['kappa_v_pA'])*5:.0f}pA@a5 "
               f"gse={r['g_se_scale']} mu={r['mu_hz']}"
               + (f" sig={float(r['sigma_hz']):g}" if r.get("sigma_hz") not in (None, "", "0", "0.0") else "")
               + (f" sstT={r['sst_target']}" if r.get("sst_target") not in
                  (None, "", "selective") else ""))
        groups[key][float(r["a"])].append(r)
    return groups


def _summarise(groups, config_filter=None):
    out = {}
    for key, by_a in groups.items():
        if config_filter and config_filter not in key:
            continue
        a = np.array(sorted(by_a))
        sst = np.array([np.mean([float(x["sst_stim"]) for x in by_a[v]]) for v in a])
        hit = np.array([np.mean([x["choice"] in ("1", "1.0") for x in by_a[v]])
                        for v in a])
        n = np.array([len(by_a[v]) for v in a])
        out[key] = (a, sst, hit, n)
    return out


def load_rates(tag, cols=("vip_stim", "sst_stim", "e1_stim")):
    """Per-config, per-level mean and SEM of the given rate columns, keyed
    exactly like load_model."""
    groups = load_groups(tag)
    out = {}
    for key, by_a in groups.items():
        a = np.array(sorted(by_a))
        d = {}
        for c in cols:
            v = [[float(x[c]) for x in by_a[l]] for l in a]
            d[c] = (np.array([np.mean(x) for x in v]),
                    np.array([np.std(x) / np.sqrt(len(x)) for x in v]))
        out[key] = (a, d)
    return out


def phase_paper(E):
    s0, smin, s1 = paper_sst(0.25), paper_sst(0.40), paper_sst(0.60)
    s = paper_sst(E)
    return (s0 - s) / (s0 - smin) if E <= 0.40 else 1.0 + (s - smin) / (s1 - smin)


def a_for_phase(ph, a, sst):
    """Model a whose SST phase equals ph (linear interpolation on each arm)."""
    i_min = int(np.argmin(sst))
    if ph <= 1.0:
        aa, ss = a[: i_min + 1], sst[: i_min + 1]
        target = ss[0] - ph * (ss[0] - ss[-1])
        # SST is (nearly) monotone falling here; interpolate on reversed arrays
        order = np.argsort(ss)
        return float(np.interp(target, ss[order], aa[order]))
    aa, ss = a[i_min:], sst[i_min:]
    if len(aa) < 2 or ss[-1] <= ss[0]:
        return float("nan")   # no rebound in the model: right side unmappable
    target = ss[0] + (ph - 1.0) * (ss[-1] - ss[0])
    order = np.argsort(ss)
    return float(np.interp(target, ss[order], aa[order]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", action="append", required=True)
    ap.add_argument("--config", default=None, help="substring filter on config label")
    args = ap.parse_args()
    pd = np.load(NPZ)
    for tag in args.tag:
        lines = [f"# Paper-window SST-phase mapping — `{tag}`", "",
                 "Behaviour-independent mapping (see the script docstring). "
                 "The paper's SST and behaviour are computed from "
                 "`provided-code/`; the model's from the trials CSV.", ""]
        for key, (a, sst, hit, n) in load_model(tag, args.config).items():
            lines += [f"## Config `{key}`", "",
                      f"Model SST range: {sst[0]:.2f} → min {sst.min():.2f} "
                      f"(a={a[np.argmin(sst)]:g}) → {sst[-1]:.2f} Hz; "
                      f"paper: {paper_sst(0.25):.2f} → {paper_sst(0.40):.2f} → "
                      f"{paper_sst(0.60):.2f} Hz.", "",
                      "| paper E | paper SST | paper hit | paper d′ | mapped a | "
                      "model hit (interp) | model d′ |",
                      "|---:|---:|---:|---:|---:|---:|---:|"]
            for E in WINDOW:
                j = int(np.argmin(np.abs(pd["E"] - E)))
                am = a_for_phase(phase_paper(E), a, sst)
                if np.isnan(am):
                    mh, md = float("nan"), float("nan")
                else:
                    mh = float(np.interp(am, a, hit))
                    md = float(dprime(mh, int(np.median(n))))
                lines.append(f"| {E:.2f} | {paper_sst(E):.2f} | {pd['hit'][j]:.3f} | "
                             f"{pd['dprime'][j]:.3f} | {am:.2f} | {mh:.3f} | {md:.3f} |")
            lines.append("")
        p = RES / f"exp4_{tag}_paper_sst_map.md"
        p.write_text("\n".join(lines) + "\n")
        print("\n".join(lines))


if __name__ == "__main__":
    main()
