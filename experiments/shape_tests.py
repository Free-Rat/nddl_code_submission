"""Declared shape tests (DECLARATION_final_shape_tests_2026-12-15.md).

Per seed: mean hit over the left / peak / right windows (model a levels).
Rise = peak-left, fall = peak-right; exact one-sided sign tests (zeros dropped).
"U resolved" only if both p < 0.05. Peak/right-window d' = 2 z(mean hit), with
bootstrap 95% CI over seeds, against paper-1's 0.98 / 0.26.

python experiments/shape_tests.py --tag final_e31 --ks 0.27 \
   --left 1.25,1.5 --peak 2.5,2.75,3,3.25,3.5,3.75 --right 4.5,4.75
"""
import argparse, csv
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import binomtest, norm

RES = Path(__file__).resolve().parents[1] / "results"
f = lambda s: [float(x) for x in s.split(",")]
ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True); ap.add_argument("--ks", type=float, required=True)
ap.add_argument("--left", type=lambda x: f(x) if x.strip() else [], required=True); ap.add_argument("--peak", type=lambda x: f(x) if x.strip() else [], required=True)
ap.add_argument("--right", type=lambda x: f(x) if x.strip() else [], required=True)
a = ap.parse_args()
H = defaultdict(dict)
for r in (x for t in a.tag.split(",") for x in csv.DictReader(open(RES / f"exp4_{t}_trials.csv"))):
    if abs(float(r["kappa_s_scale"]) - a.ks) < 1e-6:
        H[int(r["seed"])][round(float(r["a"]), 3)] = r["choice"] == "1"
seeds = sorted(H)
for nm, lv in (("left", a.left), ("peak", a.peak), ("right", a.right)):
    if not lv:
        raise SystemExit(f"{nm} window is empty -> test NOT TESTABLE (declaration rule); nothing reported")
def win(lv):
    miss = [x for x in lv if round(x, 3) not in H[seeds[0]]]
    assert not miss, f"levels not in data: {miss}"
    return np.array([[H[s][round(x, 3)] for x in lv] for s in seeds], float).mean(1)
L, P, R = win(a.left), win(a.peak), win(a.right)
out = [f"# Declared shape tests: {a.tag} (κ_S {a.ks}, n = {len(seeds)} seeds)", "",
       f"Windows (a): left {a.left}, peak {a.peak}, right {a.right}", "",
       f"Mean hit: left {L.mean():.3f}, peak {P.mean():.3f}, right {R.mean():.3f}", ""]
ok = []
for name, D in (("rise (peak − left)", P - L), ("fall (peak − right)", P - R)):
    pos, neg = int((D > 0).sum()), int((D < 0).sum())
    if pos + neg == 0:
        out.append(f"- {name}: all seeds tied -> NOT TESTABLE"); ok.append(False); continue
    p = binomtest(pos, pos + neg, 0.5, alternative="greater").pvalue
    ok.append(p < 0.05)
    out.append(f"- {name}: mean Δhit {D.mean():+.3f}; seeds + {pos} / − {neg} / 0 {len(D)-pos-neg}; "
               f"exact one-sided sign test p = {p:.3g} → {'PASS' if p < 0.05 else 'not significant'}")
out.append("")
out.append("**U resolved**" if all(ok) else
           ("**Falling arm not resolved at n=%d**" % len(seeds) if ok[0] else "**U not resolved (rise fails)**"))
rng = np.random.default_rng(0); n = len(seeds)
dp = lambda h, m: 2 * norm.ppf(np.clip(h, 0.5 / m, 1 - 0.5 / m))
for name, W, nl, ref in (("peak", P, len(a.peak), 0.98), ("right", R, len(a.right), 0.26)):
    bs = [dp(W[rng.integers(0, n, n)].mean(), n * nl) for _ in range(5000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    out.append(f"- {name}-window d′ = {dp(W.mean(), n*nl):.2f} [95% CI {lo:.2f}, {hi:.2f}] vs paper-1 {ref} "
               f"→ {'inside' if lo <= ref <= hi else 'outside'} CI")
txt = "\n".join(out); print(txt)
(RES / f"exp4_{a.tag.replace(',', '+')}_shape_tests.md").write_text(txt + "\n")
