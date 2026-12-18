"""Compare a re-simulated run with a stored run, trial by trial.

Trials are matched on (arm, kappa_S, arousal level, seed). A trial is fully
determined by its parameters and its seed, so a re-run with the same seeds on
the pinned package versions should reproduce the stored rows exactly.

Run from the package root:
    python experiments/compare_trials.py <new tag> <stored tag>
e.g.
    python experiments/compare_trials.py check_high final_e32c
which compares results/exp4_check_high_trials.csv with
results/exp4_final_e32c_trials.csv. The new run may be a subset of the stored
one (fewer seeds or levels). Exit status is 0 only if every trial is identical.
"""
import csv
import sys
from pathlib import Path

RES = Path(__file__).resolve().parents[1] / "results"
NUMERIC = ("rt_ms", "vip_stim", "sst_stim", "e1_stim", "n_spikes_E")


def key(r):
    return (r["arm"], round(float(r["kappa_s_scale"]), 4), round(float(r["a"]), 4), int(r["seed"]))


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    new_tag, old_tag = sys.argv[1:]
    old = {key(r): r for r in csv.DictReader(open(RES / f"exp4_{old_tag}_trials.csv"))}
    new = list(csv.DictReader(open(RES / f"exp4_{new_tag}_trials.csv")))
    missing = [key(r) for r in new if key(r) not in old]
    if missing:
        raise SystemExit(f"{len(missing)} re-simulated trials have no stored counterpart, e.g. {missing[0]}")
    exact = same_choice = 0
    worst = 0.0
    differing = []
    for r in new:
        o = old[key(r)]
        same_choice += r["choice"] == o["choice"]
        # cfg_idx is the position of the configuration within its own run
        identical = all(r[c] == o[c] for c in r if c != "cfg_idx")
        exact += identical
        if not identical:
            differing.append(key(r))
        for c in NUMERIC:
            if r[c] != "" and o[c] != "":
                worst = max(worst, abs(float(r[c]) - float(o[c])))
    n = len(new)
    print(f"{new_tag} vs {old_tag}: {n} trials compared")
    print(f"  identical rows      : {exact}/{n}")
    print(f"  same choice         : {same_choice}/{n}")
    print(f"  largest difference  : {worst:g}  (reaction time in ms, rates in Hz, spike count)")
    if differing:
        print("  first differing (arm, kappa_S, a, seed):", differing[:5])
    sys.exit(0 if exact == n else 1)


if __name__ == "__main__":
    main()
