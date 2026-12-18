"""Plot the preliminary arousal probe (PRELIM_RUN step 3).

Reads results/exp3c_<tag>_results.json (written by exp3c_arousal_probe.py)
and writes results/prelim_arousal_<tag>.png. No Brian2 needed.

Usage:
    python3 experiments/plot_prelim.py                     # tag = n60
    python3 experiments/plot_prelim.py --tag smoke
    python3 experiments/plot_prelim.py --tag n60 --out results/prelim_arousal.png
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", type=str, default="n60")
    ap.add_argument("--infile", type=str, default="",
                    help="default: results/exp3c_<tag>_results.json")
    ap.add_argument("--out", type=str, default="",
                    help="default: results/prelim_arousal_<tag>.png")
    ap.add_argument("--host-only", type=float, default=0.71,
                    help="bare-host hit reference (Phase II, n=24)")
    args = ap.parse_args()

    infile = args.infile or f"results/exp3c_{args.tag}_results.json"
    outfile = args.out or f"results/prelim_arousal_{args.tag}.png"

    with open(infile) as f:
        d = json.load(f)

    trials = [t for t in d["trials"] if "error" not in t]
    if not trials:
        raise SystemExit(f"no usable trials in {infile}")
    summary = d.get("summary") or []
    summary = sorted(summary, key=lambda s: s["a"])
    a = np.array([s["a"] for s in summary])
    if a.size == 0:
        raise SystemExit(f"no summary rows in {infile}")

    def col(key, sem_key):
        m = np.array([s[key] for s in summary], dtype=float)
        e = np.array([s.get(sem_key, 0.0) or 0.0 for s in summary], dtype=float)
        return m, e

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    mv, ev = col("vip_stim", "vip_stim_sem")
    ms, es = col("sst_stim", "sst_stim_sem")
    axes[0].errorbar(a, mv, yerr=ev, marker="o", capsize=3, label="VIP")
    axes[0].errorbar(a, ms, yerr=es, marker="s", capsize=3, label="SST")
    axes[0].set_xlabel("arousal (a.u.)")
    axes[0].set_ylabel("stimulus-window rate (Hz)")
    axes[0].set_title("VIP / SST rates vs arousal")
    axes[0].legend(frameon=False)
    for side in ("top", "right"):
        axes[0].spines[side].set_visible(False)

    hit = np.array([s["hit"] for s in summary], dtype=float)
    hit_e = np.array([s.get("hit_sem", 0.0) or 0.0 for s in summary], dtype=float)
    noch = np.array([s["no_choice"] for s in summary], dtype=float)
    noch_e = np.sqrt(np.maximum(noch * (1 - noch), 0) /
                     np.maximum([s["n"] for s in summary], 1))
    axes[1].errorbar(a, hit, yerr=hit_e, marker="o", capsize=3, label="hit")
    axes[1].errorbar(a, noch, yerr=noch_e, marker="s", capsize=3,
                     label="no-choice")
    axes[1].axhline(args.host_only, ls="--", lw=1, color="grey",
                    label=f"host only (Phase II, {args.host_only:.2f})")
    axes[1].set_ylim(-0.03, 1.03)
    axes[1].set_xlabel("arousal (a.u.)")
    axes[1].set_ylabel("fraction of trials")
    axes[1].set_title("Behaviour vs arousal")
    axes[1].legend(frameon=False)
    for side in ("top", "right"):
        axes[1].spines[side].set_visible(False)

    cfg = d.get("config", {})
    fig.suptitle(
        f"n={cfg.get('ntrials', '?')}/level, mu={cfg.get('mu_hz', '?')} Hz, "
        f"kappa_scale={cfg.get('kappa_scale', 1.0)}, "
        f"g_se={cfg.get('g_se_scale', 1.0)}, "
        f"sfa={'ON' if cfg.get('sfa_on', True) else 'OFF'}, "
        f"std={'ON' if cfg.get('std_on', True) else 'OFF'}",
        fontsize=9, color="0.35")
    fig.tight_layout()
    fig.savefig(outfile, dpi=150)
    print(f"saved {outfile}")

    # one-line machine-readable summary for the log
    print("a, hit, VIP, SST, E1")
    for s in summary:
        print(f"{s['a']:.1f}, {s['hit']:.2f}, {s['vip_stim']:.1f}, "
              f"{s['sst_stim']:.1f}, {s['e1_stim']:.1f}")


if __name__ == "__main__":
    main()
