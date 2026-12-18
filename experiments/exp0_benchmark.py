"""Phase 0 benchmark: wall-clock for a full decision-laden trial of the
host (numpy codegen), plus the compute projection for the Phase-IV sweep.

Runs the example's own task (2AFC coherence, coh=12.8%, 4 s trial) — the
heaviest realistic load (winning pool ramps to ~40 Hz).
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import brian2 as b2

import params as P
from model import build_network
from protocol import trial_readout

if __name__ == "__main__":
    P.runtime_config()  # dt=0.1 ms, numpy codegen
    cfg = P.host_config(
        dt=b2.defaultclock.dt,
        seed=1,
        stim="coherence",
        coh=12.8,
        record_spikes=False,
    )
    m = build_network(cfg)

    t0 = time.time()
    m.net.run(cfg.runtime, report="text")
    wall = time.time() - t0

    choice, rt = trial_readout(m.R1, m.R2, cfg.stim_on)
    _, r1 = m.R1.smooth_rate(window="flat", width=100 * b2.ms), None

    print("\n=== Phase 0 benchmark ===")
    print(f"sim duration      : {float(cfg.runtime/b2.second):.1f} s")
    print(f"wall clock        : {wall:.1f} s  (numpy codegen, 1 process)")
    print(f"spikes E (all {cfg.NE}) : {m.SME_all.num_spikes}")
    print(f"spikes I (all {cfg.NI}) : {m.SMI_all.num_spikes}")
    peak1 = float(m.R1.smooth_rate(window='flat', width=100*b2.ms).max() / b2.Hz)
    peak2 = float(m.R2.smooth_rate(window='flat', width=100*b2.ms).max() / b2.Hz)
    print(f"peak smoothed rate: pool1 {peak1:.1f} Hz, pool2 {peak2:.1f} Hz")
    print(f"readout           : choice={choice}, rt="
          f"{None if rt is None else rt/b2.ms:.0f} ms (expected: pool 1, "
          f"positive coherence)")
    # compute projection for the sweep: 13 arousal levels x 300 trials x 3 arms
    n_trials = 13 * 300 * 3
    print(f"\nsweep projection  : {n_trials} trials x {wall:.1f} s = "
          f"{n_trials*wall/3600:.1f} h serial, "
          f"{n_trials*wall/8/3600:.1f} h on 8 processes")
