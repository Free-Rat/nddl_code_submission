# Spiking VIP–SST model of the arousal inverted U

Code, simulation output and analysis scripts for the report
*"An inverted-U arousal curve from spiking VIP and SST interneurons without a firing-rate cap"*.

## Contents

- `model.py`, `params.py`, `protocol.py` — Wang (2002) decision network, VIP/SST layer, readout.
- `experiments/` — simulation, analysis and plotting scripts.
- `results/` — per-trial CSVs/JSON, summaries and logs.
- `provided-code/` — Python translation of the published rate model.
- `report_figures/` — Figures 1–3 of the report.
- `environment.yml` — Conda environment.

## Setup

```bash
conda env create -f environment.yml
conda activate nddl
```

Run from this folder.

## Reproduce the analysis (no simulation)

```bash
python experiments/make_report_figures.py

python experiments/shape_tests.py --tag final_e32c --ks 0.23 \
    --left 0.7 --peak 2.6 --right 4.45

python experiments/shape_tests.py --tag final_e31 --ks 0.27 \
    --left 1.25,1.5 --peak 2.5,2.75,3,3.25,3.5,3.75 --right 4.5,4.75
```

Simulations use `experiments/exp4_u_screen.py`; run it with `--help` for options.
The stored results were produced with Python 3.14.11, Brian 2 2.11.0, NumPy 2.5.5,
SciPy 1.18.1 and Matplotlib 3.11.2.
