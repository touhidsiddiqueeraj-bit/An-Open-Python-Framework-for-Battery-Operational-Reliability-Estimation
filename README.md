# An Open Python Framework for Battery Operational Reliability Estimation

[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-yellow.svg)](LICENSE)
[![Paper License: CC BY 4.0](https://img.shields.io/badge/Paper%20License-CC%20BY%204.0-lightgrey.svg)](LICENSE_PAPER)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20532600.svg)](https://doi.org/10.5281/zenodo.20532600)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/downloads/)

An open-source, reproducible Python framework implementing and extending the **Shikdar–Laaksonen (2026)** multihorizon discrete-time hazard framework for lithium-ion battery operational reliability, risk-aware dispatch, and flexibility market simulation.

Beyond the core implementation, this repository provides a full **reproducibility audit**, **three methodological corrections**, **survival-model baselines** (Random Survival Forest and Weibull AFT), **censoring sensitivity analyses** (including Uno's cumulative/dynamic AUC), and an **exploratory Monte Carlo synthetic scaling study** ($N = 2$ to $50$ cells).

![Model Discrimination vs. Dataset Size](paper/figures/scaling_curve.png)
*Exploratory synthetic scaling curve (20 Monte Carlo seeds per $N$, 95% bootstrap CIs). Macro-averaged AUC rises from 0.84 ($N=2$) to 0.94 ($N=5$), 0.97 ($N=8$), and plateaus near 0.99 for $N \ge 20$. These curves characterize the synthetic generator and do not transfer quantitatively to real battery datasets.*

## Framework Architecture

The codebase separates data ingestion, failure labeling, multihorizon hazard modeling, post-hoc probability calibration, dispatch optimization, and market evaluation into modular packages under `code/src/`:

```mermaid
flowchart LR
    A["Battery Data<br/>NASA .mat / CALCE / Synthetic"] --> B["Feature Engineering &<br/>Composite Failure Labeling<br/>(H = 10, 20, 30, 50 cycles)"]
    B --> C["Leave-Battery-Out CV<br/>(Inner Train / Val Split)"]
    C --> D["Multihorizon Hazard Models<br/>XGBoost / LSTM / TCN / Transformer"]
    D --> E["Post-Hoc Calibration<br/>Isotonic / Platt (Val-Fitted)"]
    E --> F["Dispatch Policies<br/>Threshold / Derating / RL"]
    F --> G["AR(1) Flexibility Market<br/>Monte Carlo Simulation"]
```

## Key Empirical Results

| Study / Metric | Result | Takeaway |
| :--- | :--- | :--- |
| **NASA 4-cell LBO-CV (per-fold AUC)** | **0.50** | Exactly random — only ~2 EOL events across 3 training cells |
| **Stacked AUC on NASA 4-cell** | **0.45** (95% CI: `[0.24, 0.77]`) | Per-horizon 0.26–0.71; confounded by between-cell ranking |
| **Synthetic scaling: $N$ for AUC > 0.95** | **5–8 cells** | Synthetic generator only; not validated on real data |
| **Synthetic scaling: $N$ for AUC > 0.98** | **12–20 cells** | Plateaus near $N=20$ (AUC 0.99 through $N=50$) |
| **Minimum failure events (synthetic, $N=12$)** | **$\ge 200$ events** (AUC 0.91) | Drops to 0.64 at 100 events and < 0.40 at $\le 50$ events |
| **Real-data $N$ requirement** | **Unknown** | Validated guidance requires a $\ge 15$-cell real-data scaling study |
| **Transfer test (Synthetic $N=20 \to$ NASA)** | **0.88** (95% CI: `[0.860, 0.900]`) | Indicates distributional overlap, not real-data training validation |
| **RSF survival baseline ($N=2\text{–}20$)** | **~0.82 plateau** ($N \ge 3$) | Multihorizon XGBoost (0.99) outperforms per-cycle RSF |
| **Weibull AFT baseline ($N=8, 20$)** | **0.575** ($N=8$), **0.700** ($N=20$) | Cell-level AFT lacks per-cycle temporal resolution vs. XGBoost (0.997) |
| **Censoring sensitivity** | **0.98 $\to$ 0.92** at 10%; **NaN** at $\ge 20\%$ | Heavy right-censoring collapses discrete-time horizons to single-class |
| **Negative controls (shuffled / noise)** | **0.53** (shuffled), **~0.50** (noise) | Confirms pipeline does not fabricate spurious AUC |
| **Seed sensitivity ($N=8$, 10 seeds)** | **0.9736 $\pm$ 0.0010** | Tight range `[0.9714, 0.9750]`; power $\ge 0.99$ for AUC > 0.95 at $N \ge 8$ |
| **Synthetic vs. real distribution** | **KS $D = 0.33$** ($p < 0.001$) | Per-feature KL divergence ranges from 0.06 to 0.78 nats |
| **Calibration leakage bug (§6.1)** | **+0.016 to +0.28** AUC inflation | Fitting isotonic calibrator on test folds inflated NASA AUC 0.50 $\to$ 0.74 |
| **Energy unit bug (§6.2)** | **1000×** revenue overstatement | Corrected `kWh × ($/MWh) / 1000`: $3.78/battery instead of $3,780 |

## Visual Results Gallery

### 1. Real NASA 4-Cell Dataset & Degradation Trajectories

The classic NASA PCoE dataset (`B0005`, `B0006`, `B0007`, `B0018`) contains only four cells with very few end-of-life (EOL, $\text{SOH} < 0.70$) transitions, limiting direct supervised training.

| NASA Battery Degradation Curves | Dataset Composition (Total vs. EOL Cycles) |
| :---: | :---: |
| ![NASA Degradation Curves](paper/figures/degradation_curves.png) | ![Dataset Composition](paper/figures/dataset_composition.png) |

![Capacity Distribution Histogram](code/paper/figures/capacity_histogram.png)
*Cycle-level discharge capacity distribution across the NASA 4-cell dataset.*

### 2. Synthetic Generator vs. Real NASA Distribution

The synthetic degradation generator reproduces qualitative capacity fade trajectories (linear + quadratic knee) while allowing controlled scaling of cell counts ($N$) and failure events. Distributional comparisons show measurable divergence (KS $D = 0.33$, $p < 0.001$), underscoring why synthetic scaling results are exploratory.

![Real vs Synthetic Degradation](paper/figures/real_vs_synthetic.png)

| SOH Distribution Comparison (KDE) | Per-Feature KL Divergence (nats) |
| :---: | :---: |
| ![SOH Distribution Comparison](paper/figures/soh_distribution_comparison.png) | ![Per-Feature KL Divergence](paper/supplementary/figure_s1.png) |

### 3. Discrimination, Per-Cell Breakdown & Operational Ablation

On the 4-cell NASA benchmark, leave-battery-out cross-validation yields near-random calibrated discrimination across horizons $H \in \{10, 20, 30, 50\}$ because training folds contain too few failure events.

| Discrimination by Horizon | NASA Per-Cell LBO-CV Breakdown (H=20) |
| :---: | :---: |
| ![AUC by Horizon](paper/figures/auc_by_horizon.png) | ![NASA Per-Cell Breakdown](paper/figures/nasa_per_cell_breakdown.png) |

| Operational Ablation Study | Feature Correlation Matrix |
| :---: | :---: |
| ![Ablation Study](paper/figures/ablation.png) | ![Feature Correlation Matrix](paper/figures/feature_correlation.png) |

### 4. Operational Dispatch Policies & Flexibility Market Simulation

Calibrated multihorizon hazard estimates feed directly into binary threshold (`ThresholdPolicy`) and continuous derating (`ContinuousDeratingPolicy`) dispatch rules evaluated inside the AR(1) flexibility market simulator.

| Dispatch Policy Energy–Risk Trade-Off | Flexibility Market Revenue Simulation |
| :---: | :---: |
| ![Dispatch Policy Comparison](code/paper/figures/dispatch_comparison.png) | ![Market Simulation](code/paper/figures/market_simulation.png) |

## Installation & Quick Start

### Prerequisites
* Python 3.10+ (tested on Python 3.11)
* CPU-only execution runs the `--quick` suite in under 10 seconds; TensorFlow is optional and only required for deep-learning sequence models (`LSTM`, `TCN`, `Transformer`, `ContinuousHazard`).

### Option 1: Standard `pip` Setup

```bash
git clone https://github.com/touhidsiddiqueeraj-bit/An-Open-Python-Framework-for-Battery-Operational-Reliability-Estimation.git
cd An-Open-Python-Framework-for-Battery-Operational-Reliability-Estimation
python3 -m venv .venv
source .venv/bin/activate
pip install -r code/requirements.txt
```

For exact pinned versions:

```bash
pip install -r requirements-exact.txt
```

### Option 2: Conda Environment

```bash
conda env create -f environment.yml
conda activate battery-reliability
```

### Option 3: One-Command Reproduction

```bash
bash reproduce.sh
```

`reproduce.sh` creates `.venv`, installs pinned dependencies, runs `code/experiments/run_all.py --quick`, regenerates manuscript figures via `paper/generate_figures.py`, and compiles `paper/Extension_Paper.docx`.

### Quick Run (Synthetic Fallback Included)

```bash
python3 code/experiments/run_all.py --quick
```

If real NASA `.mat` files are not present in `code/data/raw/`, `run_all.py` automatically falls back to the built-in synthetic battery generator so every core workflow runs out of the box.

## Data Setup

### Synthetic Data (No Download Required)
Built into `code/src/data/synthetic.py` (`generate_synthetic_nasa` and `generate_synthetic_calce`). Generates realistic multi-cell capacity fade trajectories with configurable `n_cells`, `n_cycles`, `seed`, and `fade_range`.

### Real NASA PCoE Dataset (Optional, for Real-Data Validation)
1. Download the NASA Battery Data Set from the [NASA PCoE Prognostics Data Repository](https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/battery/) or [data.nasa.gov](https://data.nasa.gov/dataset/Li-ion-Battery-Aging-Datasets/bsb8-5m9u).
2. Place `B0005.mat`, `B0006.mat`, `B0007.mat`, and `B0018.mat` into `code/data/raw/`.
3. Re-run any experiment or figure script — `NASALoader` will automatically detect and parse the `.mat` files.

### CALCE Dataset (Optional)
Supported architecturally via `CALCELoader` in `code/src/data/calce.py` for LCO (`CS2`), LiCoO2 (`CX2`), LFP (`A123`), and `K2` chemistries. See [code/data/README.md](code/data/README.md) for details.

## Experiments & CLI Reference

### Main Runner (`code/experiments/run_all.py`)

```bash
# List all available experiments
python3 code/experiments/run_all.py --list

# Quick suite (XGBoost: baseline, dispatch, composite, market, ablation, ks_test)
python3 code/experiments/run_all.py --quick

# Run a single named experiment
python3 code/experiments/run_all.py --expt baseline
python3 code/experiments/run_all.py --expt calibration_leakage
python3 code/experiments/run_all.py --expt scaling          # 20-seed Monte Carlo scaling (N=2..50)
python3 code/experiments/run_all.py --expt soh_sensitivity  # SOH thresholds 0.70, 0.75, 0.80

# Run a specific model in the multi-model benchmark
python3 code/experiments/run_all.py --expt models --model xgboost
python3 code/experiments/run_all.py --expt models --model lstm   # requires TensorFlow

# Full suite including deep-learning sequence models (CPU: slow)
python3 code/experiments/run_all.py --full
```

### Standalone Analysis Scripts

All standalone scripts can be executed from the repository root or from `code/`:

| Script | Purpose | Output JSON / Artifact |
| :--- | :--- | :--- |
| `code/experiments/rsf_baseline.py` | XGBoost vs. Random Survival Forest across $N=2\text{–}20$ (20 seeds) | `code/results/rsf_baseline.json` |
| `code/experiments/weibull_baseline.py` | XGBoost vs. cell-level Weibull AFT at $N=8, 20$ | `code/results/weibull_baseline.json` |
| `code/experiments/censoring_baseline.py` | XGBoost vs. RSF under 0%–80% right-censoring | `code/results/censoring_baseline.json` |
| `code/experiments/uno_auc.py` | Standard AUC vs. Uno's cumulative/dynamic AUC under censoring | `code/results/uno_auc_censoring.json` |
| `code/experiments/min_event_analysis.py` | Label masking at fixed $N=12$ (200 down to 2 failure events) | `code/results/min_event_analysis.json` |
| `code/experiments/negative_control.py` | Shuffled-label control, fade-range sensitivity, and seed variance | `code/results/negative_control_sensitivity.json` |
| `code/experiments/seed_sensitivity.py` | 10-seed stability analysis at $N=8$ | `code/results/seed_sensitivity.json` |
| `code/experiments/stacked_auc_ci.py` | Bootstrap 95% CIs for stacked vs. per-fold NASA AUC | Console report |
| `code/experiments/transfer_test.py` | Synthetic ($N=20$) $\to$ real NASA transfer, Brier skill, overfitting test | `code/results/transfer_test.json` |
| `code/experiments/scaling_extended.py` | Extended scaling study for $N=30$ and $N=50$ | `code/results/scaling_extended_N{30,50}.json` |
| `code/experiments/supplementary_analysis.py` | Extended censoring, per-feature KL, plateau fit, power, compute cost | `code/results/supplementary_analysis.json` |
| `paper/generate_figures.py` | Regenerates manuscript figures from `code/results/` and NASA data | `paper/figures/*.png` |
| `paper/render_to_docx.py` | Compiles `paper/manuscript.md` + figures into Word format | `paper/Extension_Paper.docx` |
| `paper/render_pptx.py` | Generates the 12-slide presentation deck | `paper/presentation.pptx` |

## Python API & Configuration

### Minimal Programmatic Example

```python
import sys
sys.path.insert(0, "code")

from src.data.synthetic import generate_synthetic_nasa
from src.data.composite_failure import CompositeFailureLabeler
from src.models.xgboost_hazard import XGBoostHazard
from src.models.calibration import ProbabilityCalibrator
from src.evaluation.cross_validation import leave_battery_out_cv
from src.evaluation.metrics import compute_metrics
from src.dispatch.threshold import ThresholdPolicy
from src.dispatch.market_sim import MarketSimulator

# 1. Generate data and assign multihorizon failure labels
df = generate_synthetic_nasa(n_cells=12, n_cycles=300, seed=42)
df = CompositeFailureLabeler(soh_threshold=0.70, sudden_drop=0.05).label(df, method="single")

feature_cols = ["soh", "voltage_avg", "current_avg", "temperature_avg", "cycle", "d_soh", "d_capacity"]
horizons = [10, 20, 30, 50]
horizon_cols = [f"fail_{h}" for h in horizons]

# 2. Leave-battery-out CV with validation-fitted isotonic calibration
cv = leave_battery_out_cv(
    df,
    XGBoostHazard,
    {"n_estimators": 300, "max_depth": 4, "learning_rate": 0.05, "random_state": 42},
    feature_cols,
    horizon_cols,
    calibrator=ProbabilityCalibrator(method="isotonic"),
    horizons=horizons,
)

# 3. Evaluate discrimination and calibration
metrics = compute_metrics(cv["targets"], cv["calibrated"], horizons=horizons)
print("Calibrated macro metrics:", metrics["macro_avg"])

# 4. Run risk-aware dispatch & AR(1) flexibility market simulation
policy = ThresholdPolicy(tau=0.20)
sim = MarketSimulator(price_mean=50.0, price_std=15.0, service_energy_kwh=0.5, penalty_cost=500.0, seed=42)
mc_df = sim.monte_carlo(cv["calibrated"][:150, 0], eol_cycle=150, horizon=20, dispatch_policy=policy, n_scenarios=200)
print("Mean revenue ($):", round(mc_df["revenue"].mean(), 2))
```

### Configuration (`code/config.yaml`)

All core hyperparameters are centralized in `code/config.yaml`:

* **`execution`**: `mode` (`quick`/`full`), `data_dir`, `results_dir`, `seed` (`42`)
* **`features`**: `window_size` (`20`), `input_cols` (`soh`, `voltage_avg`, `current_avg`, `temperature_avg`, `cycle`), `derived_cols` (`d_soh`, `d_capacity`)
* **`horizons`**: `[10, 20, 30, 50]` cycles
* **`failure`**: `method` (`single`/`multi`), `soh_threshold` (`0.70`), `resistance_threshold` (`100`%), `sudden_drop_threshold` (`0.05`)
* **`models`**: hyperparameters for `xgboost`, `lstm`, `tcn`, and `transformer`
* **`calibration`**: `method` (`isotonic` or `platt`)
* **`dispatch` & `market`**: risk thresholds `tau_range`, `derating_alpha`, AR(1) price parameters (`price_mean=50.0`, `price_std=15.0`, `price_ar_coeff=0.7`), `service_energy_kwh=0.5`, and `penalty_cost=500.0`

## Methodological Corrections (§6)

Three bugs were identified and corrected in our re-implementation of the Shikdar–Laaksonen framework (see [CONTRIBUTION.md](CONTRIBUTION.md) for the full boundary between original and novel work; these bugs were in our re-implementation, not the original authors' code):

1. **Calibration data leakage**: Fitting `IsotonicRegression` on held-out test folds artificially inflated AUC by +0.016 to +0.28 (dropping NASA 4-cell AUC from 0.74 to 0.50 once fixed). Calibration is now fit strictly on inner validation splits.
2. **Energy unit conversion error**: Multiplying `kWh × ($/MWh)` without dividing by `1000` overstated revenue by 1000×. Corrected revenue is `$3.78` per battery over the 4-cell test period (not `$3,780`).
3. **Inconsistent baseline failure rates**: The always-dispatch baseline previously used unconditional label density while hazard models used conditional dispatched failure rates. Both now use the identical conditional dispatch metric.

## Censoring Sensitivity & Event-Count Thresholds

| Censoring Rate | Macro AUC | Valid Horizons | | Target Failure Events ($N=12$) | Mean AUC | Interpretation |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **0%** | 0.9775 | 4 / 4 | | **$\ge 200$** | 0.91 | Meaningful discrimination |
| **10%** | 0.9239 | 1 / 4 | | **100** | 0.64 | Near random |
| **$\ge 20\%$** | `NaN` | 0 / 4 | | **$\le 50$** | < 0.40 | Signal destroyed |

Above 20% censoring, discrete-time horizon labels collapse to single-class outcomes; datasets with heavy right-censoring require continuous-time survival methods.

## Testing

Run the full unit, regression, and integration test suite from the repository root:

```bash
pytest -v tests/
```

The test suite includes **18 tests** across 5 modules:
* `tests/test_hazard.py` — fit/predict roundtrip, validation-free training, seed reproducibility, random-noise negative control, and multi-horizon independence.
* `tests/test_calibration.py` — held-out isotonic rank preservation and leakage-direction verification.
* `tests/test_energy.py` — `kWh → MWh` conversion accuracy and `MarketSimulator` revenue scale verification.
* `tests/test_integration.py` — end-to-end `run_all.py --expt baseline --quick` JSON output schema validation.
* `tests/test_bugfixes.py` — regression coverage for single-class XGBoost/Platt calibration, CALCE column inference, non-mutating dispatch sweeps, `MarketSimulator` edge cases, `RLThresholdPolicy` tuple formats, strict RFC 8259 JSON metrics output, and synthetic `fade_range` sensitivity.

## Repository Structure

```text
An-Open-Python-Framework-for-Battery-Operational-Reliability-Estimation/
├── code/
│   ├── src/
│   │   ├── data/            # NASALoader, CALCELoader, synthetic generator, composite labels, augmentation
│   │   ├── models/          # XGBoostHazard, LSTM/TCN/Transformer/ContinuousHazard, ProbabilityCalibrator
│   │   ├── dispatch/        # ThresholdPolicy, ContinuousDeratingPolicy, RLThresholdPolicy, MarketSimulator
│   │   └── evaluation/      # leave_battery_out_cv, compute_metrics, visualization helpers
│   ├── experiments/         # run_all.py + RSF, Weibull, censoring, Uno AUC, transfer, scaling, sensitivity
│   ├── results/             # Reproducible JSON outputs for all experiments
│   ├── config.yaml          # Central experiment & model configuration
│   ├── local_train.sh       # Local training launcher
│   └── requirements.txt     # Flexible Python dependencies
├── tests/                   # 18 unit, regression, and integration tests
├── paper/
│   ├── manuscript.md        # Full manuscript source
│   ├── Extension_Paper.docx # Compiled Word document
│   ├── presentation.pptx    # 12-slide presentation deck
│   ├── figures/             # 9 publication-ready figures
│   ├── supplementary/       # Supplementary index + Figure S1 generator
│   └── submission/          # Frozen submission package
├── docs/                    # Primer notes and HTML slide decks
├── CONTRIBUTION.md          # Detailed delineation vs. Shikdar–Laaksonen (2026)
├── CITATION.cff             # Citation metadata
├── environment.yml          # Pinned Conda environment
├── requirements-exact.txt   # Pinned pip dependencies
├── reproduce.sh             # One-command reproduction script
├── LICENSE                  # MIT License (code)
└── LICENSE_PAPER            # CC BY 4.0 License (manuscript & figures)
```

## Citation

If you use this framework or findings in your research, please cite:

```bibtex
@misc{teamdynamic2026battery,
  title  = {An Open Python Framework for Battery Operational Reliability Estimation},
  author = {{Team Dynamic}},
  year   = {2026},
  doi    = {10.5281/zenodo.20532600},
  url    = {https://github.com/touhidsiddiqueeraj-bit/An-Open-Python-Framework-for-Battery-Operational-Reliability-Estimation}
}
```

## License

* **Code**: MIT License — see [LICENSE](LICENSE)
* **Manuscript & Figures**: CC BY 4.0 — see [LICENSE_PAPER](LICENSE_PAPER)
