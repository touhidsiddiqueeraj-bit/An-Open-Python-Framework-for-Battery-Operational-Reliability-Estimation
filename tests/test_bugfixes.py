"""Regression tests covering fixes across models, data, dispatch, and evaluation."""
import json
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))

from src.models.xgboost_hazard import XGBoostHazard
from src.models.calibration import ProbabilityCalibrator
from src.data.calce import CALCELoader
from src.data.composite_failure import CompositeFailureLabeler
from src.data.synthetic import generate_synthetic_nasa
from src.dispatch.threshold import ThresholdPolicy
from src.dispatch.derating import ContinuousDeratingPolicy
from src.dispatch.market_sim import MarketSimulator
from src.dispatch.rl_policy import RLThresholdPolicy
from src.evaluation.metrics import compute_metrics


def test_xgboost_single_class_and_random_state():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 5)).astype(np.float32)
    y = np.zeros((60, 2), dtype=np.float32)
    y[:20, 1] = 1.0  # horizon 0 is single-class (all 0), horizon 1 has both classes
    mdl = XGBoostHazard(config={"n_estimators": 5, "max_depth": 2, "random_state": 123})
    assert mdl.params["random_state"] == 123
    mdl.fit(X[:40], y[:40], X[40:], y[40:])
    probs = mdl.predict_proba(X[40:])
    assert probs.shape == (20, 2)
    assert np.all(probs[:, 0] == 0.0)
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_platt_calibration_single_class_safe():
    cal = ProbabilityCalibrator(method="platt")
    y_pred = np.array([[0.1, 0.2], [0.8, 0.7], [0.3, 0.9], [0.6, 0.4]])
    y_true = np.array([[0.0, 0.0], [0.0, 1.0], [0.0, 1.0], [0.0, 0.0]])
    out = cal.fit_transform(y_pred, y_true, horizons=[10, 20])
    assert out.shape == (4, 2)
    assert np.all((out >= 0.0) & (out <= 1.0))


def test_calce_column_inference_preserves_order():
    loader = CALCELoader(data_dir="/tmp/calce_test_dir")
    cols = loader._infer_column_names("Cycle_Index,Voltage(V),Current(A),Temperature(C),Discharge_Capacity(Ah)", 5, delim=",")
    assert cols == ["cycle", "voltage_avg", "current_avg", "temperature_avg", "capacity"]


def test_dispatch_sweep_does_not_mutate_state():
    tp = ThresholdPolicy(tau=0.25)
    res_t = tp.sweep(np.array([0.1, 0.3, 0.6]), 0.5, [0.1, 0.5])
    assert tp.tau == 0.25
    assert res_t[0.1]["n_accepted"] == 1
    assert res_t[0.5]["n_accepted"] == 2

    dp = ContinuousDeratingPolicy(alpha=2.0)
    _ = dp.sweep(np.array([0.1, 0.3]), 0.5, [1.0, 5.0])
    assert dp.alpha == 2.0


def test_market_simulator_empty_and_seed():
    sim1 = MarketSimulator(seed=77)
    sim2 = MarketSimulator(seed=99)
    empty = sim1.run(np.array([]), eol_cycle=100)
    assert empty["revenue"] == 0.0 and empty["n_accepted"] == 0
    mc1 = sim1.monte_carlo(np.full(10, 0.1), eol_cycle=100, n_scenarios=3)
    mc2 = sim2.monte_carlo(np.full(10, 0.1), eol_cycle=100, n_scenarios=3)
    assert not np.allclose(mc1["revenue"].values, mc2["revenue"].values)


def test_rl_policy_train_both_tuple_formats():
    rl = RLThresholdPolicy(seed=42)
    rl.train([((0.8, 10, 0), 1, 1.0, (0.79, 11, 0), False)], n_episodes=2)
    rl.train([(0.8, 10, 0, 2, 2.0, 0.79, 11, 0, True)], n_episodes=2)
    assert rl.get_tau(0.8, 10, 0) in rl.tau_choices


def test_compute_metrics_valid_json_when_all_single_class():
    y_true = np.zeros((20, 4))
    y_pred = np.full((20, 4), 0.1)
    m = compute_metrics(y_true, y_pred, horizons=[10, 20, 30, 50])
    assert m["macro_avg"]["auc"] is None
    # Must serialize as strict RFC 8259 JSON without NaN
    s = json.dumps(m, allow_nan=False)
    assert "NaN" not in s


def test_composite_labeler_empty_and_fade_range():
    labeler = CompositeFailureLabeler()
    empty_out = labeler.label(pd.DataFrame())
    assert "eol_cycle" in empty_out.columns and "failure_event" in empty_out.columns
    df_narrow = generate_synthetic_nasa(n_cells=4, seed=42, fade_range=(0.002, 0.0025))
    df_wide = generate_synthetic_nasa(n_cells=4, seed=42, fade_range=(0.001, 0.004))
    assert not np.allclose(df_narrow["capacity"].values, df_wide["capacity"].values)
