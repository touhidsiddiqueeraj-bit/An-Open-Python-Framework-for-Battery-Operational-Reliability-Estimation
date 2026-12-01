"""Hazard model implementations.

TensorFlow-based sequence models are imported lazily/optionally so that
XGBoost-only workflows and unit tests work without TensorFlow installed.
"""
from .xgboost_hazard import XGBoostHazard
from .calibration import ProbabilityCalibrator

try:
    from .lstm_hazard import LSTMHazard
    from .tcn_hazard import TCNHazard
    from .transformer_hazard import TransformerHazard
    from .continuous_hazard import ContinuousHazard
except ImportError:
    LSTMHazard = None
    TCNHazard = None
    TransformerHazard = None
    ContinuousHazard = None

__all__ = [
    "XGBoostHazard",
    "ProbabilityCalibrator",
    "LSTMHazard",
    "TCNHazard",
    "TransformerHazard",
    "ContinuousHazard",
]
