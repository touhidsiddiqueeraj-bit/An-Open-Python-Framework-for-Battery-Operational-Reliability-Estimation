import numpy as np
from sklearn.isotonic import IsotonicRegression


class _ConstantCalibrator:
    """Fallback calibrator when a horizon has only a single class."""

    def __init__(self, value):
        self.value = float(np.clip(value, 0.0, 1.0))

    def predict(self, x):
        return np.full(len(x), self.value, dtype=np.float64)

    def predict_proba(self, x):
        p1 = np.full(len(x), self.value, dtype=np.float64)
        return np.column_stack([1.0 - p1, p1])


class ProbabilityCalibrator:
    """Calibrate raw model probabilities into consistent risk estimates.

    Uses isotonic regression (monotonic non-parametric mapping) as in
    the original paper, or Platt scaling (logistic calibration).
    """

    def __init__(self, method="isotonic"):
        self.method = method
        self.calibrators = {}

    def fit(self, y_pred, y_true, horizons=None):
        """Learn calibration mapping for each horizon."""
        y_pred = np.asarray(y_pred, dtype=np.float64)
        y_true = np.asarray(y_true, dtype=np.float64)
        if y_pred.ndim == 1:
            y_pred = y_pred[:, None]
            y_true = y_true[:, None]

        self.calibrators = {}
        n_horizons = y_pred.shape[1]
        for i in range(n_horizons):
            h_label = horizons[i] if horizons else i
            yt = y_true[:, i]
            yp = y_pred[:, i]
            unique_vals = np.unique(yt[~np.isnan(yt)])
            if len(unique_vals) < 2:
                const_val = float(unique_vals[0]) if len(unique_vals) == 1 else 0.0
                self.calibrators[h_label] = _ConstantCalibrator(const_val)
            elif self.method == "isotonic":
                iso = IsotonicRegression(out_of_bounds="clip", increasing=True)
                iso.fit(yp, yt)
                self.calibrators[h_label] = iso
            else:
                from sklearn.linear_model import LogisticRegression
                lr = LogisticRegression(C=1.0, class_weight="balanced")
                lr.fit(yp.reshape(-1, 1), yt)
                self.calibrators[h_label] = lr
        return self

    def transform(self, y_pred, horizons=None):
        """Apply calibration.

        Returns calibrated probabilities of shape (n_samples, n_horizons).
        """
        y_pred = np.asarray(y_pred, dtype=np.float64)
        squeeze = y_pred.ndim == 1
        if squeeze:
            y_pred = y_pred[:, None]

        n_horizons = y_pred.shape[1]
        calibrated = np.zeros_like(y_pred, dtype=np.float64)
        for i in range(n_horizons):
            h_label = horizons[i] if horizons else i
            cal = self.calibrators[h_label]
            if isinstance(cal, _ConstantCalibrator) or self.method == "isotonic":
                calibrated[:, i] = cal.predict(y_pred[:, i])
            else:
                calibrated[:, i] = cal.predict_proba(y_pred[:, i:i+1])[:, 1]
        calibrated = np.clip(calibrated, 0.0, 1.0)
        return calibrated[:, 0] if squeeze else calibrated

    def fit_transform(self, y_pred, y_true, horizons=None):
        self.fit(y_pred, y_true, horizons)
        return self.transform(y_pred, horizons)
