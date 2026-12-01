import numpy as np
import xgboost as xgb


class _ConstantProbModel:
    """Fallback predictor when a horizon has only a single class in training."""

    def __init__(self, prob):
        self.prob = float(np.clip(prob, 0.0, 1.0))

    def predict_proba(self, X):
        n = len(X)
        p1 = np.full(n, self.prob, dtype=np.float64)
        return np.column_stack([1.0 - p1, p1])


class XGBoostHazard:
    """Multihorizon hazard model using gradient boosted trees.

    Trains one XGBClassifier per prediction horizon with early stopping
    on a held-out validation set.
    """

    def __init__(self, config=None):
        c = config or {}
        self.params = {
            "n_estimators": c.get("n_estimators", 300),
            "max_depth": c.get("max_depth", 4),
            "learning_rate": c.get("learning_rate", 0.05),
            "subsample": c.get("subsample", 0.8),
            "colsample_bytree": c.get("colsample_bytree", 0.8),
            "min_child_weight": c.get("min_child_weight", 5),
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "verbosity": c.get("verbosity", 0),
            "n_jobs": c.get("n_jobs", -1),
            "random_state": c.get("random_state", 42),
        }
        self.early_stopping = c.get("early_stopping_rounds", 20)
        self.models_ = []
        self.n_horizons_ = 0

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        """Train one model per horizon with early stopping."""
        y_train = np.asarray(y_train)
        if y_train.ndim == 1:
            y_train = y_train[:, None]
        if y_val is not None:
            y_val = np.asarray(y_val)
            if y_val.ndim == 1:
                y_val = y_val[:, None]

        self.n_horizons_ = y_train.shape[1]
        self.models_ = []

        use_val = X_val is not None and y_val is not None and len(X_val) > 0
        for i in range(self.n_horizons_):
            yi = y_train[:, i]
            unique_classes = np.unique(yi[~np.isnan(yi)])
            if len(unique_classes) < 2:
                const_prob = float(unique_classes[0]) if len(unique_classes) == 1 else 0.0
                self.models_.append(_ConstantProbModel(const_prob))
                continue

            if use_val and len(np.unique(y_val[:, i])) >= 2:
                est = xgb.XGBClassifier(**self.params,
                                        early_stopping_rounds=self.early_stopping)
                est.fit(X_train, yi,
                        eval_set=[(X_val, y_val[:, i])],
                        verbose=False)
            else:
                est = xgb.XGBClassifier(**self.params)
                est.fit(X_train, yi)
            self.models_.append(est)
        return self

    def predict_proba(self, X):
        """Return failure probabilities for each horizon.

        Returns shape (n_samples, n_horizons).
        """
        if not self.models_:
            raise RuntimeError("Model not fitted.")
        probs = np.column_stack([m.predict_proba(X)[:, 1] for m in self.models_])
        return np.clip(probs, 0.0, 1.0)

    @property
    def name(self):
        return "XGBoost"
