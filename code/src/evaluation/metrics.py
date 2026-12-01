import numpy as np
from sklearn.metrics import roc_auc_score, brier_score_loss


def compute_metrics(y_true, y_pred, horizons=None):
    """Compute discrimination and calibration metrics per horizon."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if y_true.ndim == 1:
        y_true = y_true[:, None]
        y_pred = y_pred[:, None]

    n_horizons = y_true.shape[1]
    h_labels = horizons or list(range(n_horizons))
    results = {"per_horizon": {}}

    aucs, briers, eces = [], [], []
    for i, h in enumerate(h_labels):
        yt, yp = y_true[:, i], y_pred[:, i]
        n_pos = yt.sum()
        if n_pos > 0 and n_pos < len(yt):
            auc = float(roc_auc_score(yt, yp))
        else:
            auc = float("nan")
        brier = float(brier_score_loss(yt, np.clip(yp, 0.0, 1.0)))
        ece = float(_expected_calibration_error(yt, yp, n_bins=10))

        results["per_horizon"][h] = {
            "auc": round(auc, 4) if not np.isnan(auc) else None,
            "brier": round(brier, 4),
            "ece": round(ece, 4),
        }
        aucs.append(auc)
        briers.append(brier)
        eces.append(ece)

    valid_aucs = [a for a in aucs if not np.isnan(a)]
    macro_auc = round(float(np.mean(valid_aucs)), 4) if valid_aucs else None

    results["macro_avg"] = {
        "auc": macro_auc,
        "brier": round(float(np.mean(briers)), 4) if briers else None,
        "ece": round(float(np.mean(eces)), 4) if eces else None,
    }
    return results


def compute_operational_metrics(energy_offered, failures_actual,
                                energy_requested=None):
    """Compute operational performance metrics."""
    total_offered = float(np.sum(energy_offered))
    total_failures = float(np.sum(failures_actual)) if failures_actual is not None else 0.0
    n_dispatch = int(np.sum(np.asarray(energy_offered) > 0))
    failure_rate = total_failures / n_dispatch if n_dispatch > 0 else 0.0
    return {
        "delivered_energy": round(total_offered, 2),
        "failure_rate": round(float(failure_rate), 4),
        "n_dispatch": n_dispatch,
    }


def _expected_calibration_error(y_true, y_pred, n_bins=10):
    """Compute Expected Calibration Error."""
    if len(y_true) == 0:
        return 0.0
    bins = np.linspace(0, 1, n_bins + 1)
    bin_indices = np.digitize(y_pred, bins[1:-1])
    ece = 0.0
    for i in range(n_bins):
        mask = bin_indices == i
        if mask.sum() == 0:
            continue
        bin_acc = y_true[mask].mean()
        bin_conf = y_pred[mask].mean()
        ece += mask.sum() * abs(bin_acc - bin_conf)
    return float(ece / len(y_true))
