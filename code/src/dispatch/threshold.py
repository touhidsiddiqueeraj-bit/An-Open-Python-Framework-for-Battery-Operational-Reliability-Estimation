import numpy as np


class ThresholdPolicy:
    """Binary accept/deny dispatch based on risk threshold.

    Accept service request if calibrated failure probability <= tau.
    """

    def __init__(self, tau=0.20):
        self.tau = tau

    def decide(self, P_cal, E_requested):
        scalar_input = np.isscalar(P_cal)
        P = np.asarray(P_cal, dtype=float)
        if P.ndim == 2:
            P = P[:, 0]
        decisions = P <= self.tau
        E_offered = np.where(decisions, E_requested, 0.0)
        if scalar_input:
            return float(E_offered), bool(decisions)
        return E_offered, decisions

    def sweep(self, P_cal, E_requested, taus):
        """Evaluate multiple thresholds without mutating self.tau."""
        orig_tau = self.tau
        results = {}
        try:
            for tau in taus:
                self.tau = tau
                offered, dec = self.decide(P_cal, E_requested)
                results[tau] = {
                    "energy": float(np.sum(offered)),
                    "n_accepted": int(np.sum(dec)),
                    "accept_rate": float(np.mean(dec)),
                }
        finally:
            self.tau = orig_tau
        return results

    @property
    def name(self):
        return f"Threshold(τ={self.tau})"
