import numpy as np
import pandas as pd


class CompositeFailureLabeler:
    """Generate multi-criteria failure labels.

    Instead of a single SOH < 70 % threshold, this labeler marks
    operational failure based on multiple indicators:

      1. SOH drops below threshold
      2. Internal resistance rise exceeds threshold (if available)
      3. Sudden single-cycle capacity drop exceeds threshold
    """

    def __init__(self, soh_threshold=0.70, resistance_pct=100,
                 sudden_drop=0.05):
        self.soh_threshold = soh_threshold
        self.resistance_pct = resistance_pct
        self.sudden_drop = sudden_drop

    def label(self, df, method="multi", horizons=(10, 20, 30, 50)):
        """Add `eol_cycle`, `failure_event` and horizon labels."""
        df = df.copy()
        if df.empty:
            df["eol_cycle"] = pd.Series(dtype=float)
            df["failure_event"] = pd.Series(dtype=int)
            for H in horizons:
                df[f"fail_{H}"] = pd.Series(dtype=int)
            return df

        eol_cycles = {}
        has_resistance = "resistance" in df.columns

        for cid, group in df.groupby("cell_id"):
            group = group.sort_values("cycle")
            bol_resist_mean = None
            if method == "multi" and has_resistance:
                bol_resist = group.iloc[:5]["resistance"].dropna()
                if len(bol_resist) > 0:
                    bol_resist_mean = float(bol_resist.mean())

            eol = None
            for _, row in group.iterrows():
                failed = False
                if row["soh"] < self.soh_threshold:
                    failed = True
                if method == "multi":
                    if row.get("d_capacity", 0) < -self.sudden_drop:
                        failed = True
                    if bol_resist_mean is not None and pd.notna(row["resistance"]):
                        if row["resistance"] > bol_resist_mean * (1 + self.resistance_pct / 100):
                            failed = True
                if failed:
                    eol = row["cycle"]
                    break
            eol_cycles[cid] = eol

        df["eol_cycle"] = df["cell_id"].map(eol_cycles)
        df["failure_event"] = (
            df["eol_cycle"].notna() & (df["cycle"] == df["eol_cycle"])
        ).astype(int)

        for H in horizons:
            df[f"fail_{H}"] = (
                df["eol_cycle"].notna()
                & (df["cycle"] < df["eol_cycle"])
                & (df["cycle"] + H >= df["eol_cycle"])
            ).astype(int)

        return df
