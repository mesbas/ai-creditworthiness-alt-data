"""Group fairness metrics for credit approvals."""

from __future__ import annotations

import numpy as np
import pandas as pd


def adverse_impact_ratio(approved: np.ndarray, group: np.ndarray, protected: str = "B", reference: str = "A") -> float:
    approved, group = np.asarray(approved, bool), np.asarray(group)
    ref_rate = approved[group == reference].mean()
    return float(approved[group == protected].mean() / ref_rate) if ref_rate > 0 else float("nan")


def equal_opportunity_gap(
    approved: np.ndarray, group: np.ndarray, defaulted: np.ndarray, protected: str = "B", reference: str = "A"
) -> float:
    """Approval-rate gap (reference minus protected) among applicants who repaid."""
    approved, group, good = np.asarray(approved, bool), np.asarray(group), np.asarray(defaulted) == 0
    return float(approved[good & (group == reference)].mean() - approved[good & (group == protected)].mean())


def fairness_report(test: pd.DataFrame, approvals: dict[str, np.ndarray]) -> pd.DataFrame:
    rows = []
    for label, approved in approvals.items():
        rows.append(
            {
                "model": label,
                "approval_rate_A": approved[test["group"].to_numpy() == "A"].mean(),
                "approval_rate_B": approved[test["group"].to_numpy() == "B"].mean(),
                "adverse_impact_ratio": adverse_impact_ratio(approved, test["group"]),
                "equal_opportunity_gap": equal_opportunity_gap(approved, test["group"], test["defaulted"]),
            }
        )
    out = pd.DataFrame(rows)
    out["passes_four_fifths"] = out["adverse_impact_ratio"] >= 0.8
    return out
