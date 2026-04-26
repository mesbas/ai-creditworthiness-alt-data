"""Synthetic consumer-lending applicants with traditional and alternative data.

A latent credit quality drives repayment. Thick-file applicants have a bureau
score that reflects it well; thin-file applicants (more common in group B)
have a weak, noisy bureau score. Alternative data (rent, utilities, cash flow,
employment tenure) carries signal for everyone, which is what lets it widen
access without raising losses.

`group` is a protected attribute used only to *evaluate* fairness, never as a
model input. `zip_risk_index` is deliberately included as a proxy for group so
the governance register has something to block.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADITIONAL = ["bureau_score", "dti", "thin_file"]
ALTERNATIVE = ["rent_on_time_rate", "utility_on_time_rate", "cashflow_volatility", "months_at_employer"]


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def generate_applicants(n: int = 10_000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    group = np.where(rng.random(n) < 0.4, "B", "A")
    thin = rng.random(n) < np.where(group == "B", 0.40, 0.15)
    quality = rng.normal(0, 1, n)

    bureau = np.where(
        thin,
        620 + 12 * quality + rng.normal(0, 40, n),
        690 + 55 * quality + rng.normal(0, 25, n),
    ).clip(300, 850)
    dti = (rng.beta(2, 5, n) + 0.05 * (group == "B")).clip(0, 0.95)

    rent = _sigmoid(1.9 + 1.1 * quality + rng.normal(0, 0.5, n))
    utility = _sigmoid(2.2 + 0.8 * quality + rng.normal(0, 0.6, n))
    volatility = np.exp(-0.4 - 0.35 * quality + rng.normal(0, 0.35, n))
    tenure = rng.gamma(2 + 0.6 * (quality > 0), 14, n)

    zip_risk = np.where(group == "B", 0.65, 0.35) + rng.normal(0, 0.1, n)

    default = rng.random(n) < _sigmoid(-2.0 - 1.35 * quality + 3.0 * (dti - 0.3))

    return pd.DataFrame(
        {
            "applicant_id": [f"app-{i:06d}" for i in range(n)],
            "group": group,
            "bureau_score": bureau.round(0),
            "dti": dti.round(3),
            "thin_file": thin.astype(int),
            "rent_on_time_rate": rent.round(3),
            "utility_on_time_rate": utility.round(3),
            "cashflow_volatility": volatility.round(3),
            "months_at_employer": tenure.round(0),
            "zip_risk_index": zip_risk.round(3),
            "defaulted": default.astype(int),
        }
    )
