"""Adverse-action reasons: the principal factors behind a decline, in plain language."""

from __future__ import annotations

import pandas as pd

from .model import CreditModel

REASON_TEXT = {
    "bureau_score": "Credit bureau score is lower than for approved applicants",
    "dti": "Debt obligations are high relative to income",
    "thin_file": "Limited credit history",
    "rent_on_time_rate": "History of late rent payments",
    "utility_on_time_rate": "History of late utility payments",
    "cashflow_volatility": "Irregular or volatile account cash flow",
    "months_at_employer": "Short time with current employer",
}


def adverse_action_reasons(model: CreditModel, row: pd.Series, k: int = 4) -> list[tuple[str, str, float]]:
    """Top-k features that pushed this applicant's risk above average.

    Returns (feature, reason text, contribution) sorted by contribution.
    Contributions are exact for a linear model relative to the training mean.
    """
    contribs = model.contributions(row)
    risky = sorted(((f, c) for f, c in contribs.items() if c > 0), key=lambda t: t[1], reverse=True)[:k]
    return [(f, REASON_TEXT.get(f, f), float(c)) for f, c in risky]
