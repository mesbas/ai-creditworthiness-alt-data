"""Credit models: traditional-only vs. traditional + alternative data."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from .governance import DataSourceRegister


class CreditModel:
    """Standardized logistic regression. Interpretable by construction, which
    is what makes exact adverse-action reasons possible."""

    def __init__(self, features: list[str], name: str = "credit-pd", version: str = "0.1.0"):
        self.features = list(features)
        self.name = name
        self.version = version

    def fit(self, df: pd.DataFrame, target: str = "defaulted", register: DataSourceRegister | None = None) -> "CreditModel":
        if register is not None:
            register.validate(self.features)
        X = df[self.features].to_numpy(dtype=float)
        self.mean_, self.std_ = X.mean(axis=0), X.std(axis=0)
        self.std_[self.std_ == 0] = 1.0
        self.clf_ = LogisticRegression(max_iter=2000).fit(self._z(X), df[target].to_numpy())
        return self

    def _z(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean_) / self.std_

    def predict_pd(self, df: pd.DataFrame) -> np.ndarray:
        return self.clf_.predict_proba(self._z(df[self.features].to_numpy(dtype=float)))[:, 1]

    def contributions(self, row: pd.Series) -> dict[str, float]:
        z = self._z(row[self.features].to_numpy(dtype=float))
        return dict(zip(self.features, self.clf_.coef_[0] * z))


def cutoff_for_approval_rate(pd_scores: np.ndarray, approval_rate: float) -> float:
    return float(np.quantile(pd_scores, approval_rate))


def compare_models(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_sets: dict[str, list[str]],
    register: DataSourceRegister | None = None,
    approval_rate: float = 0.7,
) -> tuple[pd.DataFrame, dict[str, CreditModel]]:
    rows, models = [], {}
    thin = test["thin_file"] == 1
    for label, feats in feature_sets.items():
        m = CreditModel(feats, name=label).fit(train, register=register)
        p = m.predict_pd(test)
        approved = p <= cutoff_for_approval_rate(p, approval_rate)
        rows.append(
            {
                "model": label,
                "auc_all": roc_auc_score(test["defaulted"], p),
                "auc_thin_file": roc_auc_score(test.loc[thin, "defaulted"], p[thin]),
                "approval_rate_thin_file": approved[thin].mean(),
                "default_rate_approved": test.loc[approved, "defaulted"].mean(),
            }
        )
        models[label] = m
    return pd.DataFrame(rows), models
