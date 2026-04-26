"""AI-driven creditworthiness analytics with alternative data, governance and fairness checks."""

from .fairness import adverse_impact_ratio, equal_opportunity_gap, fairness_report
from .governance import DataSource, DataSourceRegister, GovernanceError, default_register
from .model import CreditModel, compare_models
from .reasons import adverse_action_reasons

__all__ = [
    "CreditModel",
    "DataSource",
    "DataSourceRegister",
    "GovernanceError",
    "adverse_action_reasons",
    "adverse_impact_ratio",
    "compare_models",
    "default_register",
    "equal_opportunity_gap",
    "fairness_report",
]

__version__ = "0.1.0"
