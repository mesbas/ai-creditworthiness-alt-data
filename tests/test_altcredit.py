import numpy as np
import pytest

from altcredit import (
    CreditModel,
    DataSource,
    DataSourceRegister,
    GovernanceError,
    adverse_action_reasons,
    adverse_impact_ratio,
    compare_models,
    default_register,
    equal_opportunity_gap,
)
from altcredit.data import ALTERNATIVE, TRADITIONAL, generate_applicants
from altcredit.governance import model_card
from altcredit.fairness import fairness_report


@pytest.fixture(scope="module")
def split():
    data = generate_applicants(n=8000, seed=5)
    return data.iloc[:5600], data.iloc[5600:].reset_index(drop=True)


@pytest.fixture(scope="module")
def results(split):
    train, test = split
    return compare_models(
        train, test, {"traditional": TRADITIONAL, "alt": TRADITIONAL + ALTERNATIVE}, register=default_register()
    )


def test_protected_attribute_never_a_feature():
    assert "group" not in TRADITIONAL + ALTERNATIVE


def test_alt_data_improves_discrimination_especially_for_thin_files(results):
    comparison, _ = results
    trad, alt = comparison.set_index("model").loc["traditional"], comparison.set_index("model").loc["alt"]
    assert alt.auc_all > trad.auc_all
    assert alt.auc_thin_file - trad.auc_thin_file > alt.auc_all - trad.auc_all


def test_alt_data_lowers_losses_at_same_approval_rate(results):
    comparison, _ = results
    c = comparison.set_index("model")
    assert c.loc["alt", "default_rate_approved"] < c.loc["traditional", "default_rate_approved"]


def test_register_blocks_prohibited_proxy(split):
    train, _ = split
    with pytest.raises(GovernanceError, match="prohibited"):
        CreditModel(TRADITIONAL + ["zip_risk_index"]).fit(train, register=default_register())


def test_prohibited_feature_cannot_be_approved():
    with pytest.raises(GovernanceError):
        default_register().approve("zip_risk_index")


def test_unregistered_and_unconsented_features_blocked():
    reg = DataSourceRegister()
    reg.add(DataSource("social_media_score", "scraper", "alternative", True, consumer_consent=False, approved=True))
    with pytest.raises(GovernanceError) as exc:
        reg.validate(["social_media_score", "mystery_feature"])
    assert "consumer consent" in str(exc.value) and "not registered" in str(exc.value)


def test_fairness_metrics_math():
    approved = np.array([1, 1, 1, 0, 1, 0, 0, 0], bool)
    group = np.array(["A", "A", "A", "A", "B", "B", "B", "B"])
    defaulted = np.array([0, 0, 1, 0, 0, 0, 1, 1])
    assert adverse_impact_ratio(approved, group) == pytest.approx(0.25 / 0.75)
    # among repayers: A approved 2/3, B approved 1/2
    assert equal_opportunity_gap(approved, group, defaulted) == pytest.approx(2 / 3 - 1 / 2)


def test_reasons_are_risk_increasing_and_readable(results, split):
    _, test = split
    _, models = results
    m = models["alt"]
    p = m.predict_pd(test)
    worst = test.iloc[int(np.argmax(p))]
    reasons = adverse_action_reasons(m, worst)
    assert reasons and all(c > 0 for _, _, c in reasons)
    assert all(isinstance(t, str) and t for _, t, _ in reasons)


def test_model_card_has_required_sections(results, split):
    _, test = split
    comparison, models = results
    m = models["alt"]
    p = m.predict_pd(test)
    fair = fairness_report(test, {"alt": p <= np.quantile(p, 0.7)})
    card = model_card(m, comparison, fair, default_register(), owner="team")
    for section in ["## Features and data sources", "## Performance", "## Fairness", "## Limitations", "zip_risk_index"]:
        assert section in card
