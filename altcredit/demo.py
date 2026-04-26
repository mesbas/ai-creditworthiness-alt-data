"""End-to-end demo: governance check, model comparison, fairness, reasons, model card.

Run with:  python -m altcredit.demo
"""

from __future__ import annotations

from pathlib import Path

from .data import ALTERNATIVE, TRADITIONAL, generate_applicants
from .fairness import fairness_report
from .governance import GovernanceError, default_register, model_card
from .model import CreditModel, compare_models, cutoff_for_approval_rate
from .reasons import adverse_action_reasons

APPROVAL_RATE = 0.70


def main(out_dir: str = "reports") -> None:
    data = generate_applicants()
    train, test = data.iloc[:7000], data.iloc[7000:].reset_index(drop=True)
    register = default_register()

    print("1) Governance gate")
    try:
        CreditModel(TRADITIONAL + ["zip_risk_index"]).fit(train, register=register)
    except GovernanceError as exc:
        print(f"   blocked as expected -> {exc}\n")

    print("2) Traditional vs. traditional + alternative data (holdout)")
    comparison, models = compare_models(
        train,
        test,
        {"traditional": TRADITIONAL, "traditional+alt": TRADITIONAL + ALTERNATIVE},
        register=register,
        approval_rate=APPROVAL_RATE,
    )
    print(comparison.round(3).to_string(index=False), "\n")

    print(f"3) Fairness at a {APPROVAL_RATE:.0%} overall approval rate")
    approvals = {}
    for label, m in models.items():
        p = m.predict_pd(test)
        approvals[label] = p <= cutoff_for_approval_rate(p, APPROVAL_RATE)
    fair = fairness_report(test, approvals)
    print(fair.round(3).to_string(index=False), "\n")

    print("4) Adverse-action reasons for a declined applicant")
    best = models["traditional+alt"]
    declined = test[~approvals["traditional+alt"]].iloc[0]
    print(f"   {declined['applicant_id']}  PD={best.predict_pd(declined.to_frame().T)[0]:.2f}")
    for _, text, c in adverse_action_reasons(best, declined):
        print(f"   - {text}  ({c:+.2f})")

    Path(out_dir).mkdir(exist_ok=True)
    best.name, best.version = "credit-pd-alt", "0.1.0"
    card = model_card(best, comparison, fair, register, owner="Credit Risk Analytics")
    path = Path(out_dir) / "model_card.md"
    path.write_text(card, encoding="utf-8")
    print(f"\n5) Model card written to {path}")


if __name__ == "__main__":
    main()
