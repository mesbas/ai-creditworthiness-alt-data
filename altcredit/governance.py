"""Data-source register and model card.

Every feature a credit model uses must be registered with its source, its
permissible purpose and consent basis, and an approval. Features flagged as
prohibited (for example, likely proxies for a protected class) are blocked
even if someone tries to approve them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date


class GovernanceError(RuntimeError):
    pass


@dataclass
class DataSource:
    feature: str
    source: str
    category: str  # traditional | alternative
    permissible_purpose: bool
    consumer_consent: bool
    approved: bool = False
    prohibited: bool = False
    notes: str = ""

    @property
    def usable(self) -> bool:
        return self.approved and self.permissible_purpose and self.consumer_consent and not self.prohibited


@dataclass
class DataSourceRegister:
    sources: dict[str, DataSource] = field(default_factory=dict)

    def add(self, src: DataSource) -> None:
        self.sources[src.feature] = src

    def approve(self, feature: str) -> None:
        src = self.sources[feature]
        if src.prohibited:
            raise GovernanceError(f"'{feature}' is prohibited and cannot be approved: {src.notes}")
        src.approved = True

    def validate(self, features: list[str]) -> None:
        problems = []
        for f in features:
            src = self.sources.get(f)
            if src is None:
                problems.append(f"{f}: not registered")
            elif src.prohibited:
                problems.append(f"{f}: prohibited ({src.notes})")
            elif not src.usable:
                missing = [
                    name
                    for name, ok in [
                        ("approval", src.approved),
                        ("permissible purpose", src.permissible_purpose),
                        ("consumer consent", src.consumer_consent),
                    ]
                    if not ok
                ]
                problems.append(f"{f}: missing {', '.join(missing)}")
        if problems:
            raise GovernanceError("feature set failed governance review:\n  " + "\n  ".join(problems))


def default_register() -> DataSourceRegister:
    reg = DataSourceRegister()
    for f, src in [
        ("bureau_score", "credit bureau"),
        ("dti", "application + bureau tradelines"),
        ("thin_file", "credit bureau"),
    ]:
        reg.add(DataSource(f, src, "traditional", True, True, approved=True))
    for f, src in [
        ("rent_on_time_rate", "rent-reporting service (consumer-permissioned)"),
        ("utility_on_time_rate", "utility payment data (consumer-permissioned)"),
        ("cashflow_volatility", "bank-account data via open banking (consumer-permissioned)"),
        ("months_at_employer", "payroll / employment verification"),
    ]:
        reg.add(DataSource(f, src, "alternative", True, True, approved=True))
    reg.add(
        DataSource(
            "zip_risk_index",
            "geographic risk vendor",
            "alternative",
            permissible_purpose=True,
            consumer_consent=False,
            prohibited=True,
            notes="strong proxy for a protected class; fails disparate-impact review",
        )
    )
    return reg


def model_card(model, comparison, fairness, register: DataSourceRegister, owner: str) -> str:
    lines = [
        f"# Model card: {model.name}",
        "",
        f"- **Version:** {model.version}",
        f"- **Owner:** {owner}",
        f"- **Generated:** {date.today().isoformat()}",
        "- **Intended use:** estimate probability of default for unsecured consumer loans; "
        "decision support for underwriters, with adverse-action reasons for every decline.",
        "- **Not for:** marketing eligibility, employment, insurance or tenant screening.",
        "",
        "## Features and data sources",
        "",
        "| Feature | Category | Source | Consent | Approved |",
        "|---|---|---|---|---|",
    ]
    for f in model.features:
        s = register.sources[f]
        lines.append(f"| `{f}` | {s.category} | {s.source} | {'yes' if s.consumer_consent else 'no'} | {'yes' if s.approved else 'no'} |")
    blocked = [s for s in register.sources.values() if s.prohibited]
    if blocked:
        lines += ["", "**Blocked features:** " + "; ".join(f"`{s.feature}` ({s.notes})" for s in blocked)]
    lines += ["", "## Performance (holdout)", "", comparison.to_markdown(index=False, floatfmt=".3f")]
    lines += ["", "## Fairness (holdout, equal overall approval rate)", "", fairness.to_markdown(index=False, floatfmt=".3f")]
    lines += [
        "",
        "Adverse impact ratio is group B's approval rate divided by group A's; the common four-fifths "
        "screen flags values below 0.80. Equal-opportunity gap is the difference in approval rates "
        "among applicants who did not default.",
        "",
        "## Limitations",
        "",
        "- Trained on synthetic data. Revalidate on real portfolio data before any use.",
        "- Alternative data coverage is uneven; missing-data handling must be reviewed per source.",
        "- Fairness metrics depend on the cutoff; recompute whenever the cutoff or policy changes.",
    ]
    return "\n".join(lines) + "\n"
