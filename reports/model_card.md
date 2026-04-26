# Model card: credit-pd-alt

- **Version:** 0.1.0
- **Owner:** Credit Risk Analytics
- **Generated:** 2026-11-26
- **Intended use:** estimate probability of default for unsecured consumer loans; decision support for underwriters, with adverse-action reasons for every decline.
- **Not for:** marketing eligibility, employment, insurance or tenant screening.

## Features and data sources

| Feature | Category | Source | Consent | Approved |
|---|---|---|---|---|
| `bureau_score` | traditional | credit bureau | yes | yes |
| `dti` | traditional | application + bureau tradelines | yes | yes |
| `thin_file` | traditional | credit bureau | yes | yes |
| `rent_on_time_rate` | alternative | rent-reporting service (consumer-permissioned) | yes | yes |
| `utility_on_time_rate` | alternative | utility payment data (consumer-permissioned) | yes | yes |
| `cashflow_volatility` | alternative | bank-account data via open banking (consumer-permissioned) | yes | yes |
| `months_at_employer` | alternative | payroll / employment verification | yes | yes |

**Blocked features:** `zip_risk_index` (strong proxy for a protected class; fails disparate-impact review)

## Performance (holdout)

| model           |   auc_all |   auc_thin_file |   approval_rate_thin_file |   default_rate_approved |
|:----------------|----------:|----------------:|--------------------------:|------------------------:|
| traditional     |     0.773 |           0.638 |                     0.684 |                   0.101 |
| traditional+alt |     0.815 |           0.820 |                     0.678 |                   0.082 |

## Fairness (holdout, equal overall approval rate)

| model           |   approval_rate_A |   approval_rate_B |   adverse_impact_ratio |   equal_opportunity_gap | passes_four_fifths   |
|:----------------|------------------:|------------------:|-----------------------:|------------------------:|:---------------------|
| traditional     |             0.722 |             0.667 |                  0.923 |                   0.028 | True                 |
| traditional+alt |             0.714 |             0.679 |                  0.951 |                   0.008 | True                 |

Adverse impact ratio is group B's approval rate divided by group A's; the common four-fifths screen flags values below 0.80. Equal-opportunity gap is the difference in approval rates among applicants who did not default.

## Limitations

- Trained on synthetic data. Revalidate on real portfolio data before any use.
- Alternative data coverage is uneven; missing-data handling must be reviewed per source.
- Fairness metrics depend on the cutoff; recompute whenever the cutoff or policy changes.
