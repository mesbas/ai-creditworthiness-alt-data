# AI-Driven Creditworthiness Analytics with Alternative Data

A governed credit-risk pipeline that adds consumer-permissioned alternative data (rent, utilities, bank cash flow, employment tenure) to a traditional bureau model. Before anything ships, it checks whether the result is more accurate, fairer and explainable.

This repository is a companion implementation of the paper:

> **M. H. Sazu (2026).** *AI-Driven Creditworthiness Analytics in Enterprise Financial Systems: A Framework for Alternative Data Integration, Governance, and Regulatory Alignment.*

## What it demonstrates

| Framework pillar | Implementation |
|---|---|
| **Alternative data integration** | Traditional vs. traditional+alt model comparison on the same holdout and at the same approval rate (`altcredit/model.py`) |
| **Data governance** | A data-source register. Each feature needs a source, permissible purpose, consumer consent and approval. Proxy features are blocked and cannot be approved (`altcredit/governance.py`) |
| **Fairness** | Adverse impact ratio (four-fifths screen) and equal-opportunity gap. The protected attribute is used only for evaluation, never as an input (`altcredit/fairness.py`) |
| **Regulatory alignment** | Exact adverse-action reasons from an interpretable model, plus a generated model card with intended use, data lineage, performance, fairness and limitations (`altcredit/reasons.py`, `reports/model_card.md`) |

## Quick start

```bash
pip install -e ".[dev]"
python -m altcredit.demo
pytest
```

Results on the synthetic holdout (3,000 applicants, 70% approval rate):

| model | AUC (all) | AUC (thin file) | default rate among approved | adverse impact ratio |
|---|---|---|---|---|
| traditional | 0.773 | 0.638 | 10.1% | 0.923 |
| traditional + alt | **0.815** | **0.820** | **8.2%** | **0.951** |

The biggest gain is for thin-file applicants, whose bureau score carries little signal. That's where alternative data widens access without raising losses. At the same approval rate, defaults among approved applicants drop and the approval gap between groups narrows.

The governance gate blocks a geographic risk index that proxies for a protected class:

```
feature set failed governance review:
  zip_risk_index: prohibited (strong proxy for a protected class; fails disparate-impact review)
```

## Synthetic data

`altcredit/data.py` generates applicants from a latent credit quality. Thick-file bureau scores reflect that quality well. Thin-file scores (more common in group B) are noisy. Alternative signals carry information for everyone. No real consumer data is used.

## Extending

- Swap in gradient boosting with monotonic constraints and SHAP-based reasons
- Add reject inference for applicants who were declined historically
- Score drift and fairness monitoring per vintage
- Add a less-discriminatory-alternative search over cutoffs and feature sets

## License

MIT
