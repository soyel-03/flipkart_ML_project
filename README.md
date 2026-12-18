# Flipkart Customer Support CSAT Score Prediction

End-to-end Exploratory Data Analysis (UBM methodology), Holm-Bonferroni Hypothesis Testing (with effect sizes), **Pre-Assignment Leakage-Free** Machine Learning (Nested Cross-Validation + Single-Use Chronological Holdout), Binary Low-CSAT Risk Reformulation, and Algorithmic Fairness Audit on customer support interaction data.

## Business Problem & Objectives

Support operations span `Inbound`, `Outcall`, and `Email` channels across `12` issue categories and `57` sub-categories, with polarized satisfaction ratings (`69.40%` CSAT 5 vs. `13.07%` CSAT 1; `14.57%` Low-CSAT `{1, 2}` combined). Because surveys arrive post-resolution, this project addresses:
1. **Retrospective Operational Diagnosis:** Quantifying channel, category, tenure, shift, and turnaround-delay associations with dissatisfaction.
2. **Pre-Assignment Intake Risk Triage:** Predicting Low-CSAT risk strictly at ticket creation (`Issue_reported at`) without post-outcome leakage, employee proxies, or holdout reuse.

## Dataset Provenance, Privacy & Quality

- **Dataset:** [`Customer_support_data.csv`](Customer_support_data.csv) (`85,907` rows × `20` raw columns, `0` duplicate rows, `0` duplicate `Unique id`s).
- **Provenance & Licensing:** Anonymized public e-commerce customer support benchmark dataset commonly used in Flipkart/e-commerce CSAT capstones (some free-text `Customer Remarks` mention `"Shopzilla"`, indicating upstream dataset anonymization/redistribution). Used strictly for non-commercial educational and portfolio purposes.
- **Privacy Audit:** `Unique id` and `Order_id` are UUIDv4 hashes; `Agent_name`, `Supervisor`, and `Manager` appear as anonymized/synthetic names; no customer name/email/phone schema columns exist. Because `11` free-text `Customer Remarks` match `@` or 10-digit regexes, `Customer Remarks` is **excluded from modeling** and **never printed raw**.
- **Timestamp Anomaly Handling:** `3,128` rows (`3.64%`) where `issue_responded < Issue_reported at` are **excluded (`NaN`)** from retrospective response-time analysis (`n = 82,779` valid timestamps) rather than clipped to `0`.
- **Missingness:** `connected_handling_time` (`99.72%` missing) dropped; `Customer_City` (`80.12%`), `Product_category` (`79.98%`), `Item_price` (`79.97%`), and `Customer Remarks` (`66.54%`) have high sparsity.

## Leakage Prevention & Validation Architecture

1. **Strict Prediction Point (Pre-Assignment Intake — `11` raw features $\rightarrow$ `62` encoded features):**
   - **Included:** `channel_name`, `category`, `Sub-category`, `report_hour`, `report_dayofweek`, `is_weekend`, `has_order_id`, `has_item_price`, plus order-lookup context (`Product_category`, `Item_price`, `Customer_City` — verified `0` rows populated when `Order_id` is null, assuming synchronous CRM order lookup at intake).
   - **Excluded:** Post-outcome leakage (`issue_responded` / `response_time_mins`, `Customer Remarks`, `Survey_response_Date`, `connected_handling_time`), sparse/ID fields (`order_date_time`, `Unique id`, `Order_id`), and post-intake employee/team assignment attributes (`Agent_name`, `Supervisor`, `Manager`, `Tenure Bucket`, `Agent Shift`).
2. **Zero Holdout Reuse & Chronological Partitioning:**
   - **Earlier Development Set (`Jul 28 – Aug 25, 2023`):** `n = 68,091` (`79.3%`, Low-CSAT = `15.21%`) — used exclusively for Nested Stratified CV (`3` outer $\times$ `2` inner folds), dev-OOF threshold selection (`0.16`), and validation-fold permutation importance.
   - **Later Chronological Holdout (`Aug 26 – Aug 31, 2023`):** `n = 17,816` (`20.7%`, Low-CSAT = `12.11%`) — evaluated **once** on the frozen model. *(Limitation: 35-day span cannot test multi-quarter seasonality; `-3.10 pp` base-rate shift lowers raw holdout PR-AUC baseline from `0.1521` to `0.1211`.)*

## Statistical Hypothesis Testing ($\alpha = 0.05$, Holm-Bonferroni Corrected)

| Hypothesis | Test | Statistic | Effect Size | Holm Adj. P-Value | Decision |
| --- | --- | --- | --- | --- | --- |
| `channel_name` vs. `CSAT Score` | Chi-Square | $\chi^2 = 199.91$ (`df=8`) | Cramér's $V = 0.0341$ | `1.3338e-38` | Reject $H_0$ |
| `Tenure Bucket` vs. `CSAT Score` | Chi-Square | $\chi^2 = 236.19$ (`df=16`) | Cramér's $V = 0.0262$ | `1.0431e-40` | Reject $H_0$ |
| Valid `response_time_mins` vs. `CSAT Score` (`n=82,779`) | Kruskal-Wallis | $H = 3296.55$ | $\varepsilon^2 = 0.0398$ | `0.0000e+00` | Reject $H_0$ |
| `Agent Shift` vs. `CSAT Score` | Chi-Square | $\chi^2 = 179.43$ (`df=16`) | Cramér's $V = 0.0229$ | `1.0962e-29` | Reject $H_0$ |

Post-hoc Holm-corrected Mann-Whitney U tests show `9` of `10` CSAT pairs differ significantly in valid response time (`CSAT 1`: `21.0` mins, `CSAT 2`: `19.0` mins, `CSAT 3`: `12.0` mins, `CSAT 4`: `6.0` mins, `CSAT 5`: `5.0` mins); `CSAT 1 vs 2` is not significant (`p = 0.0526`). Small effect sizes highlight that statistical significance at $n > 80,000$ does not imply causation.

## Validated Modeling Results

### Task A: 5-Class CSAT Prediction (Nested Outer CV on Earlier Dev Set, $n = 68,091$)

| Model | Accuracy | Weighted F1 | Macro F1 | Balanced Acc | CSAT 1 Recall |
| --- | --- | --- | --- | --- | --- |
| `DummyClassifier(most_frequent)` | **`0.6877`** | **`0.5604`** | `0.1630` | `0.2000` | `0.0000` |
| `DummyClassifier(stratified)` | `0.5085` | `0.5078` | `0.1977` | `0.1978` | `0.1287` |
| Random Forest (Balanced) | `0.3959` | `0.4548` | **`0.2113`** | `0.2443` | **`0.3306`** |
| Logistic Regression (Balanced) | `0.3338` | `0.4088` | `0.1964` | **`0.2457`** | `0.2505` |
| HistGradientBoosting (Balanced) | `0.3089` | `0.3871` | `0.1923` | `0.2446` | `0.2523` |

### Task B: Separate Binary Low-CSAT Risk Task (`{1, 2}` vs `{3, 4, 5}`)

**Nested Outer CV (Earlier Dev Set, $n = 68,091$):**

| Binary Model | PR-AUC | ROC-AUC | F1 (at 0.50) | Balanced Acc (at 0.50) |
| --- | --- | --- | --- | --- |
| `DummyClassifier(most_frequent)` | `0.1521` | `0.5000` | `0.0000` | `0.5000` |
| `DummyClassifier(stratified)` | `0.1521` | `0.5001` | `0.1531` | `0.5001` |
| **Random Forest (Unweighted)** | **`0.2451`** | **`0.6407`** | `0.0006` *(pre-threshold)* | `0.5001` |
| HistGradientBoosting (Balanced) | `0.2449` | `0.6398` | `0.3059` | `0.5915` |
| Random Forest (Balanced) | `0.2446` | `0.6405` | **`0.3097`** | **`0.5954`** |
| Logistic Regression (Balanced) | `0.2362` | `0.6343` | `0.3034` | `0.5889` |

**Single-Use Chronological Holdout (`Aug 26 – Aug 31`, $n = 17,816$, base rate `12.11%`) — Frozen `Random Forest` (`n_estimators=120, max_depth=10, min_samples_leaf=5`, dev-OOF threshold `0.16`):**
- **PR-AUC:** `0.1842` vs. `0.1211` Dummy (`+52.1%` relative lift) | **ROC-AUC:** `0.6119` vs. `0.5000` Dummy
- **At Threshold `0.16`:** Flagged `30.41%` | Recall `0.43` | Precision `0.17` | F1 `0.2434` | Balanced Accuracy `0.5701` | Accuracy `0.68`

![Binary Holdout Evaluation](charts/binary_holdout_evaluation.png)

## Feature Importance, Fairness & Synthetic Schema Check

- **Dev Validation Permutation Importance (PR-AUC Drop):** `Sub-category` (`+0.0227`), `Item_price` (`+0.0209`), `category` (`+0.0091`), `Customer_City` (`+0.0045`), and `channel_name` (`+0.0031`). Native Gini importance overweights continuous/high-cardinality splits (`Item_price` `0.1778`, `report_hour` `0.0948`).
- **Algorithmic Fairness Audit (Holdout Predictions):**
  - `Manager`: Demographic Parity Ratio `0.878`, Equal Opportunity (TPR) Gap `0.0882` (Actual Low-CSAT `9.86%`–`16.57%`)
  - `Tenure Bucket`: DP Ratio `0.839`, EO Gap `0.1531`
  - `Agent Shift`: DP Ratio `0.780`, EO Gap `0.2486` (`Night` `n=209` flagged `35.89%`, TPR `0.6452`)
  - *Policy:* Predictions reflect ticket/channel routing and must **never** evaluate or penalize agents.
- **Synthetic Schema Validation:** Saved pipeline (`flipkart_csat_model.joblib`, excluded from git due to GitHub's 100 MB limit) was reloaded and verified on **5 synthetic tickets** (no holdout reuse).

## Project Structure & Execution

```text
├── Flipkart_Project.ipynb               # Clean-kernel executed, leakage-free notebook
├── Flipkart_Project_Presentation.pptx   # 22-slide visually inspected presentation
├── Customer_support_data.csv            # Dataset (85,907 rows x 20 cols)
├── charts/                              # Exported PNG visualizations
├── requirements.txt                     # Reproducible Python dependencies
├── README.md                            # Project documentation
└── .gitignore                           # Excludes >100MB .joblib model artifact
```

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace Flipkart_Project.ipynb
```
