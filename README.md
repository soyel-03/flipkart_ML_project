# Flipkart Customer Support CSAT Score Prediction

End-to-end Exploratory Data Analysis (UBM methodology), Holm-Bonferroni Hypothesis Testing, **Pre-Assignment Leakage-Safe** Machine Learning (Nested Cross-Validation + Chronological Holdout), Binary Low-CSAT Risk Reformulation, and Fairness Audit on Flipkart customer support interaction data.

## Business Problem & Objectives

Flipkart processes tens of thousands of daily support tickets across `Inbound`, `Outcall`, and `Email` channels spanning `12` issue categories and `57` sub-categories. Customer satisfaction is sharply polarized (`69.40%` CSAT 5 vs. `13.07%` CSAT 1; `14.57%` Low-CSAT `{1, 2}` combined). Because surveys are submitted post-resolution, this project addresses two goals:
1. **Retrospective Operational Diagnosis:** Identify channel, category, tenure, shift, and response-delay patterns associated with dissatisfaction.
2. **Pre-Assignment Intake Risk Prediction:** Build leakage-free pipelines operating strictly at ticket creation (`Issue_reported at`) before agent assignment or response.

## Dataset Description

- **File:** [`Customer_support_data.csv`](Customer_support_data.csv) (`85,907` rows × `20` raw columns, `0` duplicate rows)
- **Date Range:** `Issue_reported at` spans July 28, 2023 – August 31, 2023 (`35` days)
- **5-Class Target (`CSAT Score`):** `5` (`69.40%` / `59,617`), `1` (`13.07%` / `11,230`), `4` (`13.06%` / `11,219`), `3` (`2.98%` / `2,558`), `2` (`1.49%` / `1,283`)
- **Binary Low-CSAT Target (`{1, 2}` vs `{3, 4, 5}`):** `14.57%` positive (`12,513` rows)
- **Data Quality:** `connected_handling_time` (`99.72%` missing) dropped; `Customer_City` (`80.12%`), `Product_category` (`79.98%`), `Item_price` (`79.97%`), and `Customer Remarks` (`66.54%`) have high missingness; `3,128` rows (`3.64%`) had `issue_responded < Issue_reported at` (clipped to `0` for retrospective EDA only).

## Leakage Prevention & Validation Architecture

1. **Strict Prediction Point (Pre-Assignment Intake — `11` raw features $\rightarrow$ `62` encoded features):**
   - **Included:** `channel_name`, `category`, `Sub-category`, `Product_category`, `Item_price`, `Customer_City`, plus deterministic intake features (`report_hour`, `report_dayofweek`, `is_weekend`, `has_order_id`, `has_item_price`).
   - **Excluded (Post-Outcome Leakage & Employee Proxies):** `issue_responded` (`response_time_mins`), post-survey `Customer Remarks`, `Survey_response_Date`, `connected_handling_time`, `order_date_time`, IDs (`Unique id`, `Order_id`, `Agent_name`), and post-intake employee/team assignment attributes (`Supervisor`, `Manager`, `Tenure Bucket`, `Agent Shift`).
2. **True Chronological Split (Reserved Before Tuning):**
   - **Earlier Development Set (`Jul 28 – Aug 25, 2023`):** `n = 68,091` (`79.3%`, Low-CSAT = `15.21%`)
   - **Later Chronological Holdout (`Aug 26 – Aug 31, 2023`):** `n = 17,816` (`20.7%`, Low-CSAT = `12.11%`)
3. **Zero Preprocessing & Tuning Leakage:** `SimpleImputer`, `FunctionTransformer(np.log1p)`, `StandardScaler`, and `OneHotEncoder(max_categories=15, handle_unknown='ignore')` fit strictly inside `Pipeline`/`ColumnTransformer` folds during **Nested Stratified CV** (`3` outer $\times$ `2` inner folds).

## EDA & Statistical Hypothesis Testing ($\alpha = 0.05$, Holm-Bonferroni Corrected)

- **22 UBM Charts** in [`charts/`](charts/), plus model comparison, threshold, holdout PR/ROC/confusion matrix, permutation importance, and fairness audit plots.

| Hypothesis | Test | Statistic | Holm Adj. P-Value | Decision |
| --- | --- | --- | --- | --- |
| `channel_name` vs. `CSAT Score` | Chi-Square Independence | $\chi^2 = 199.9119$ (`df=8`) | `1.3338e-38` | Reject $H_0$ |
| `Tenure Bucket` vs. `CSAT Score` | Chi-Square Independence | $\chi^2 = 236.1914$ (`df=16`) | `1.0431e-40` | Reject $H_0$ |
| Retrospective `response_time_mins` vs. `CSAT Score` | Kruskal-Wallis H-Test | $H = 3189.8413$ | `0.0000e+00` | Reject $H_0$ |
| `Agent Shift` vs. `CSAT Score` | Chi-Square Independence | $\chi^2 = 179.4292$ (`df=16`) | `1.0962e-29` | Reject $H_0$ |

Post-hoc Holm-corrected Mann-Whitney U tests confirmed significant differences across all 10 CSAT pairs (median retrospective delay: `19.0` mins for CSAT 1 vs. `4.0` mins for CSAT 5). *Statistical association does not prove causation.*

## Validated Modeling Results (Nested CV + Chronological Holdout)

### Task A: 5-Class CSAT Prediction (Nested Outer CV on Earlier Dev Set, $n = 68,091$)

| Model | Accuracy | Weighted F1 | Macro F1 | Balanced Acc | CSAT 1 Recall |
| --- | --- | --- | --- | --- | --- |
| `DummyClassifier(most_frequent)` | **`0.6877`** | **`0.5604`** | `0.1630` | `0.2000` | `0.0000` |
| `DummyClassifier(stratified)` | `0.5085` | `0.5078` | `0.1977` | `0.1978` | `0.1287` |
| Random Forest (Balanced) | `0.3959` | `0.4548` | **`0.2113`** | `0.2443` | **`0.3306`** |
| Logistic Regression (Balanced) | `0.3338` | `0.4088` | `0.1964` | **`0.2457`** | `0.2505` |
| HistGradientBoosting (Balanced) | `0.3089` | `0.3871` | `0.1923` | `0.2446` | `0.2523` |

*Honest Finding:* Balanced 5-class models improve Balanced Accuracy and CSAT 1 Recall over dummy baselines, but do **not** surpass the majority dummy on raw Accuracy or Weighted F1.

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

**Frozen Model (`Random Forest`, `n_estimators=120, max_depth=10, min_samples_leaf=5`, dev-OOF threshold `0.16`) on Untouched Chronological Holdout (`Aug 26 – Aug 31`, $n = 17,816$, base rate `12.11%`):**
- **PR-AUC:** `0.1842` vs. `0.1211` Dummy (`+52.1%` relative lift)
- **ROC-AUC:** `0.6119` vs. `0.5000` Dummy
- **At Frozen Threshold `0.16`:** Flags `30.4%` of tickets, captures `43%` of Low-CSAT tickets (`Precision = 0.17`, `F1 = 0.2434`, `Balanced Accuracy = 0.5701`, `Accuracy = 68%`).

![Binary Holdout Evaluation](charts/binary_holdout_evaluation.png)

## Feature Importance, Fairness & Limitations

- **Permutation Importance (Unseen CV Folds PR-AUC Drop):** `Sub-category` (`+0.0227`), `Item_price` (`+0.0209`), `category` (`+0.0091`), `Customer_City` (`+0.0045`), and `channel_name` (`+0.0031`) are consistent positive contributors. Near-zero/negative values (`report_dayofweek`, `is_weekend`) reflect low signal and correlation with `report_hour`.
- **Fairness & Responsible Use:** Group audit on the holdout set shows Low-CSAT rates vary across Managers (`9.86%` to `16.57%`) and Shifts (`11.06%` to `14.83%`), reflecting queue/channel routing rather than employee fault. Predictions must strictly guide **queue triage** and **never evaluate or penalize agents**.
- **Limitations:** Short 35-day dataset horizon, ~`80%` missingness in order/product metadata, and moderate intake discrimination (`ROC-AUC 0.612`).

## Project Structure & Execution

```text
├── Flipkart_Project.ipynb               # Audited, leakage-safe notebook (executed end-to-end)
├── Flipkart_Project_Presentation.pptx   # 22-slide corporate presentation
├── Customer_support_data.csv            # Original dataset (85,907 rows x 20 cols)
├── charts/                              # Exported PNG charts
├── requirements.txt                     # Reproducible Python dependencies
├── README.md                            # Project documentation
└── .gitignore                           # Excludes >100MB .joblib model artifact
```

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace Flipkart_Project.ipynb
```
