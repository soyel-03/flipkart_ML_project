# Flipkart Customer Support CSAT Score Prediction

End-to-end Exploratory Data Analysis (UBM methodology), Statistical Hypothesis Testing, and **Leakage-Safe** Multi-Class Machine Learning project predicting Customer Satisfaction (`CSAT Score` 1–5) on Flipkart customer support interaction data.

## Business Problem & Objectives

Flipkart processes tens of thousands of daily support interactions across `Inbound`, `Outcall`, and `Email` channels spanning `12` issue categories and `57` sub-categories. Customer satisfaction is sharply polarized (`69.40%` CSAT 5 vs. `13.07%` CSAT 1). Because post-interaction surveys arrive only after ticket resolution, the objectives are to:
1. Diagnose operational drivers of CSAT retrospectively (channels, categories, agent tenure, shifts, and response times).
2. Build a **prediction-time leakage-free** classifier operating strictly at **ticket intake / routing time** (`Issue_reported at`) to flag elevated CSAT 1 risk early.
3. Prevent preprocessing leakage, prediction-time leakage, and test-set selection leakage across the entire ML workflow.

## Dataset Description

- **File:** [`Customer_support_data.csv`](Customer_support_data.csv) (`85,907` rows × `20` raw columns, `0` duplicate rows)
- **Date Range:** `Issue_reported at` spans July 28, 2023 – August 31, 2023
- **Target (`CSAT Score`):** `5` (`69.40%` / `59,617`), `1` (`13.07%` / `11,230`), `4` (`13.06%` / `11,219`), `3` (`2.98%` / `2,558`), `2` (`1.49%` / `1,283`)
- **Missingness & Anomalies:** `connected_handling_time` (`99.72%` missing) dropped; `Customer_City`, `Product_category`, `Item_price`, and `order_date_time` (~`80%` missing); `Customer Remarks` (`66.54%` missing); `3,128` rows had `issue_responded < Issue_reported at` (clipped to `0` for retrospective EDA only).

## Methodology & Leakage Prevention

1. **Prediction-Time Audit (Intake Point):**
   - **Included (`15` intake features $\rightarrow$ `96` encoded features):** `channel_name`, `category`, `Sub-category`, `Product_category`, `Item_price`, `Customer_City`, `Tenure Bucket`, `Agent Shift`, `Manager`, `Supervisor`, plus deterministic row-level features (`report_hour`, `report_dayofweek`, `is_weekend`, `has_order_id`, `has_item_price`).
   - **Excluded (Post-Outcome Leakage / Identifiers):** `issue_responded` (`response_time_mins`), `Customer Remarks` (post-survey sentiment), `Survey_response_Date`, `connected_handling_time`, `order_date_time`, `Unique id`, `Order_id`, and `Agent_name` (`1,371` unique IDs).
2. **Zero Preprocessing Leakage:** `SimpleImputer`, `FunctionTransformer(np.log1p)`, `StandardScaler`, and `OneHotEncoder(max_categories=15, handle_unknown='ignore')` run strictly inside a Scikit-learn `ColumnTransformer` + `Pipeline`.
3. **Zero Test-Set Leakage:** Models (`Logistic Regression`, `Decision Tree`, `Random Forest`, `HistGradientBoostingClassifier` with `class_weight='balanced'`) were tuned and compared exclusively via **3-Fold Stratified CV** on `X_train` (`68,725` rows). The winning pipeline was frozen before evaluating the untouched test set (`X_test`, `17,182` rows) once.

## EDA & Hypothesis Testing Summary

- **22 UBM Visualizations:** Saved in [`charts/`](charts/), covering target polarization, channel/category/sub-category volume & CSAT, daily drift, retrospective response-time differences, and channel × tenure heatmaps.
- **Hypothesis Testing ($\alpha = 0.05$, Holm-Bonferroni corrected):**

| Hypothesis | Test | Statistic | Holm Adj. P-Value | Decision |
| --- | --- | --- | --- | --- |
| `channel_name` vs. `CSAT Score` | Chi-Square Independence | $\chi^2 = 199.9119$ (`df=8`) | `1.3338e-38` | Reject $H_0$ |
| `Tenure Bucket` vs. `CSAT Score` | Chi-Square Independence | $\chi^2 = 236.1914$ (`df=16`) | `1.0431e-40` | Reject $H_0$ |
| Retrospective `response_time_mins` vs. `CSAT Score` | Kruskal-Wallis H-Test | $H = 3189.8413$ | `0.0000e+00` | Reject $H_0$ |
| `Agent Shift` vs. `CSAT Score` | Chi-Square Independence | $\chi^2 = 179.4292$ (`df=16`) | `1.0962e-29` | Reject $H_0$ |

- **Post-Hoc Analysis (H3):** Holm-corrected pairwise Mann-Whitney U tests confirmed statistically significant differences across all 10 CSAT pairs (e.g., median retrospective response time: `19.0` mins for CSAT 1 vs. `4.0` mins for CSAT 5). *Note: Associations do not prove causation.*

## Validated Model Performance

### 3-Fold Stratified Cross-Validation (Training Set Only, $n = 68,725$)

| Model | Baseline CV W-F1 | Tuned CV W-F1 | Tuned CV Accuracy | Tuned CV Balanced Acc | Tuned CV Macro F1 |
| --- | --- | --- | --- | --- | --- |
| **Random Forest** (`n_estimators=150, max_depth=15, min_samples_leaf=2`) | `0.4672` | **`0.5074`** | `0.4705` | `0.2455` | `0.2280` |
| HistGradientBoosting (`max_iter=150, max_depth=10, learning_rate=0.1`) | `0.3989` | `0.4043` | `0.3279` | `0.2482` | `0.1985` |
| Logistic Regression (`C=0.01`) | `0.3801` | `0.3972` | `0.3197` | `0.2522` | `0.1951` |
| Decision Tree (`max_depth=8, min_samples_leaf=10`) | `0.2521` | `0.3457` | `0.2754` | `0.2326` | `0.1597` |

### Final Evaluation of Frozen Random Forest (Tuned)

- **Untouched Stratified Test Set ($n = 17,182$):** Accuracy `0.4516` | Balanced Accuracy `0.2446` | Weighted Precision `0.5662` | Weighted F1 `0.4941` | Macro F1 `0.2236` | Weighted OvR ROC-AUC `0.5863` (CSAT 1 Recall `0.40`, CSAT 5 F1 `0.63`).
- **Chronological Holdout Check (Aug 26–31, $n = 17,816$):** Accuracy `0.4060` | Balanced Accuracy `0.2277` | Weighted F1 `0.4653` | Macro F1 `0.1982`.

![CV Model Comparison](charts/model_cv_comparison.png)

## Key Findings, Recommendations & Limitations

- **Interpretability:** Gini tree importances highlight `report_hour`, `Item_price`, `Supervisor`, `Agent Shift`, and `channel_name`; raw permutation importance on test Weighted F1 highlights `Customer_City`, `has_item_price`, `has_order_id`, and `Item_price` as positive contributors.
- **Recommendations:** Improve `Email` templates/workflows, enforce response-time SLAs targeting `>15` minute delays, mentor `On Job Training` agents on `Returns`/`Reverse Pickup Enquiry`, and use intake predictions solely as a QA triage aid.
- **Limitations:** ~`80%` missingness in product/city/price metadata, extreme rarity of CSAT 2–3 (`< 4.5%` combined), 1-month dataset window with mild late-August drift, and lower discrimination when excluding post-outcome leakage (proving real-time interaction quality drives most CSAT variance).

## Project Structure

```text
├── Flipkart_Project.ipynb               # Complete executed, leakage-safe notebook
├── Flipkart_Project_Presentation.pptx   # 22-slide corporate presentation
├── Customer_support_data.csv            # Original dataset (85,907 rows x 20 cols)
├── charts/                              # 27 generated PNG visualizations
├── requirements.txt                     # Python dependencies
├── README.md                            # Project documentation
└── .gitignore                           # Excludes >100MB .joblib model artifact
```

## Installation & Execution

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace Flipkart_Project.ipynb
```

Running the notebook regenerates `flipkart_csat_model.joblib` locally and validates reload + prediction schema on unseen test records.
