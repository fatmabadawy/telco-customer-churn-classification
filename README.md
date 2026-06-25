# Telco Customer Churn — Classification Capstone

End-to-end machine learning project predicting customer churn on the IBM Telco Customer Churn dataset (7,043 customers, ~26.5% churn rate). Built as a leak-free, stratified classification pipeline with explicit metric, threshold, and calibration justification — not just a model with the highest accuracy.

## Problem

Every churned customer is lost revenue. The retention team can offer a discount to customers flagged as likely to leave, but every offer costs money, so flagging everyone isn't an option. The goal: build a model that identifies likely churners, and choose an operating threshold that reflects the real cost trade-off (a missed churner costs far more than a wasted discount).

## Highlights

- **Leak-free pipeline**: stratified train/test split performed before any learned step; imputation, scaling, encoding, and SMOTE all fit exclusively inside a single `Pipeline`/`ColumnTransformer`, never on the full dataset or before the split.
- **7 models compared** (`Baseline`, `Logistic Regression`, `KNN`, `Naive Bayes`, `Decision Tree`, `Random Forest`, `Gradient Boosting`) with stratified 5-fold cross-validation.
- **Accuracy rejected as the headline metric** — the baseline hits 73% accuracy while catching zero churners. `F1` and `PR-AUC` used instead, with a written justification for why `PR-AUC` is trusted over `ROC-AUC` on this imbalanced target.
- **Calibration check caught a real problem**: `Naive Bayes` had the top raw `F1` (0.598), but its `predict_proba` output was badly miscalibrated (non-monotonic against real outcomes). The final model — `Logistic Regression` + `SMOTE` — was chosen instead for trustworthy probabilities, since the threshold decision below depends on them.
- **Threshold tuned as a business decision**, not left at the 0.5 default — moved to 0.35, justified with an explicit false-negative vs. false-positive cost argument and a supporting cost curve.
- **Imbalance levers compared honestly**: `class_weight="balanced"` vs `SMOTE` (applied inside the pipeline to avoid leaking synthetic neighbors across the train/test split).
- **Hyperparameter tuning** with `GridSearchCV`, scored on `F1`, inside the pipeline — and the test set touched only once, at the end, for an honest final evaluation.
- **Feature engineering**: `TenureGroup`, `ChargesPerTenure`, `NumAddonServices`, and `HasInternet` — two of these (`ChargesPerTenure`, `NumAddonServices`) ranked in the top 4 most important features by permutation importance, validating that they added real signal.

## Final Results

| Metric | Value |
|---|---|
| Model | Logistic Regression + SMOTE (tuned) |
| Operating threshold | 0.35 |
| Recall (Churn) | 90% |
| Precision (Churn) | 45% |
| F1 (Churn) | 0.60 |
| ROC-AUC | 0.84 |
| PR-AUC | 0.64 |

At the chosen threshold, the model catches ~90% of customers who will actually churn (vs. 83% at the default 0.50 threshold), at the cost of a higher false-positive rate — a deliberate trade-off given that a missed churner is far more expensive than a wasted retention offer.

## Top Churn Drivers (Permutation Importance)

1. `tenure` — new customers (first 12 months) are disproportionately likely to churn
2. `Contract` — month-to-month customers are the highest-risk segment
3. `ChargesPerTenure` *(engineered)* — how much a customer pays relative to tenure
4. `NumAddonServices` *(engineered)* — customers with few/no add-ons (security, backup, tech support, streaming) churn more

## Repository Contents

| File | Description |
|---|---|
| `Telco_Churn_Classification_Capstone.ipynb` | Full notebook — EDA, pipeline, model comparison, metric/threshold justification, imbalance handling, calibration check, tuning, final evaluation |
| `final_model.joblib` | Saved final pipeline (preprocessing + SMOTE + tuned Logistic Regression) |
| `Churn_Project_Report.docx` / `.pdf` | 2-page business report — recommendation, operating point, limitations |

## Dataset

[IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d) — 7,043 customers, 20 raw features (contract, services, tenure, charges...), binary target `Churn`.

## Tech Stack

`Python` · `pandas` · `scikit-learn` · `imbalanced-learn` (SMOTE) · `matplotlib` / `seaborn` · `joblib`

## Key Lessons Demonstrated

- Data leakage isn't just "imputing before splitting" — it also applies to oversampling (SMOTE), scaling, and encoding. Everything learned from the data must be fit only on training folds.
- The model with the best raw score on your chosen metric isn't automatically the right model to ship — calibration matters whenever downstream decisions depend on the actual probability values, not just the ranking.
- A threshold is a business decision with a cost argument behind it, not a default left at 0.5.
