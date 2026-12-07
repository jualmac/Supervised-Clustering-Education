# 04 — Explainability (TreeSHAP)

This stage decomposes every XGBoost prediction into exact additive feature contributions using **TreeSHAP**, aggregates One-Hot encoded dummy contributions back to their parent domain features, verifies Shapley additivity, and produces the SHAP contribution matrices consumed by supervised clustering.

## Source Modules

- `src/edumetric_kdd/interpretability/shap_values.py` — `make_shap`, `aggregate_shap_to_original_features`, `_compute_raw_tree_shap`, `_transform_to_regressor_input`
- `src/edumetric_kdd/pipelines/pipeline_interpretability.py` — `run_interpretability_pipeline`

---

## Step-by-Step Process

### 1. Pre-Regressor Transformation (`_transform_to_regressor_input`)
- Applies all steps of the fitted regression pipeline prior to `"regression"` (`fitted_pipeline[:-1]`), preserving encoded column names.
- Supports optional row subsampling via `--max-shap-samples` (default: all rows in both train and test splits).

### 2. Exact TreeSHAP Computation (`_compute_raw_tree_shap`)
- Runs `shap.TreeExplainer(regressor)` on CPU to compute exact per-sample SHAP values and the model's expected base value $\phi_0$.
- Includes an automatic fallback to XGBoost's native `booster.predict(dmat, pred_contribs=True)` if `shap.TreeExplainer` raises a compatibility error.

### 3. Coalition Aggregation to Parent Features (`aggregate_shap_to_original_features`)
- Low-cardinality categorical features (34 columns) are expanded into multiple One-Hot dummy columns during encoding.
- Because Shapley values are additive, the coalition contribution of a parent categorical feature $c$ is obtained by summing the SHAP values of all its dummy columns:
  $$\phi_c(x) = \sum_{d \in \text{dummies}(c)} \phi_d(x)$$
- Parent names are matched **longest-prefix-first** to avoid collisions between similarly named columns (e.g., `IN_QUADRA_ESPORTES_COBERTA` vs. `IN_QUADRA_ESPORTES`).
- Produces a clean `(n_samples × 62)` SHAP DataFrame aligned 1-to-1 with the original domain features.

### 4. Additivity Verification & Feature Importance
- Reconstructs predictions from the aggregated SHAP matrix: $\hat{y}_{\text{rec}} = \phi_0 + \sum_j \phi_j(x)$.
- Computes `additivity_max_error` and `additivity_mean_error` against `regressor.predict(X_enc)` to verify zero information loss during aggregation.
- Ranks all 62 parent features by `mean_abs_shap`, computing `mean_shap`, `std_shap`, and `importance_share`.

### 5. Logged Metrics & Artifacts
- **MLflow Metrics (`shap_train_*`, `shap_test_*`):** `base_value`, `additivity_max_error`, `additivity_mean_error`, `n_samples`, `n_active_features`, `top1_importance_share`, `top10_importance_share`.
- **MLflow Artifacts:** Feature importance JSON summaries and SHAP summary plots (rendered headless with `matplotlib` `Agg` backend).

---

## Reference Diagnostics (Latest Logged Run)

- **Train / Test SHAP samples:** `90,315` / `22,558`
- **Base value ($\phi_0$):** `5.1191`
- **Additivity max error:** `0.0000` (both train and test)
- **Active features (`mean_abs_shap > 1e-6`):** `61`
- **Top-1 / Top-10 importance share (test):** `14.53%` / `60.47%`

---

*Previous: [03 — Regression (XGBoost)](03_regression_xgboost.md) | Next: [05 — Supervised Clustering (K-Means)](05_supervised_clustering_kmeans.md)*
