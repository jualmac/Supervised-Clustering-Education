# 03 — Regression (XGBoost)

This stage trains a gradient-boosted decision tree regressor (**XGBoost**) to predict school-level SAEB average performance (`VL_NOTA_MEDIA`) from public school infrastructure, staffing, and institutional features. Beyond predictive accuracy, this model serves as the **supervised signal** whose TreeSHAP feature contributions drive downstream clustering.

## Source Modules

- `src/edumetric_kdd/models/regression_xgboost.py` — `make_regressor`, `evaluate_regression`, `cross_validate_regressor`, `tune_regressor`, `DEFAULT_XGB_PARAMS`
- `src/edumetric_kdd/pipelines/pipeline_training.py` — `run_regression_pipeline`

---

## Model Architecture & Pipeline

The regressor is wrapped in a scikit-learn `Pipeline`:
1. `preprocessing`: The `ColumnTransformer` from [02 — Splitting, Imputation & Encoding](02_splitting_imputation_and_encoding.md).
2. `feature_selection` *(optional, enabled via `--use-feature-selection`)*: `SelectKBest(score_func=f_regression, k=--n-features)` (default `k=50`).
3. `regression`: `XGBRegressor` configured via `get_device_config(mode=--device, model_type="xgboost")` (`CPU`, `GPU`, or `CUDA`).

### Default Hyperparameters (`DEFAULT_XGB_PARAMS`)

| Parameter | Default |
| :--- | :--- |
| `n_estimators` | `400` |
| `learning_rate` | `0.05` |
| `max_depth` | `6` |
| `min_child_weight` | `5` |
| `subsample` | `0.8` |
| `colsample_bytree` | `0.8` |
| `reg_alpha` | `0.1` |
| `reg_lambda` | `1.0` |
| `objective` | `reg:squarederror` |

---

## Validation, Tuning & Evaluation

1. **Mean-Predictor Baseline:** Computes a dummy constant predictor (`mean(y_train)`) on the held-out test set and logs `baseline_test_*` metrics to MLflow for reference.
2. **Optional Optuna Tuning (`--tune --n-trials N`):**
   - Uses Optuna's **TPE sampler** to minimize mean fold RMSE across leak-free `GroupKFold` CV (`--cv-splits`, default `5`), cloning the entire `Pipeline` inside every fold.
   - Logs best hyperparameters and tuning summary to MLflow.
3. **Leak-Free `GroupKFold` Cross-Validation (`cross_validate_regressor`):**
   - Evaluates the selected pipeline across `n_splits` school-grouped folds and logs `cv_<metric>_mean` and `cv_<metric>_std`.
4. **Final Fit & Held-Out Test Evaluation:**
   - Fits the final pipeline on the full training set and evaluates on both train (`train_*`) and held-out test (`test_*`) sets.
   - Predictions use `_predict_pipeline_safe` to handle CPU DataFrames safely even when trained on CUDA.
   - **Metrics Computed:** `RMSE`, `MSE`, `MAE`, `MedAE`, `MAPE`, `R²`, `Explained Variance`, `Max Error`, and `Pearson r`.
   - Logs the serialized sklearn pipeline to MLflow using `cloudpickle` (`mlflow.sklearn.log_model`).

---

## Reference Results (Latest Logged Run)

| Metric | Baseline (Test) | 5-Fold GroupKFold CV | Held-Out Test |
| :--- | :---: | :---: | :---: |
| **RMSE** | `0.7557` | `0.5670 ± 0.0018` | `0.5586` |
| **MAE** | `0.5824` | `0.4345 ± 0.0014` | `0.4285` |
| **MedAE** | `0.4714` | `0.3515 ± 0.0012` | `0.3466` |
| **R²** | `0.0000` | `0.4308 ± 0.0052` | `0.4536` |
| **Pearson r** | `0.0000` | `0.6570 ± 0.0043` | `0.6752` |

---

*Previous: [02 — Splitting, Imputation & Encoding](02_splitting_imputation_and_encoding.md) | Next: [04 — Explainability (TreeSHAP)](04_explainability_treeshap.md)*
