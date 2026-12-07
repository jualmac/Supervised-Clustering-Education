# 02 — Splitting, Imputation & Encoding

This stage prepares the curated longitudinal dataset for supervised modeling and downstream interpretability without temporal or school-level data leakage. It produces two parallel representations of the features:

1. **Model-ready encoded matrices** (via `ColumnTransformer`) for XGBoost training and TreeSHAP computation.
2. **Original-unit imputed DataFrames** (via `FeatureDomainImputer`) for cluster profiling and SkopeRules rule extraction.

## Source Modules

- `src/edumetric_kdd/pipelines/pipeline_data.py` — `run_train_test_split`
- `src/edumetric_kdd/pipelines/pipeline_imputation.py` — `sanitize_nullable_dtypes`, `FeatureDomainImputer`, `run_feature_imputation`
- `src/edumetric_kdd/pipelines/pipeline_encoding.py` — `NullableNumericCaster`, `FrequencyEncoder`, `run_encoding_pipeline`

---

## Step-by-Step Process

### 1. Leak-Free Longitudinal Split (`run_train_test_split`)
- Because each school (`CO_ENTIDADE`) appears up to four times across modeling years (`2019`, `2021`, `2023`, `2025`), a standard random split would leak school-specific infrastructure patterns between train and test.
- Uses `sklearn.model_selection.GroupShuffleSplit` grouped by `CO_ENTIDADE` (`test_size=0.2`, `random_state=42` by default), guaranteeing **zero school overlap** between training and test partitions.
- Separates features (`X_train`, `X_test`) from target (`y_train`, `y_test`) while retaining group IDs for `GroupKFold` cross-validation.

### 2. Domain-Scale Imputation (`FeatureDomainImputer`)
Used for **human-readable cluster profiling** and **SkopeRules rule extraction**, where standardized or one-hot encoded values would obscure real-world thresholds:
- **Nullable dtype sanitization (`sanitize_nullable_dtypes`):** Converts pandas nullable `Int64`/`Float64`/`boolean` columns (`pd.NA`) to standard `float64` with `np.nan`.
- **Fit strictly on `X_train`:**
  - Numerical features → `SimpleImputer(strategy="median")`.
  - Categorical features → training-set mode per column (with `-1.0` fallback if a column is entirely null), rounded to integer codes on transform.
- Logs `train_missing_cells_before/after` and `test_missing_cells_before/after` to MLflow.

### 3. Scikit-Learn Encoding Pipeline (`run_encoding_pipeline`)
Constructs a pandas-output `ColumnTransformer` embedded inside the regression `Pipeline` so that every `GroupKFold` CV fold fits encoders strictly on its training fold:

| Feature Group | Count | Columns / Scope | Transformation Steps |
| :--- | :---: | :--- | :--- |
| **Numerical** (`NUMERICAL_COLS`) | 26 | `QT_SALAS_UTILIZADAS`, `QT_DIAS_LETIVOS`, 22 `QT_*` aggregates, `PROP_SALAS_*` | `NullableNumericCaster` → `SimpleImputer(strategy="median")` → `StandardScaler` |
| **High-Cardinality Geo** (`HIGH_CARDINALITY_COLS`) | 2 | `CO_MUNICIPIO`, `CO_DISTRITO` | `NullableNumericCaster` → `FrequencyEncoder` (normalized train-fold frequency; unseen/NaN → `0.0`) → `StandardScaler` |
| **Low-Cardinality Categorical** (`LOW_CARDINALITY_CATEGORICAL_COLS`) | 34 | `CO_REGIAO`, `CO_UF`, `TP_*`, binary `IN_*` indicators | `NullableNumericCaster` → `SimpleImputer(strategy="constant", fill_value=-1)` → `OneHotEncoder(sparse_output=False, handle_unknown="ignore")` |

---

## Reference Split Statistics

- **Train set:** `90,315` rows (`30,590` unique schools)
- **Test set:** `22,558` rows (`7,648` unique schools)
- **Missing cells after domain imputation:** `0` in both train and test (`76,925 -> 0` train, `19,057 -> 0` test).

---

*Previous: [01 — ETL & Preprocessing](01_etl_and_preprocessing.md) | Next: [03 — Regression (XGBoost)](03_regression_xgboost.md)*
