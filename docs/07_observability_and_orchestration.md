# 07 — Observability & Orchestration

This stage ties all pipeline modules together into a single reproducible CLI (`edumetric-kdd`) and provides resilient **MLflow 3** experiment tracking across both local SQLite runs and containerized MLflow servers.

## Source Modules

- `src/edumetric_kdd/main.py` — Main CLI entrypoint (`edumetric-kdd`) orchestrating stages 01–06.
- `src/edumetric_kdd/observability/mlflow_sevice.py` — `MLFlowHandler` and active-run logging helpers (`log_active_params`, `log_active_metrics`, `log_active_dict`, `log_active_text`, `log_active_figure`, `log_active_model`).
- `src/edumetric_kdd/util/db_handler.py` — `DBConnection` DuckDB CRUD wrapper.
- `src/edumetric_kdd/util/util.py` — Logging setup (`configure_logging`), hardware device configuration (`get_device_config`), and Brazilian geographic mappings.
- `docker/Dockerfile.mlflow` — Standalone MLflow tracking server container.

---

## End-to-End Orchestration (`main.py`)

When `uv run edumetric-kdd` is invoked, `main()` executes the following stages inside a single parent MLflow run (`edumetric_pipeline`):

1. **Parse CLI arguments** (`_parse_args`) and initialize `MLFlowHandler` (unless `--no-mlflow` is set).
2. **ETL (`run_data_pipeline`):** Ensures DuckDB and base tables exist (building them automatically if missing or if `--import-raw` / `--recreate-db` is passed), preprocesses Censo + SAEB, and optionally saves the modeling table (`--save-to-db`).
3. **Leak-Free Split (`run_train_test_split`):** Splits by `CO_ENTIDADE` (`--group-column`, `--test-size`, `--random-state`).
4. **Domain Imputation (`run_feature_imputation`):** Produces clean original-unit DataFrames for profiling and SkopeRules.
5. **Encoding Setup (`run_encoding_pipeline`):** Builds the leak-free `ColumnTransformer`.
6. **XGBoost Regression (`run_regression_pipeline`):** Runs baseline, optional Optuna tuning (`--tune`), `GroupKFold` CV (`--cv-splits`), final fit, evaluation, and model logging.
7. **TreeSHAP (`run_interpretability_pipeline`):** Computes exact SHAP values on train and test, aggregates One-Hot dummies to parent features, verifies additivity, and logs plots/importance JSON.
8. **Supervised Clustering (`run_clustering_pipeline`):** Auto-selects $k$ (or uses `--n-clusters`), fits `KMeans` / `MiniBatchKMeans` (`--batch`) on train SHAP values, evaluates train/test geometry and target coherence, and builds cluster profiles.
9. **SkopeRules (`run_skrope_pipeline`):** Extracts and evaluates interpretable cluster rules on original domain features (unless `--skip-rules` is set).

---

## MLflow Observability (`MLFlowHandler`)

### Tracking URI Resolution & Safe Fallback
1. Explicit `--mlflow-tracking-uri` CLI flag.
2. `MLFLOW_TRACKING_URI` environment variable.
3. Default local SQLite backend: `sqlite:///<repo>/data/mlflow.db`.
4. **HTTP Reachability Guard (`_is_http_uri_reachable`):** If an `http://` or `https://` tracking URI is unreachable (2s timeout against `/health` and `/`), `MLFlowHandler` logs a warning and automatically falls back to local SQLite so long runs never crash due to a stopped server.

### MLflow 3 Compatibility & Hygiene
- **Finite Metric Filtering:** Automatically drops `NaN` and `±Inf` values before logging to MLflow.
- **Parameter Truncation:** Safely converts parameter values to strings and truncates at 500 characters to respect MLflow's backend limits.
- **Cloudpickle Model Serialization (`_log_sklearn_model_compat`):** Uses `serialization_format="cloudpickle"` and supports both MLflow 3 (`name=...`) and legacy (`artifact_path=...`) signatures for `mlflow.sklearn.log_model`.
- **Graceful Degradation:** Works cleanly even when MLflow is disabled (`--no-mlflow`) or not installed.

---

## Testing (`tests/`)

The `pytest` suite (`uv run --with pytest pytest -v`) validates every stage against isolated temporary DuckDB and MLflow SQLite instances:
- `tests/test_etl_and_data.py` — DuckDB CRUD, schema verification, aggregation, preprocessing, and leak-free splitting.
- `tests/test_imputation_and_encoding.py` — Nullable dtype sanitization, `FeatureDomainImputer`, `FrequencyEncoder`, and `ColumnTransformer`.
- `tests/test_models_and_interpretability.py` — XGBoost metrics/CV/Optuna, TreeSHAP coalition aggregation & additivity, K-Means $k$-selection & profiles, and SkopeRules simplification/extraction.
- `tests/test_end_to_end_pipeline.py` — Unreachable HTTP MLflow fallback and full `edumetric_kdd.main` CLI integration test.

---

*Previous: [06 — Rule Extraction (SkopeRules)](06_rule_extraction_skoperules.md) | Overview: [Project Status](PROJECT_STATUS.md)*
