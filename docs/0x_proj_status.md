# EduMetric-KDD — Project Status Overview

*Snapshot date: 2026-12-07*

---

## 1. General Overview

**EduMetric-KDD** is a Python KDD/ML pipeline (UFRGS CMP259) that ingests Brazilian public education microdata (**INEP
Censo Escolar 2015–2025** + **SAEB/IDEB**) into an embedded **DuckDB** database, trains an **XGBoost** regressor to
predict school performance (`VL_NOTA_MEDIA`), explains predictions with **TreeSHAP**, performs **supervised K-Means
clustering** on SHAP values, and extracts human-readable cluster rules with **SkopeRules**—all tracked in **MLflow**.

- **Packaging & tooling:** Migrated from `pip`/`requirements.txt` to **`uv`** (`pyproject.toml` + `uv.lock`, Python
  `>=3.13`) and restructured into a `src`-layout package under `src/edumetric_kdd/` with Dockerfiles moved to `docker/`.
- **Local data assets:** Both databases are built and populated:
  - `data/edumetric.db` (663 MB): `censo_2015`–`censo_2025`, `censo_consolidado` (2,102,721 rows), and `saeb` (528,055
    rows).
  - `data/mlflow.db` (1.5 MB): Contains completed `edumetric_pipeline` runs under the `edumetric` experiment.

---

## 2. How It's Implemented

The full pipeline is orchestrated by `src/edumetric_kdd/main.py` (exposed as the `edumetric-kdd` CLI script via
`pyproject.toml`):

1. **ETL & DuckDB Ingestion (`src/edumetric_kdd/etl/`)**
   - `db_make.py` & `data_io.py`: Creates DuckDB (`storage_compatibility_version='v1.0.0'`), ingests yearly Latin-1
     `;`-delimited Censo CSVs into `censo_<year>`, and streams SAEB/IDEB `.xlsx` workbooks into a longitudinal `saeb`
     table.
   - `verify_columns.py` & `aggregate_censo.py`: Audits cross-year schema drift and unions common columns into
     `censo_consolidado`.
   - `preprocess.py`: Maps 2022 census records as a 2021 proxy (COVID gap), filters for active/public/regulated/regular
     schools present across all modeling years (`2019`, `2021`, `2023`, `2025`), cleans INEP sentinels (`88888`,
     `99999`, `9`), engineers `QT_DIAS_LETIVOS`, 22 grouped count features, and proportion/composite indicators, then
     merges with `saeb`.

2. **Leak-Free Data Split, Imputation & Encoding (`src/edumetric_kdd/pipelines/`)**
   - `pipeline_data.py`: Drops non-target SAEB metrics to prevent leakage and splits train/test via `GroupShuffleSplit`
     grouped by `CO_ENTIDADE` (school ID).
   - `pipeline_imputation.py`: Leak-free domain-scale imputation used for rule extraction and cluster profiling.
   - `pipeline_encoding.py`: Pandas-output `ColumnTransformer` handling 26 numeric features (median impute +
     `StandardScaler`), 2 high-cardinality geo features (`CO_MUNICIPIO`, `CO_DISTRITO` via leak-free `FrequencyEncoder`
     + `StandardScaler`), and 34 low-cardinality categoricals (`-1` impute + `OneHotEncoder`).

3. **Modeling & Supervised Clustering (`src/edumetric_kdd/models/` &
   `src/edumetric_kdd/pipelines/pipeline_training.py`)**
   - `regression_xgboost.py`: `XGBRegressor` with `GroupKFold` CV, optional Optuna tuning (`--tune`), and full
     regression metrics (`RMSE`, `MAE`, `MedAE`, `MAPE`, `R2`, `Pearson r`, etc.).
   - `clustering_kmeans.py`: Supervised `KMeans` / `MiniBatchKMeans` (`--batch`) on unscaled SHAP values, auto-selecting
     `k` in `[3..7]` via Silhouette score (if `--n-clusters` is omitted), plus internal and target-coherence metrics
     (Silhouette, Calinski-Harabasz, Davies-Bouldin, ANOVA F, $\eta^2$).

4. **Interpretability (`src/edumetric_kdd/interpretability/` &
   `src/edumetric_kdd/pipelines/pipeline_interpretability.py`)**
   - `shap_values.py`: Exact `TreeSHAP` with One-Hot dummy coalition aggregation back to the 62 parent features
     (preserving Shapley additivity).
   - `skrope_rules.py`: Apriori-style `SkopeRules` extractor that generates interpretable rules on original domain
     features for each SHAP cluster.

5. **Observability & Utilities**
   - `src/edumetric_kdd/observability/mlflow_sevice.py`: `MLFlowHandler` wrapping MLflow 3 logging (metrics, params,
     plots, `cloudpickle` sklearn pipelines) with automatic fallback from unreachable HTTP URIs to local SQLite
     (`data/mlflow.db`).
   - `src/edumetric_kdd/util/db_handler.py` & `util.py`: DuckDB CRUD wrapper, logging, device config, and geographic
     mappings.

---

## 3. What's Working vs. What's Not

### Working
- **Core KDD pipeline:** Ran end-to-end on real data (`112,873` rows across `38,238` unique schools). In the latest
  logged MLflow run (`49b78fbe...`):
  - **XGBoost regression:** Test $R^2 = 0.4536$, `RMSE = 0.5586`, `MAE = 0.4285`, `Pearson r = 0.6752`.
  - **TreeSHAP:** Additivity error = `0.0000` across all 61 active parent features.
  - **Supervised K-Means:** Selected $k = 3$ (`Silhouette = 0.3096`, `target eta² = 0.2645`).
  - **SkopeRules:** Extracted 30 rules across all 3 clusters (`test mean F1 = 0.8680`, `lift = 5.70`).
- **Full unit & end-to-end test suite (12/12 passing):** All ETL, DuckDB CRUD, preprocessing, imputation, encoding,
  XGBoost/Optuna, TreeSHAP, K-Means, SkopeRules, MLflow fallback, and CLI end-to-end tests pass via `uv run --with
  pytest pytest -v` (after removing the stub `main()` function in `src/edumetric_kdd/__init__.py` that previously
  shadowed `edumetric_kdd.main`).
- **CLI entrypoint:** `uv run edumetric-kdd` resolves cleanly to `edumetric_kdd.main:main`.
- **Docker Compose stack:** `docker-compose.yml`, `docker/Dockerfile.mlflow`, `docker/Dockerfile.etl`, `docker/Dockerfile.backend`, `.dockerignore`, and `.env` / `.env.example` are implemented, built, and smoke-tested.
- **README documentation:** Updated for `uv`, `src/edumetric_kdd/`, and `docker/`.

### Not Working / Incomplete
1. **`uv run pytest` requires `--with pytest`:** `pytest` is not declared in `pyproject.toml` (e.g., under
   `[dependency-groups] dev`), so plain `uv run pytest` falls back to system `pytest` outside `.venv`.
2. **Package metadata placeholder:** `pyproject.toml` still has `description = "Add your description here"`.

---

## 4. What's Left to Do

1. **`uv` / Packaging polish:**
   - Add `pytest` to `[dependency-groups] dev` in `pyproject.toml` so `uv run pytest` works out of the box.
   - Update `description` in `pyproject.toml` and push local commits to `origin/main` when ready.
2. **Research paper & optional data integration:**
   - Update `docs/V2.tex` (which still describes an earlier municipal *Indicator of School Trajectory / IST* objective)
     to reflect the implemented school-level XGBoost + TreeSHAP + Supervised K-Means + SkopeRules methodology and
     results.
   - Optionally integrate `data/INSE_2023_escolas.xlsx` (INEP Socioeconomic Level) into the feature set.
