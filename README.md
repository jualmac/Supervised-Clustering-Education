# Supervised Clustering in Brazilian Public Schools

This project implements a Knowledge Discovery in Databases (KDD) and Machine Learning pipeline to analyze the
relationship between infrastructure and academic performance in Brazilian public basic education, using multi-year
national microdata from INEP's Censo Escolar (2015–2025) and SAEB/IDEB school-level evaluations. Raw records are
ingested into a `DuckDB` database and processed through `sklearn` Pipelines for domain-specific cleaning and feature
engineering while preventing data leakage. 

The main technique used is a Supervised Clustering approach, that is, supervised regression models are trained on
labeled data to learn how school infrastructure features predict continuous academic performance outcomes, and `SHAP`
(SHapley Additive exPlanations) values are extracted to quantify each feature's individual contribution to those
predictions. Applying a clustering technique to these `SHAP` values groups schools by how infrastructure drives academic
performance rather than by raw feature similarity alone, with all modeling, clustering, and interpretability experiments
tracked in `MLflow`;

Developed at the **Institute of Informatics, Federal University of Rio Grande do Sul (UFRGS)** for the CMP259: Knowledge
Discovery in Databases (KDD) class, ministered by Profa. Karin Becker in the 2026/2 semester;

---

## Table of Contents

- [Overview & Pipeline Architecture](#overview--pipeline-architecture)
- [Project Structure](#project-structure)
- [Data Sources](#data-sources)
- [Prerequisites](#prerequisites)
- [How to Execute](#how-to-execute)
  - [Option A: Local Execution with `uv`](#option-a-local-execution-with-uv)
  - [Option B: Execution with Docker & Docker Compose](#option-b-execution-with-docker--docker-compose)
  - [Exploratory Notebooks & Tests](#exploratory-notebooks--tests)
- [Data Processing & Feature Engineering](#data-processing--feature-engineering)
- [CLI Reference](#cli-reference)
- [Project Status & Roadmap](#project-status--roadmap)
- [Research & Documentation](#research--documentation)
- [License](#license)

---

## Overview & Pipeline Architecture

```mermaid
flowchart LR
    A["Raw Censo Escolar CSVs\n(2015–2025)"] --> B["data_io.py\n& db_make.py"]
    C["Raw SAEB/IDEB XLSX\n(School-level)"] --> B
    B --> D[("DuckDB\ndata/edumetric.db")]
    D --> E["aggregate_censo.py\n(censo_consolidado)"]
    E --> F["preprocess.py\nFilter, Clean & Engineer"]
    D --> F
    F --> G["pipeline_data.py\nLeak-free GroupShuffleSplit"]
    G --> H["pipeline_encoding.py\nColumnTransformer"]
    H --> I["pipeline_training.py\nXGBoost + GroupKFold / Optuna"]
    I --> J["pipeline_interpretability.py\nTreeSHAP"]
    J --> K["pipeline_training.py\nSupervised Clustering (K-Means)"]
    K --> L["pipeline_interpretability.py\nSkopeRules Cluster Rules"]
    F -.-> M[("MLflow\ndata/mlflow.db")]
    G -.-> M
    I -.-> M
    J -.-> M
    K -.-> M
    L -.-> M
```

### Core Capabilities

- **Automated DuckDB Ingestion (`src/edumetric_kdd/etl/`)**: Imports raw Latin-1 `;`-delimited Censo Escolar CSVs into
  yearly tables (`censo_<year>`), streams large INEP SAEB/IDEB `.xlsx` workbooks directly via `zipfile` +
  `ElementTree.iterparse` into a longitudinal `saeb` table, verifies schema drift across years, and consolidates common
  columns into `censo_consolidado`.
- **Domain-Specific Preprocessing (`src/edumetric_kdd/etl/preprocess.py`)**: Filters for active, regular, regulated
  public schools present across all modeling years, handles INEP sentinel values, aligns 2022 census records as a 2021
  proxy for the COVID-19 pandemic gap, computes school-year duration, and aggregates raw binary/count flags into 22
  structured count features plus proportion and composite indicators.
- **Leak-Free Longitudinal Splitting (`src/edumetric_kdd/pipelines/pipeline_data.py`)**: Drops non-target SAEB metrics
  to avoid target leakage and uses `GroupShuffleSplit` grouped by school ID (`CO_ENTIDADE`) so the same school never
  appears in both train and test sets across different years.
- **Scikit-Learn Preprocessing (`src/edumetric_kdd/pipelines/pipeline_encoding.py`)**: Provides a pandas-output
  `ColumnTransformer` with median imputation + `StandardScaler` for numerical features, leak-free `FrequencyEncoder` +
  `StandardScaler` for high-cardinality geographic IDs, and constant imputation + `OneHotEncoder` for categorical
  features.
- **Experiment Observability (`src/edumetric_kdd/observability/`)**: Wraps MLflow tracking (`MLFlowHandler`) with
  automatic fallback to a local SQLite backend (`data/mlflow.db`) or a containerized MLflow server
  (`docker/Dockerfile.mlflow`).

---

## Project Structure

```text
EduMetric-KDD/
├── data/
│   ├── Censo Escolar/                 # Yearly Censo_<year>.csv files (2015–2025) & raw archives
│   ├── IDEB/                          # INEP SAEB/IDEB school-level spreadsheets (.xlsx / .ods)
│   ├── brazil-states.geojson          # GeoJSON boundaries for spatial EDA visualizations
│   ├── edumetric.db                   # Embedded DuckDB database (generated)
│   └── mlflow.db                      # Local MLflow SQLite tracking store (generated)
├── docker/
│   ├── Dockerfile.mlflow              # Standalone MLflow tracking server container
│   ├── Dockerfile.etl                 # ETL & DuckDB ingestion/preprocessing container
│   └── Dockerfile.backend             # Full KDD/ML pipeline (`edumetric-kdd`) container
├── docs/                              # LaTeX research paper drafts & project status documentation
├── logs/                              # Runtime logs (pipeline.log, aggregation.log, column_differences.log)
├── notebooks/
│   ├── eda.ipynb                      # Exploratory data analysis (distributions, maps, 2019–2025 trends)
│   └── df_modeling.ipynb              # Prototyping notebook for preprocessing & SAEB merge
├── src/
│   └── edumetric_kdd/
│       ├── __init__.py                # Package initialization
│       ├── main.py                    # Main CLI entrypoint (`edumetric-kdd`) orchestrating pipelines
│       ├── etl/
│       │   ├── db_make.py             # DuckDB bootstrap & full database build orchestration
│       │   ├── data_io.py             # Raw CSV/XLSX ingestion and DuckDB read/write helpers
│       │   ├── verify_columns.py      # Cross-year schema comparison for censo_<year> tables
│       │   ├── aggregate_censo.py     # Consolidates censo_<year> tables into censo_consolidado
│       │   └── preprocess.py          # Filtering, sentinel cleaning, feature engineering, SAEB merge
│       ├── pipelines/
│       │   ├── pipeline_data.py       # End-to-end ETL execution & leak-free GroupShuffleSplit
│       │   ├── pipeline_encoding.py   # ColumnTransformer (numeric, frequency & one-hot encoding)
│       │   ├── pipeline_training.py   # XGBoost regression, CV/tuning & supervised SHAP clustering
│       │   ├── pipeline_imputation.py # Leak-free domain-scale imputation for rules & profiling
│       │   └── pipeline_interpretability.py # TreeSHAP explainability & SkopeRules cluster extraction
│       ├── models/
│       │   ├── regression_xgboost.py  # XGBoost regressor, GroupKFold CV, Optuna tuning & metrics
│       │   └── clustering_kmeans.py   # K-Means / MiniBatchKMeans SHAP clustering & evaluation
│       ├── interpretability/
│       │   ├── shap_values.py         # TreeSHAP computation & parent-feature coalition aggregation
│       │   └── skrope_rules.py        # SkopeRules Apriori-style cluster rule extractor
│       ├── observability/
│       │   └── mlflow_sevice.py       # MLFlowHandler wrapper & active-run logging helpers
│       └── util/
│           ├── db_handler.py          # DuckDB CRUD wrapper (DBConnection)
│           └── util.py                # Logging, GPU/CPU device config, geographic mappings
├── tests/
│   ├── conftest.py                    # Isolated DuckDB, Censo/SAEB, and MLflow fixtures
│   ├── test_etl_and_data.py           # DuckDB CRUD, schema verify, cleaning & GroupShuffleSplit tests
│   ├── test_imputation_and_encoding.py # Domain imputer & FrequencyEncoder/ColumnTransformer tests
│   ├── test_models_and_interpretability.py # XGBoost, TreeSHAP, K-Means & SkopeRules tests
│   └── test_end_to_end_pipeline.py    # MLflow fallback & full CLI integration test
├── pyproject.toml                     # Package metadata, CLI script & dependencies (managed by uv)
├── uv.lock                            # Reproducible uv dependency lockfile
├── .python-version                    # Pinned Python version for uv
├── docker-compose.yml                 # Docker Compose stack (mlflow, etl, backend)
├── .dockerignore                      # Docker build context exclusions
├── .env.example                       # Environment variable template for Docker Compose
└── LICENSE                            # MIT License
```

---

## Data Sources

The pipeline integrates official public education datasets published by **INEP (Instituto Nacional de Estudos e
Pesquisas Educacionais Anísio Teixeira)**:

1. **Censo Escolar da Educação Básica (2015–2025)**
   - Expected path: `data/Censo Escolar/Censo_<year>.csv` (semicolon-delimited, `latin-1` encoding).
   - Default modeling years queried from `censo_consolidado`: `2019`, `2022` (remapped to `2021`), `2023`, and `2025`.
2. **SAEB / IDEB — Anos Finais por Escola**
   - Expected path: `data/IDEB/divulgacao_anos_finais_escolas_2025/divulgacao_anos_finais_escolas_2025.xlsx`.
   - Parsed from wide year-suffixed columns into a longitudinal `(CO_ENTIDADE, NU_ANO_CENSO)` table containing
     `VL_NOTA_MEDIA` (default regression target), `VL_NOTA_MATEMATICA`, `VL_NOTA_PORTUGUES`, `VL_INDICADOR_REND`,
     `VL_OBSERVADO`, `VL_PROJECAO`, and approval rates.
3. **AFD — Adequação da Formação Docente (`2019`–`2025`)**
   - Expected path: `data/Docente/AFD_ESCOLAS_<year>.xlsx`.
   - Ingested into `afd_<year>`, consolidated into `afd_consolidado`, and left-joined on `(CO_ENTIDADE, NU_ANO_CENSO)`
     (`AFD_FUN_AF_CAT_1`..`AFD_FUN_AF_CAT_5` for Anos Finais).
4. **TDI — Taxa de Distorção Idade-Série (`2019`–`2025`)**
   - Expected path: `data/Distor/TDI_ESCOLAS_<year>.xlsx`.
   - Ingested into `tdi_<year>`, consolidated into `tdi_consolidado`, and left-joined on `(CO_ENTIDADE, NU_ANO_CENSO)`
     (`TDI_FUN_AF_CAT_0` for Anos Finais).
5. **Auxiliary Assets**
   - `data/brazil-states.geojson`: Used in `notebooks/eda.ipynb` for state-level choropleth maps.
   - `data/INSE_2023_escolas.xlsx`: INEP Socioeconomic Level (INSE) reference data.

---

## Prerequisites

Choose one of the two execution paths below:

- **Local (`uv`)**: **Python 3.13+** (auto-managed via `.python-version`) and **[uv](https://docs.astral.sh/uv/)**.
- **Containerized (Docker)**: **Docker Engine** and **Docker Compose v2** (`docker compose`).

Before running ETL from scratch (if `data/edumetric.db` has not been built yet), make sure the raw INEP datasets are in
`data/`:
- `data/Censo Escolar/Censo_<year>.csv` (`2015`–`2025`)
- `data/IDEB/divulgacao_anos_finais_escolas_2025/divulgacao_anos_finais_escolas_2025.xlsx`

Key Python dependencies (defined in `pyproject.toml` and locked in `uv.lock`): `duckdb`, `pandas`, `numpy`,
`scikit-learn`, `xgboost`, `lightgbm`, `optuna`, `shap`, `mlflow`, `matplotlib`, `seaborn`, `plotly`.

---

## How to Execute

All commands below assume your working directory is the repository root (`EduMetric-KDD/`).

### Option A: Local Execution with `uv`

1. **Clone the repository and sync dependencies:**
   ```bash
   git clone <repository-url>
   cd EduMetric-KDD
   uv sync
   ```
2. **Build the DuckDB database** (only needed once, or when refreshing raw data; creates `data/edumetric.db` with
   `storage_compatibility_version='v1.0.0'` for GUI tools like DBeaver):
   ```bash
   uv run python -m edumetric_kdd.etl.db_make --verify-columns
   ```
   <details>
   <summary>Standalone ETL utilities (recreate DB, partial imports, schema checks)</summary>

   ```bash
   # Recreate the database from scratch
   uv run python -m edumetric_kdd.etl.db_make --recreate --verify-columns

   # Import only SAEB/IDEB or only Censo Escolar
   uv run python -m edumetric_kdd.etl.db_make --saeb-only
   uv run python -m edumetric_kdd.etl.db_make --censo-only

   # Run cross-year schema verification (writes logs/column_differences.log)
   uv run python -m edumetric_kdd.etl.verify_columns --db-path data/edumetric.db

   # Rebuild censo_consolidado from existing censo_<year> tables
   uv run python -m edumetric_kdd.etl.aggregate_censo --db-path data/edumetric.db --target-table censo_consolidado

   # Run only the ETL & leak-free split stage
   uv run python -m edumetric_kdd.pipelines.pipeline_data
   ```
   </details>

3. **Run the full KDD & ML pipeline** (ETL → XGBoost → TreeSHAP → Supervised K-Means → SkopeRules → MLflow):
   ```bash
   # Standard run (logs to local SQLite data/mlflow.db)
   uv run edumetric-kdd --save-to-db --output-table df_modeling

   # With Optuna GroupKFold tuning against a running MLflow server
   uv run edumetric-kdd --tune --n-trials 15 --mlflow-tracking-uri http://localhost:5000

   # Force raw data re-import and disable MLflow tracking
   uv run edumetric-kdd --import-raw --no-mlflow
   ```
4. **Inspect metrics, plots, and artifacts in MLflow:**
   ```bash
   uv run mlflow ui --backend-store-uri sqlite:///data/mlflow.db --port 5000
   ```
   Then open `http://localhost:5000` in your browser.

---

### Option B: Execution with Docker & Docker Compose

All three services (`mlflow`, `etl`, and `backend`) are containerized under `docker/` and orchestrated via
`docker-compose.yml` using environment defaults from `.env` (see `.env.example`).

#### 1. Run the Full Stack with Docker Compose

```bash
# 1. Copy the environment template (if .env does not exist)
cp .env.example .env

# 2. Build images and start the MLflow tracking server (UI at http://localhost:5000)
docker compose build etl backend
docker compose up -d --build mlflow

# 3. Run the ETL data pipeline (or override to run db_make / verify_columns)
docker compose run --rm etl
docker compose run --rm etl python -m edumetric_kdd.etl.db_make --verify-columns

# 4. Run the full modeling & interpretability pipeline (uses .env defaults)
docker compose run --rm backend

# Or pass custom CLI flags (e.g., Optuna tuning)
docker compose run --rm backend edumetric-kdd --tune --n-trials 15 --save-to-db

# 5. Shut down all services
docker compose down
```

#### 2. Run the Standalone MLflow Container (without Compose)

Build and start the standalone MLflow container, persisting the SQLite tracking store (`data/mlflow.db`) and artifacts
(`mlruns/`) on the host:

```bash
docker build -f docker/Dockerfile.mlflow -t edumetric-mlflow .

docker run -d --name edumetric-mlflow \
  -p 5000:5000 \
  -v "$(pwd)/data:/mlflow/data" \
  -v "$(pwd)/mlruns:/mlflow/artifacts" \
  edumetric-mlflow
```

Open `http://localhost:5000` in your browser to view experiments. To send local pipeline runs to this container, set
`MLFLOW_TRACKING_URI=http://localhost:5000` or pass `--mlflow-tracking-uri http://localhost:5000`.

To stop and remove the standalone container:

```bash
docker stop edumetric-mlflow && docker rm edumetric-mlflow
```

To make things easier, there's also a Bash file to build and run the container under `./run.sh`. Make sure to chmod it
first;

---

### Exploratory Notebooks & Tests

- **Notebooks** (launch with `uv run jupyter lab` or open in VS Code using the `.venv` kernel):
  - [`notebooks/eda.ipynb`](notebooks/eda.ipynb): DuckDB table integrity checks, engineered feature distributions,
    spatial distribution across Brazilian states, and 2019–2025 temporal trends.
  - [`notebooks/df_modeling.ipynb`](notebooks/df_modeling.ipynb): Development notebook for the Censo + SAEB
    preprocessing logic consolidated into `src/edumetric_kdd/etl/preprocess.py`.
- **Unit & Integration Tests** (isolated DuckDB + MLflow fixtures covering ETL, imputation, encoding, XGBoost, TreeSHAP,
  K-Means, SkopeRules, and full CLI execution):
  ```bash
  uv run --with pytest pytest -v
  ```

---

## Data Processing & Feature Engineering

The preprocessing pipeline in `src/edumetric_kdd/etl/preprocess.py` applies the following transformations:

1. **Temporal Alignment**: Maps `NU_ANO_CENSO == 2022` to `2021` as a proxy due to COVID-19 census disruptions, aligning
   with biennial SAEB assessments (`2019`, `2021`, `2023`, `2025`).
2. **Cohort Filtering**: Retains schools that are:
   - Active (`TP_SITUACAO_FUNCIONAMENTO == 1`) in **all** selected modeling years;
   - Public (`TP_DEPENDENCIA` in `{1, 2, 3}` — Federal, State, Municipal);
   - Regulated (`TP_REGULAMENTACAO` in `{1, 2}`);
   - Offering regular education (`IN_REGULAR == 1`).
3. **Sentinel Cleaning**: Converts INEP placeholder values (`88888`, `99999`, and `9` in waste-treatment columns) to
   `NaN`.
4. **Feature Engineering**:
   - `QT_DIAS_LETIVOS`: Academic calendar duration in days (`DT_ANO_LETIVO_TERMINO - DT_ANO_LETIVO_INICIO`).
   - **22 Cumulative Count Features** (`GRUPOS_SOMA`): e.g., `QT_INFRA_ADMINISTRATIVA`, `QT_INFRA_HIGIENE`,
     `QT_INFRA_ESPORTE_LAZER`, `QT_ITENS_ACESSIBILIDADE`, `QT_EQUIP_AUDIOVISUAL_TOTAL`, `QT_PC_ALUNO_TOTAL`,
     `QT_MODALIDADES_INTERNET`, `QT_PROF_APOIO_OPERACIONAL`, `QT_PROF_SUPORTE_ESPECIALIZADO`,
     `QT_PROF_PEDAGOGICO_GESTAO`, `QT_MATERIAIS_PEDAGOGICOS`, `QT_ORGAOS_COLEGIADOS`, `QT_INTEGRACAO_COMUNIDADE`.
   - **Consolidated Indicators & Proportions**: `IN_BIBLIOTECA_OU_LEITURA`, `IN_LOCAL_FUNC_PRECARIO`,
     `PROP_SALAS_CLIMATIZADAS`, and `PROP_SALAS_ACESSIVEIS` (clipped to `[0, 1]`).
5. **Target Merge & Leakage Prevention**: Left-joins `saeb` on `['CO_ENTIDADE', 'NU_ANO_CENSO']`, drops non-target SAEB
   metrics, drops rows with missing target values, and splits train/test by `CO_ENTIDADE` using `GroupShuffleSplit`.
6. **Encoding (`src/edumetric_kdd/pipelines/pipeline_encoding.py`)**:
   - **26 numerical features**: `NullableNumericCaster` → `SimpleImputer(strategy="median")` → `StandardScaler()`.
   - **2 high-cardinality geographic identifiers (`CO_MUNICIPIO`, `CO_DISTRITO`)**: `NullableNumericCaster` → leak-free
     `FrequencyEncoder()` → `StandardScaler()`.
   - **34 low-cardinality categorical features**: `NullableNumericCaster` → `SimpleImputer(strategy="constant",
     fill_value=-1)` → `OneHotEncoder(sparse_output=False, handle_unknown="ignore")`.
7. **Supervised Clustering & Rule Extraction (`src/edumetric_kdd/models/`, `src/edumetric_kdd/interpretability/`)**:
   - Trains `XGBRegressor` evaluated with `GroupKFold` CV and held-out test metrics (`RMSE`, `MSE`, `MAE`, `MedAE`,
     `MAPE`, `R2`, `Explained Variance`, `Max Error`, `Pearson r`) logged to MLflow.
   - Computes exact `TreeSHAP` values and aggregates One-Hot dummy contributions back to the 62 parent features while
     preserving Shapley additivity.
   - Clusters the unscaled SHAP matrix with `K-Means` (or `MiniBatchKMeans` via `--batch`), auto-selecting `k` via
     Silhouette score when unspecified, logs internal and target-coherence cluster metrics and plots to MLflow, and
     extracts interpretable Apriori-style cluster rules on original domain features using `SkopeRules`.

---

## CLI Reference

### `edumetric-kdd` (`src/edumetric_kdd/main.py`)

| Argument | Default | Description |
| :--- | :--- | :--- |
| `--db-path` | `data/edumetric.db` | Path to the DuckDB database file |
| `--censo-dir` | `data/Censo Escolar/` | Directory containing `Censo_<year>.csv` files |
| `--saeb-file` | `data/IDEB/.../divulgacao_anos_finais_escolas_2025.xlsx` | Path to the raw SAEB/IDEB `.xlsx` file |
| `--afd-dir` | `data/Docente/` | Directory containing `AFD_ESCOLAS_<year>.xlsx` files |
| `--tdi-dir` | `data/Distor/` | Directory containing `TDI_ESCOLAS_<year>.xlsx` files |
| `--import-raw` | `False` | Force raw Censo CSV & SAEB XLSX ingestion and aggregation |
| `--recreate-db` | `False` | Delete and recreate the DuckDB database from scratch |
| `--verify-columns` | `False` | Run cross-year column verification when building the database |
| `--save-to-db` | `False` | Persist the preprocessed modeling DataFrame into DuckDB |
| `--output-table` | `df_modeling` | Target DuckDB table name when `--save-to-db` is set |
| `--target-column` | `VL_NOTA_MEDIA` | Target SAEB column for modeling |
| `--group-column` | `CO_ENTIDADE` | Group column for leak-free train/test split |
| `--test-size` | `0.2` | Proportion of school groups allocated to the test set |
| `--random-state` | `42` | Random seed for reproducible splitting |
| `--experiment-name` | `edumetric` | MLflow experiment name |
| `--mlflow-tracking-uri` | `None` | MLflow tracking server URI (defaults to `MLFLOW_TRACKING_URI` or `data/mlflow.db`) |
| `--no-mlflow` | `False` | Disable MLflow tracking for the run |
| `--use-feature-selection` | `False` | Enable `SelectKBest` feature selection inside the regression pipeline |
| `--n-features` | `50` | Number of top encoded features kept when `--use-feature-selection` is set |
| `--tune` | `False` | Run Optuna hyperparameter tuning with `GroupKFold` CV for XGBoost |
| `--n-trials` | `15` | Number of Optuna trials when `--tune` is enabled |
| `--cv-splits` | `5` | Number of `GroupKFold` CV splits for regression evaluation |
| `--n-jobs` | `-1` | Parallel CPU threads for XGBoost |
| `--device` | `CPU` | Compute device for XGBoost (`CPU`, `GPU`, `CUDA`) |
| `--n-clusters` | `None` | Fixed cluster count `k` for K-Means on SHAP values (default: auto-select in `[3..7]` via Silhouette) |
| `--batch` | `None` | `MiniBatchKMeans` batch size for clustering (default: full `KMeans`) |
| `--max-shap-samples` | `None` | Optional row cap for TreeSHAP computation per split (default: all rows) |
| `--skip-rules` | `False` | Skip SkopeRules cluster rule extraction |
| `--rule-precision-min` | `0.50` | Minimum precision threshold for SkopeRules extraction |
| `--rule-recall-min` | `0.05` | Minimum recall threshold for SkopeRules extraction |

---

## Project Status & Roadmap

- [x] DuckDB database bootstrap, raw Censo Escolar CSV & SAEB/IDEB XLSX ingestion (`src/edumetric_kdd/etl/db_make.py`,
  `src/edumetric_kdd/etl/data_io.py`)
- [x] Cross-year Censo schema verification and consolidation (`src/edumetric_kdd/etl/verify_columns.py`,
  `src/edumetric_kdd/etl/aggregate_censo.py`)
- [x] Preprocessing, feature engineering, and SAEB merge (`src/edumetric_kdd/etl/preprocess.py`)
- [x] End-to-end ETL pipeline and leak-free `GroupShuffleSplit` (`src/edumetric_kdd/pipelines/pipeline_data.py`)
- [x] MLflow observability wrapper and MLflow Dockerfile (`src/edumetric_kdd/observability/`,
  `docker/Dockerfile.mlflow`)
- [x] Scikit-learn `ColumnTransformer` encoding & domain imputation pipelines
  (`src/edumetric_kdd/pipelines/pipeline_encoding.py`, `src/edumetric_kdd/pipelines/pipeline_imputation.py`)
- [x] XGBoost regression training, Optuna + `GroupKFold` tuning, and evaluation
  (`src/edumetric_kdd/models/regression_xgboost.py`, `src/edumetric_kdd/pipelines/pipeline_training.py`)
- [x] Supervised K-Means / MiniBatchKMeans SHAP clustering (`src/edumetric_kdd/models/clustering_kmeans.py`)
- [x] Model interpretability — SHAP & SkopeRules (`src/edumetric_kdd/interpretability/`,
  `src/edumetric_kdd/pipelines/pipeline_interpretability.py`)
- [x] Full Docker Compose stack (`docker-compose.yml`, `docker/Dockerfile.mlflow`, `docker/Dockerfile.etl`,
  `docker/Dockerfile.backend`, `.dockerignore`, `.env.example`)

---

## Research & Documentation

The `docs/` directory contains the academic manuscript drafts of the article that this project will become. This
includes earlier versions with different objectives.

---

## AI Disclosure

Part of this work was carried out with the help of AI Tools. In particular, in debugging code, implementing the
architecture of new features, documentation, textual review and general cleaning. In all its instances, these tools were
used as support, not substituting the learning objectives of the course.

**Models used:** Gemini 4 Hydrogen, Neon and Carbon (General Chat and coding) and qwen2.5-coder:7b (Autocomplete);

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
