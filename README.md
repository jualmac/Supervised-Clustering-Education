# EduMetric-KDD

**Knowledge Discovery in Databases (KDD) and Machine Learning pipeline for analyzing Brazilian public basic education infrastructure and academic performance.**

EduMetric-KDD ingests multi-year national microdata from **INEP's Censo Escolar** (2015–2025) and **SAEB/IDEB** school-level evaluations into an embedded **DuckDB** analytical database, applies domain-specific cleaning and feature engineering, and prepares leak-free datasets for predictive modeling, clustering, and interpretability tracked with **MLflow**.

Developed at the **Institute of Informatics, Federal University of Rio Grande do Sul (UFRGS)**, the project also accompanies research on the **Indicator of School Trajectory (IST)**—a composite indicator designed to support evidence-based public education planning under Brazil's Multi-Year Plan (*Plano Plurianual — PPA*).

---

## Table of Contents

- [Overview & Pipeline Architecture](#overview--pipeline-architecture)
- [Project Structure](#project-structure)
- [Data Sources](#data-sources)
- [Prerequisites & Installation](#prerequisites--installation)
- [Usage](#usage)
  - [1. Build the DuckDB Database](#1-build-the-duckdb-database)
  - [2. Run the ETL & Modeling Pipeline](#2-run-the-etl--modeling-pipeline)
  - [3. Run MLflow Tracking Server](#3-run-mlflow-tracking-server)
  - [4. Exploratory Notebooks](#4-exploratory-notebooks)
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
    J --> K["pipeline_training.py\nSupervised Clustering (K-Means / E-Means)"]
    K --> L["pipeline_interpretability.py\nSkopeRules Cluster Rules"]
    F -.-> M[("MLflow\ndata/mlflow.db")]
    G -.-> M
    I -.-> M
    J -.-> M
    K -.-> M
    L -.-> M
```

### Core Capabilities

- **Automated DuckDB Ingestion (`src/etl/`)**: Imports raw Latin-1 `;`-delimited Censo Escolar CSVs into yearly tables (`censo_<year>`), streams large INEP SAEB/IDEB `.xlsx` workbooks directly via `zipfile` + `ElementTree.iterparse` into a longitudinal `saeb` table, verifies schema drift across years, and consolidates common columns into `censo_consolidado`.
- **Domain-Specific Preprocessing (`src/etl/preprocess.py`)**: Filters for active, regular, regulated public schools present across all modeling years, handles INEP sentinel values, aligns 2022 census records as a 2021 proxy for the COVID-19 pandemic gap, computes school-year duration, and aggregates raw binary/count flags into 22 structured count features plus proportion and composite indicators.
- **Leak-Free Longitudinal Splitting (`src/pipelines/pipeline_data.py`)**: Drops non-target SAEB metrics to avoid target leakage and uses `GroupShuffleSplit` grouped by school ID (`CO_ENTIDADE`) so the same school never appears in both train and test sets across different years.
- **Scikit-Learn Preprocessing (`src/pipelines/pipeline_encoding.py`)**: Provides a pandas-output `ColumnTransformer` with median imputation + `StandardScaler` for numerical features and constant imputation + `OneHotEncoder` for categorical features.
- **Experiment Observability (`src/observability/`)**: Wraps MLflow tracking (`MLFlowHandler`) with automatic fallback to a local SQLite backend (`data/mlflow.db`) or a containerized MLflow server (`src/observability/Dockerfile.mlflow`).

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
├── docs/                              # LaTeX research paper drafts (V1.tex, V2.tex, V2.pdf, references.bib)
├── logs/                              # Runtime logs (pipeline.log, aggregation.log, column_differences.log)
├── notebooks/
│   ├── eda.ipynb                      # Exploratory data analysis (distributions, maps, 2019–2025 trends)
│   └── df_modeling.ipynb              # Prototyping notebook for preprocessing & SAEB merge
├── src/
│   ├── main.py                        # Main CLI entrypoint orchestrating pipelines
│   ├── etl/
│   │   ├── db_make.py                 # DuckDB bootstrap & full database build orchestration
│   │   ├── data_io.py                 # Raw CSV/XLSX ingestion and DuckDB read/write helpers
│   │   ├── verify_columns.py          # Cross-year schema comparison for censo_<year> tables
│   │   ├── aggregate_censo.py         # Consolidates censo_<year> tables into censo_consolidado
│   │   └── preprocess.py              # Filtering, sentinel cleaning, feature engineering, SAEB merge
│   ├── pipelines/
│   │   ├── pipeline_data.py           # End-to-end ETL execution & leak-free GroupShuffleSplit
│   │   ├── pipeline_encoding.py       # ColumnTransformer (numeric, frequency & one-hot encoding)
│   │   ├── pipeline_training.py       # XGBoost regression, CV/tuning & supervised SHAP clustering
│   │   ├── pipeline_imputation.py     # Leak-free domain-scale imputation for rules & profiling
│   │   └── pipeline_interpretability.py # TreeSHAP explainability & SkopeRules cluster extraction
│   ├── models/
│   │   ├── regression_xgboost.py      # XGBoost regressor, GroupKFold CV, Optuna tuning & metrics
│   │   ├── clustering_kmeans.py       # K-Means / MiniBatchKMeans SHAP clustering & evaluation
│   │   └── clustering_emeans.py       # Entropy-regularized Fuzzy C-Means (E-Means) clustering
│   ├── interpretability/
│   │   ├── shap_values.py             # TreeSHAP computation & parent-feature coalition aggregation
│   │   └── skrope_rules.py            # SkopeRules Apriori-style cluster rule extractor
│   ├── observability/
│   │   ├── mlflow_sevice.py           # MLFlowHandler wrapper & active-run logging helpers
│   │   └── Dockerfile.mlflow          # Standalone MLflow tracking server container
│   └── util/
│       ├── db_handler.py              # DuckDB CRUD wrapper (DBConnection)
│       └── util.py                    # Logging, GPU/CPU device config, geographic mappings
├── tests/
│   ├── conftest.py                    # Isolated DuckDB, Censo/SAEB, and MLflow fixtures
│   ├── test_etl_and_data.py           # DuckDB CRUD, schema verify, cleaning & GroupShuffleSplit tests
│   ├── test_imputation_and_encoding.py # Domain imputer & FrequencyEncoder/ColumnTransformer tests
│   ├── test_models_and_interpretability.py # XGBoost, TreeSHAP, K-Means/E-Means & SkopeRules tests
│   └── test_end_to_end_pipeline.py    # MLflow fallback & full src/main.py CLI integration test
├── requirements.txt                   # Pinned Python dependencies
├── docker-compose.yml                 # Docker Compose configuration (placeholder)
└── LICENSE                            # MIT License
```

---

## Data Sources

The pipeline integrates official public education datasets published by **INEP (Instituto Nacional de Estudos e Pesquisas Educacionais Anísio Teixeira)**:

1. **Censo Escolar da Educação Básica (2015–2025)**
   - Expected path: `data/Censo Escolar/Censo_<year>.csv` (semicolon-delimited, `latin-1` encoding).
   - Default modeling years queried from `censo_consolidado`: `2019`, `2022` (remapped to `2021`), `2023`, and `2025`.
2. **SAEB / IDEB — Anos Finais por Escola**
   - Expected path: `data/IDEB/divulgacao_anos_finais_escolas_2025/divulgacao_anos_finais_escolas_2025.xlsx`.
   - Parsed from wide year-suffixed columns into a longitudinal `(CO_ENTIDADE, NU_ANO_CENSO)` table containing `VL_NOTA_MEDIA` (default regression target), `VL_NOTA_MATEMATICA`, `VL_NOTA_PORTUGUES`, `VL_INDICADOR_REND`, `VL_OBSERVADO`, `VL_PROJECAO`, and approval rates.
3. **Auxiliary Assets**
   - `data/brazil-states.geojson`: Used in `notebooks/eda.ipynb` for state-level choropleth maps.
   - `data/INSE_2023_escolas.xlsx`: INEP Socioeconomic Level (INSE) reference data.

---

## Prerequisites & Installation

- **Python 3.12+** (recommended; matches `src/observability/Dockerfile.mlflow`)
- **Docker** (optional, for running the MLflow tracking server in a container)

```bash
# 1. Clone the repository
git clone <repository-url>
cd EduMetric-KDD

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

Key dependencies pinned in `requirements.txt`: `duckdb`, `pandas`, `numpy`, `scikit-learn`, `xgboost`, `lightgbm`, `optuna`, `shap`, `mlflow`, `matplotlib`, `seaborn`, `plotly`.

---

## Usage

All commands below assume your working directory is the repository root (`EduMetric-KDD/`).

### 1. Build the DuckDB Database

Create `data/edumetric.db` (using DuckDB `storage_compatibility_version='v1.0.0'` for compatibility with GUI clients like DBeaver), import Censo Escolar CSVs and SAEB XLSX data, optionally verify cross-year columns, and build `censo_consolidado`:

```bash
python src/etl/db_make.py --verify-columns
```

Useful standalone ETL scripts:

```bash
# Recreate the database from scratch
python src/etl/db_make.py --recreate --verify-columns

# Import only SAEB/IDEB or only Censo Escolar
python src/etl/db_make.py --saeb-only
python src/etl/db_make.py --censo-only

# Run schema verification across censo_<year> tables (writes logs/column_differences.log)
python src/etl/verify_columns.py --db-path data/edumetric.db

# Rebuild censo_consolidado from existing censo_<year> tables
python src/etl/aggregate_censo.py --db-path data/edumetric.db --target-table censo_consolidado
```

### 2. Run the ETL & Modeling Pipeline

Run the standalone ETL data pipeline (`src/pipelines/pipeline_data.py`), which automatically builds missing base tables if needed:

```bash
python src/pipelines/pipeline_data.py
```

Or invoke the main CLI entrypoint (`src/main.py`):

```bash
# Run full ETL -> XGBoost Regression -> TreeSHAP -> Supervised Clustering -> SkopeRules (logged to MLflow)
python src/main.py --save-to-db --output-table df_modeling

# Run with Optuna GroupKFold tuning and E-Means soft clustering against a running MLflow server
python src/main.py --tune --n-trials 15 --clustering-method emeans --mlflow-tracking-uri http://localhost:5000

# Force raw data re-import and disable MLflow tracking
python src/main.py --import-raw --no-mlflow
```

### 3. Run MLflow Tracking Server

By default, `MLFlowHandler` logs runs to a local SQLite database at `data/mlflow.db`. You can inspect experiments locally or run the provided Docker container:

```bash
# Option A: Local MLflow UI pointing to data/mlflow.db
mlflow ui --backend-store-uri sqlite:///data/mlflow.db --port 5000

# Option B: Containerized MLflow server
docker build -f src/observability/Dockerfile.mlflow -t edumetric-mlflow .
docker run -p 5000:5000 \
  -v "$(pwd)/data:/mlflow/data" \
  -v "$(pwd)/mlruns:/mlflow/artifacts" \
  edumetric-mlflow
```

To point pipeline runs to a remote or containerized server, set `MLFLOW_TRACKING_URI=http://localhost:5000` or pass `--mlflow-tracking-uri http://localhost:5000`.

### 4. Exploratory Notebooks

Launch Jupyter to explore the data analysis and prototyping notebooks:

- [`notebooks/eda.ipynb`](notebooks/eda.ipynb): DuckDB table integrity checks, engineered feature distributions, spatial distribution across Brazilian states, and 2019–2025 temporal trends.
- [`notebooks/df_modeling.ipynb`](notebooks/df_modeling.ipynb): Development notebook for the Censo + SAEB preprocessing logic consolidated into `src/etl/preprocess.py`.

### 5. Running Unit & Integration Tests

Run the isolated `pytest` suite covering ETL, domain imputation, encoding, XGBoost regression, TreeSHAP, K-Means vs. E-Means clustering, SkopeRules, and full `src/main.py` end-to-end execution:

```bash
pytest -v
```

---

## Data Processing & Feature Engineering

The preprocessing pipeline in `src/etl/preprocess.py` applies the following transformations:

1. **Temporal Alignment**: Maps `NU_ANO_CENSO == 2022` to `2021` as a proxy due to COVID-19 census disruptions, aligning with biennial SAEB assessments (`2019`, `2021`, `2023`, `2025`).
2. **Cohort Filtering**: Retains schools that are:
   - Active (`TP_SITUACAO_FUNCIONAMENTO == 1`) in **all** selected modeling years;
   - Public (`TP_DEPENDENCIA` in `{1, 2, 3}` — Federal, State, Municipal);
   - Regulated (`TP_REGULAMENTACAO` in `{1, 2}`);
   - Offering regular education (`IN_REGULAR == 1`).
3. **Sentinel Cleaning**: Converts INEP placeholder values (`88888`, `99999`, and `9` in waste-treatment columns) to `NaN`.
4. **Feature Engineering**:
   - `QT_DIAS_LETIVOS`: Academic calendar duration in days (`DT_ANO_LETIVO_TERMINO - DT_ANO_LETIVO_INICIO`).
   - **22 Cumulative Count Features** (`GRUPOS_SOMA`): e.g., `QT_INFRA_ADMINISTRATIVA`, `QT_INFRA_HIGIENE`, `QT_INFRA_ESPORTE_LAZER`, `QT_ITENS_ACESSIBILIDADE`, `QT_EQUIP_AUDIOVISUAL_TOTAL`, `QT_PC_ALUNO_TOTAL`, `QT_MODALIDADES_INTERNET`, `QT_PROF_APOIO_OPERACIONAL`, `QT_PROF_SUPORTE_ESPECIALIZADO`, `QT_PROF_PEDAGOGICO_GESTAO`, `QT_MATERIAIS_PEDAGOGICOS`, `QT_ORGAOS_COLEGIADOS`, `QT_INTEGRACAO_COMUNIDADE`.
   - **Consolidated Indicators & Proportions**: `IN_BIBLIOTECA_OU_LEITURA`, `IN_LOCAL_FUNC_PRECARIO`, `PROP_SALAS_CLIMATIZADAS`, and `PROP_SALAS_ACESSIVEIS` (clipped to `[0, 1]`).
5. **Target Merge & Leakage Prevention**: Left-joins `saeb` on `['CO_ENTIDADE', 'NU_ANO_CENSO']`, drops non-target SAEB metrics, drops rows with missing target values, and splits train/test by `CO_ENTIDADE` using `GroupShuffleSplit`.
6. **Encoding (`src/pipelines/pipeline_encoding.py`)**:
   - **26 numerical features**: `NullableNumericCaster` → `SimpleImputer(strategy="median")` → `StandardScaler()`.
   - **2 high-cardinality geographic identifiers (`CO_MUNICIPIO`, `CO_DISTRITO`)**: `NullableNumericCaster` → leak-free `FrequencyEncoder()` → `StandardScaler()`.
   - **34 low-cardinality categorical features**: `NullableNumericCaster` → `SimpleImputer(strategy="constant", fill_value=-1)` → `OneHotEncoder(sparse_output=False, handle_unknown="ignore")`.
7. **Supervised Clustering & Rule Extraction (`src/models/`, `src/interpretability/`)**:
   - Trains `XGBRegressor` evaluated with `GroupKFold` CV and held-out test metrics (`RMSE`, `MSE`, `MAE`, `MedAE`, `MAPE`, `R2`, `Explained Variance`, `Max Error`, `Pearson r`) logged to MLflow.
   - Computes exact `TreeSHAP` values and aggregates One-Hot dummy contributions back to the 62 parent features while preserving Shapley additivity.
   - Clusters the unscaled SHAP matrix with both `K-Means` and `E-Means` (default `--clustering-method both`), aligns E-Means cluster IDs to K-Means via Hungarian matching, logs head-to-head concordance (`ARI`, `NMI`, `V-Measure`, exact agreement), criterion deltas/winners, and comparison plots/reports to MLflow, and extracts interpretable Apriori-style cluster rules on original domain features using `SkopeRules`.

---

## CLI Reference

### `src/main.py`

| Argument | Default | Description |
| :--- | :--- | :--- |
| `--db-path` | `data/edumetric.db` | Path to the DuckDB database file |
| `--censo-dir` | `data/Censo Escolar/` | Directory containing `Censo_<year>.csv` files |
| `--saeb-file` | `data/IDEB/.../divulgacao_anos_finais_escolas_2025.xlsx` | Path to the raw SAEB/IDEB `.xlsx` file |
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
| `--clustering-method` | `both` | Supervised clustering algorithm(s) on SHAP values (`both`, `kmeans`, or `emeans`) |
| `--primary-clustering` | `auto` | Primary clustering fed to SkopeRules when `--clustering-method=both` (`auto`, `kmeans`, or `emeans`) |
| `--n-clusters` | `None` | Fixed cluster count `k` (default: auto-select in `[3..7]` via Silhouette) |
| `--batch` | `None` | `MiniBatchKMeans` batch size for clustering (default: full `KMeans`) |
| `--max-shap-samples` | `None` | Optional row cap for TreeSHAP computation per split (default: all rows) |
| `--skip-rules` | `False` | Skip SkopeRules cluster rule extraction |
| `--rule-precision-min` | `0.50` | Minimum precision threshold for SkopeRules extraction |
| `--rule-recall-min` | `0.05` | Minimum recall threshold for SkopeRules extraction |

---

## Project Status & Roadmap

- [x] DuckDB database bootstrap, raw Censo Escolar CSV & SAEB/IDEB XLSX ingestion (`src/etl/db_make.py`, `src/etl/data_io.py`)
- [x] Cross-year Censo schema verification and consolidation (`src/etl/verify_columns.py`, `src/etl/aggregate_censo.py`)
- [x] Preprocessing, feature engineering, and SAEB merge (`src/etl/preprocess.py`)
- [x] End-to-end ETL pipeline and leak-free `GroupShuffleSplit` (`src/pipelines/pipeline_data.py`)
- [x] MLflow observability wrapper and MLflow Dockerfile (`src/observability/`)
- [x] Scikit-learn `ColumnTransformer` encoding & domain imputation pipelines (`src/pipelines/pipeline_encoding.py`, `src/pipelines/pipeline_imputation.py`)
- [x] XGBoost regression training, Optuna + `GroupKFold` tuning, and evaluation (`src/models/regression_xgboost.py`, `src/pipelines/pipeline_training.py`)
- [x] Clustering models — K-Means & E-Means (`src/models/clustering_kmeans.py`, `src/models/clustering_emeans.py`)
- [x] Model interpretability — SHAP & SkopeRules (`src/interpretability/`, `src/pipelines/pipeline_interpretability.py`)
- [ ] Full Docker Compose stack (`docker-compose.yml`, `src/Dockerfile.etl`, `src/Dockerfile.backend`)

---

## Research & Documentation

The `docs/` directory contains the academic manuscript drafts (`V1.tex`, `V2.tex`, `V2.pdf`) titled *"Development of a unified metric for the educational trajectory in the Brazilian public school system"*, authored by **Francisco Jairan Dionizio Pedro** and **Juliano Almeida Machado** (Institute of Informatics, UFRGS). It formalizes the **Indicator of School Trajectory (IST)** across five dimensions (*Access, Retention, Inclusion, Protection, and Completion*) to inform municipal-level educational diagnostics and *PPA* resource allocation.

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
