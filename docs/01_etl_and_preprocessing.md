# 01 — ETL & Preprocessing

This stage ingests raw INEP microdata into an embedded **DuckDB** analytical database, reconciles cross-year schema drift, filters the target cohort of Brazilian public schools, cleans INEP sentinel values, engineers domain features, and merges school infrastructure records with **SAEB/IDEB** performance outcomes.

## Source Modules

- `src/edumetric_kdd/etl/db_make.py` — DuckDB bootstrap (`storage_compatibility_version='v1.0.0'`) and full database build orchestration.
- `src/edumetric_kdd/etl/data_io.py` — Raw CSV/XLSX ingestion and DuckDB read/write helpers.
- `src/edumetric_kdd/etl/verify_columns.py` — Cross-year schema comparison across `censo_<year>` tables (writes `logs/column_differences.log`).
- `src/edumetric_kdd/etl/aggregate_censo.py` — Unions common columns across yearly census tables into `censo_consolidado`.
- `src/edumetric_kdd/etl/preprocess.py` — Cohort filtering, sentinel cleaning, feature engineering, column pruning, and SAEB merge.
- `src/edumetric_kdd/pipelines/pipeline_data.py` — End-to-end ETL orchestration (`run_data_pipeline`).

---

## Step-by-Step Process

### 1. Raw Data Ingestion (`db_make.py`, `data_io.py`)
- **Censo Escolar (2015–2025):** Reads `;`-delimited, `latin-1`-encoded `data/Censo Escolar/Censo_<year>.csv` files into individual yearly tables (`censo_2015` through `censo_2025`).
- **SAEB / IDEB (Anos Finais por Escola):** Streams the wide `.xlsx` workbook (`data/IDEB/divulgacao_anos_finais_escolas_2025/...xlsx`) via `zipfile` + `ElementTree.iterparse` and reshapes year-suffixed columns into a longitudinal `saeb` table keyed by `(CO_ENTIDADE, NU_ANO_CENSO)` containing `VL_NOTA_MEDIA` (default target), `VL_NOTA_MATEMATICA`, `VL_NOTA_PORTUGUES`, `VL_INDICADOR_REND`, `VL_OBSERVADO`, `VL_PROJECAO`, and approval rates.

### 2. Schema Verification & Consolidation (`verify_columns.py`, `aggregate_censo.py`)
- Compares column sets across all `censo_<year>` tables to audit INEP schema changes over time.
- Computes the intersection of common columns and builds `censo_consolidado` (~2.1M rows across 2015–2025).

### 3. Temporal Alignment & Cohort Filtering (`preprocess.py`)
- Queries `CENSO_MODELING_YEARS = ("2019", "2022", "2023", "2025")` from `censo_consolidado`.
- **COVID-19 Proxy Mapping:** Remaps `NU_ANO_CENSO == 2022` to `2021` to align with biennial SAEB cycles (`2019`, `2021`, `2023`, `2025`).
- **Cohort Filters:** Keeps only schools that are:
  - Active (`TP_SITUACAO_FUNCIONAMENTO == 1`) in **all** modeling years;
  - Public (`TP_DEPENDENCIA` in `{1, 2, 3}` — Federal, State, Municipal);
  - Regulated (`TP_REGULAMENTACAO` in `{1, 2}`);
  - Offering regular education (`IN_REGULAR == 1`).

### 4. Sentinel Cleaning & Feature Engineering (`preprocess.py`)
- **Sentinel Replacement:** Converts INEP placeholder codes (`88888`, `99999`, and `9` in `COLS_TRATAMENTO_LIXO`) to `NaN`.
- **Calendar Duration:** Computes `QT_DIAS_LETIVOS = DT_ANO_LETIVO_TERMINO - DT_ANO_LETIVO_INICIO`.
- **22 Cumulative Count Features (`GRUPOS_SOMA`):** Aggregates granular binary/count indicators into compact domain counts (e.g., `QT_INFRA_ADMINISTRATIVA`, `QT_INFRA_HIGIENE`, `QT_INFRA_ESPORTE_LAZER`, `QT_ITENS_ACESSIBILIDADE`, `QT_EQUIP_AUDIOVISUAL_TOTAL`, `QT_PC_ALUNO_TOTAL`, `QT_MODALIDADES_INTERNET`, `QT_PROF_APOIO_OPERACIONAL`, `QT_PROF_SUPORTE_ESPECIALIZADO`, `QT_PROF_PEDAGOGICO_GESTAO`, `QT_MATERIAIS_PEDAGOGICOS`, `QT_ORGAOS_COLEGIADOS`, `QT_INTEGRACAO_COMUNIDADE`).
- **Composite & Proportion Indicators:**
  - `IN_BIBLIOTECA_OU_LEITURA`, `IN_LOCAL_FUNC_PRECARIO`
  - `PROP_SALAS_CLIMATIZADAS`, `PROP_SALAS_ACESSIVEIS` (clipped to `[0, 1]`).
- **Column Pruning:** Drops raw constituent columns that were rolled up into engineered aggregates, private-school-only columns, and date strings.

### 5. Target Merge & Leakage Prevention (`pipeline_data.py`)
- Left-joins `saeb` on `['CO_ENTIDADE', 'NU_ANO_CENSO']`.
- Drops all non-target SAEB metrics (e.g., Math/Portuguese sub-scores, IDEB observed/projected) so they cannot leak the target (`VL_NOTA_MEDIA`).
- Drops rows with missing target values and optionally persists the curated dataset to DuckDB (`--save-to-db --output-table df_modeling`).

---

## Execution & Outputs

```bash
# Build DuckDB from raw Censo + SAEB files
uv run python -m edumetric_kdd.etl.db_make --verify-columns

# Run standalone ETL pipeline
uv run python -m edumetric_kdd.pipelines.pipeline_data
```

- **Curated Dataset Shape (reference run):** `112,873` rows × `65` columns across `38,238` unique public schools.
- **MLflow Metrics Logged:** `censo_raw_rows`, `censo_filtered_rows`, `merged_rows`, `raw_saeb_rows`, `non_null_saeb_rows`, `final_rows`, `final_cols`, `unique_schools`, `pipeline_duration_sec`.

---

*Next: [02 — Splitting, Imputation & Encoding](02_splitting_imputation_and_encoding.md)*
