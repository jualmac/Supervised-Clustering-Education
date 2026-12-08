"""
End-to-end ETL data pipeline for EduMetric-KDD.
Coordinates database readiness, raw ingestion (when required), data loading,
preprocessing/feature engineering, MLflow observability tracking, and optional
persistence back to DuckDB.
"""
########################################################################################################################
#
# LIBRARIES
#
########################################################################################################################
from pandas.core.frame import DataFrame
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from edumetric_kdd.etl.data_io import (
    load_afd,
    load_censo_consolidado,
    load_saeb,
    load_tdi,
    save_dataframe_to_db,
)
from edumetric_kdd.etl.db_make import build_database, ensure_duckdb_exists, table_exists
from edumetric_kdd.etl.preprocess import (
    AFD_MERGE_COLUMNS,
    CENSO_MODELING_YEARS,
    SAEB_MERGE_COLUMNS,
    TDI_MERGE_COLUMNS,
    preprocess_modeling_data,
)
from edumetric_kdd.observability.mlflow_sevice import (
    MLFlowHandler,
    has_active_run,
    log_active_metrics,
    log_active_params,
)
from edumetric_kdd.util.db_handler import DBConnection
from edumetric_kdd.util.util import configure_logging

logger = configure_logging(__name__)

########################################################################################################################
#
# PIPELINE FUNCTION
#
########################################################################################################################
def run_data_pipeline(
    db_path: str = "data/edumetric.db",
    censo_dir: str = "data/Censo Escolar/",
    saeb_file: str = "data/IDEB/divulgacao_anos_finais_escolas_2025/divulgacao_anos_finais_escolas_2025.xlsx",
    years: Sequence[Union[str, int]] = CENSO_MODELING_YEARS,
    target_column: str = "VL_NOTA_MEDIA",
    run_raw_import: bool = False,
    recreate_db: bool = False,
    verify_columns: bool = False,
    save_to_db: bool = False,
    output_table: str = "df_modeling",
    read_only: bool = True,
    track_mlflow: bool = True,
    experiment_name: str = "edumetric",
    mlflow_tracking_uri: Optional[str] = None,
    afd_dir: str = "data/Docente/",
    tdi_dir: str = "data/Distor/",
) -> pd.DataFrame:
    """
    Execute the complete ETL data pipeline and return the preprocessed modeling DataFrame.

    Args:
        db_path: Path to the DuckDB database file.
        censo_dir: Path to raw Censo_<year>.csv files (used if raw import is needed).
        saeb_file: Path to the raw SAEB/IDEB .xlsx file (used if raw import is needed).
        years: Census years to load from 'censo_consolidado'.
        target_column: Target SAEB column to retain and filter non-null rows on (default: 'VL_NOTA_MEDIA').
        run_raw_import: Force raw Censo, SAEB, AFD & TDI ingestion and consolidation before preprocessing.
        recreate_db: Delete and recreate the DuckDB database from scratch before running ETL.
        verify_columns: Verify Censo column schemas during raw database build.
        save_to_db: Persist the resulting modeling DataFrame into DuckDB.
        output_table: Target DuckDB table name when save_to_db is True.
        read_only: Open DuckDB connection in read-only mode (overridden to False if save_to_db is True).
        track_mlflow: Whether to track pipeline parameters and metrics in MLflow.
        experiment_name: MLflow experiment name.
        mlflow_tracking_uri: Optional MLflow tracking URI (defaults to MLFLOW_TRACKING_URI or local SQLite).
        afd_dir: Path to raw AFD_ESCOLAS_<year>.xlsx files (used if raw import is needed).
        tdi_dir: Path to raw TDI_ESCOLAS_<year>.xlsx files (used if raw import is needed).

    Returns:
        pd.DataFrame containing the curated, feature-engineered modeling dataset merged with AFD, TDI, and SAEB/IDEB.
    """
    start_time: float = time.perf_counter()

    run_ctx = nullcontext()
    if track_mlflow and not has_active_run():
        try:
            mlflow_handler = MLFlowHandler(
                experiment_name=experiment_name,
                tracking_uri=mlflow_tracking_uri,
            )
            if mlflow_handler.enabled:
                run_ctx = mlflow_handler.start_run(
                    run_name="etl_data_pipeline",
                    tags={"pipeline": "etl_data", "stage": "preprocessing"},
                )
        except Exception as e:
            logger.warning("Failed to initialize MLflow tracking (%s); continuing without MLflow.", e)

    with run_ctx:
        if track_mlflow:
            log_active_params(
                {
                    "db_path": db_path,
                    "years": ",".join(str(y) for y in years),
                    "target_column": target_column,
                    "run_raw_import": run_raw_import,
                    "recreate_db": recreate_db,
                    "verify_columns": verify_columns,
                    "save_to_db": save_to_db,
                    "output_table": output_table if save_to_db else None,
                }
            )

        # Ensure database exists;
        ensure_duckdb_exists(path=db_path)

        # Check required base tables and build raw database when needed;
        has_censo: bool = table_exists("censo_consolidado", db_path=db_path)
        has_saeb: bool = table_exists("saeb", db_path=db_path)
        has_afd: bool = table_exists("afd_consolidado", db_path=db_path)
        has_tdi: bool = table_exists("tdi_consolidado", db_path=db_path)

        if run_raw_import or recreate_db or not has_censo or not has_saeb or not has_afd or not has_tdi:
            do_censo: bool = run_raw_import or recreate_db or not has_censo
            do_saeb: bool = run_raw_import or recreate_db or not has_saeb
            do_afd: bool = run_raw_import or recreate_db or not has_afd
            do_tdi: bool = run_raw_import or recreate_db or not has_tdi
            build_database(
                db_path=db_path,
                censo_dir=censo_dir,
                saeb_file=saeb_file,
                recreate=recreate_db,
                import_censo=do_censo,
                import_saeb=do_saeb,
                aggregate_censo=do_censo,
                verify_columns=verify_columns,
                afd_dir=afd_dir,
                tdi_dir=tdi_dir,
                import_afd=do_afd,
                import_tdi=do_tdi,
                aggregate_afd=do_afd,
                aggregate_tdi=do_tdi,
            )

        # Connect and run ETL read -> transform -> optional write;
        effective_read_only: bool = False if save_to_db else read_only
        db_handler = DBConnection(path=db_path, read_only=effective_read_only)
        try:
            df_censo: pd.DataFrame = load_censo_consolidado(db_handler=db_handler, years=years)
            df_saeb: pd.DataFrame = load_saeb(db_handler=db_handler, columns=SAEB_MERGE_COLUMNS)
            df_afd: pd.DataFrame = load_afd(db_handler=db_handler, columns=AFD_MERGE_COLUMNS)
            df_tdi: pd.DataFrame = load_tdi(db_handler=db_handler, columns=TDI_MERGE_COLUMNS)
            df_model: pd.DataFrame = preprocess_modeling_data(
                df_censo=df_censo,
                df_saeb=df_saeb,
                df_afd=df_afd,
                df_tdi=df_tdi,
            )

            # Drop non-target SAEB metric columns to prevent target leakage;
            saeb_metric_cols = [
                col for col in SAEB_MERGE_COLUMNS
                if col not in ("CO_ENTIDADE", "NU_ANO_CENSO", target_column)
            ]
            df_model = df_model.drop(columns=saeb_metric_cols, errors="ignore")

            # Drop rows with missing target;
            if target_column in df_model.columns:
                df_model = df_model.dropna(subset=[target_column]).copy()

            if save_to_db:
                save_dataframe_to_db(
                    db_handler=db_handler,
                    df=df_model,
                    table_name=output_table,
                    inplace=True,
                )

            elapsed_sec: float = round(time.perf_counter() - start_time, 3)
            if track_mlflow:
                metrics: dict[str, float | int] = {
                    "raw_saeb_rows": df_saeb.shape[0],
                    "raw_afd_rows": df_afd.shape[0],
                    "raw_tdi_rows": df_tdi.shape[0],
                    "final_rows": df_model.shape[0],
                    "final_cols": df_model.shape[1],
                    "unique_schools": int(df_model["CO_ENTIDADE"].nunique()),
                    "pipeline_duration_sec": elapsed_sec,
                }
                if target_column in df_model.columns:
                    metrics["non_null_saeb_rows"] = int(df_model[target_column].notna().sum())
                log_active_metrics(metrics)

            return df_model
        finally:
            db_handler.close()

def run_train_test_split(
    df: pd.DataFrame,
    target_column: str = "VL_NOTA_MEDIA",
    group_column: str = "CO_ENTIDADE",
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Split the modeling DataFrame into train and test sets grouped by school (CO_ENTIDADE),
    ensuring the same school never appears in both train and test across different years.

    Args:
        df: Preprocessed modeling DataFrame.
        target_column: Name of the target column (default: 'VL_NOTA_MEDIA').
        group_column: Column defining indivisible groups (default: 'CO_ENTIDADE').
        test_size: Proportion of groups to allocate to the test set (default: 0.2).
        random_state: Random seed for reproducible group shuffling (default: 42).

    Returns:
        Tuple of (X_train, X_test, y_train, y_test).
    """
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in DataFrame.")
    if group_column not in df.columns:
        raise ValueError(f"Group column '{group_column}' not found in DataFrame.")
    if df[target_column].isna().any():
        raise ValueError(f"Target column '{target_column}' contains missing values; drop or impute before splitting.")
    if df[group_column].isna().any():
        raise ValueError(f"Group column '{group_column}' contains missing values; cannot perform leak-free group split.")

    # Separate features and target;
    X: pd.DataFrame = df.drop(columns=[target_column])
    y: pd.Series = df[target_column]
    groups: pd.Series = df[group_column]

    # Splitting method -> Encodes arbitrary groupings, in this case, by School;
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))

    X_train = X.iloc[train_idx].copy()
    X_test = X.iloc[test_idx].copy()
    y_train = y.iloc[train_idx].copy()
    y_test = y.iloc[test_idx].copy()

    train_groups = set(X_train[group_column].unique())
    test_groups = set(X_test[group_column].unique())
    overlap = train_groups.intersection(test_groups)
    if overlap:
        raise RuntimeError(f"Data leakage detected: {len(overlap)} groups appear in both train and test.")

    log_active_metrics(
        {
            "train_rows": len(X_train),
            "test_rows": len(X_test),
            "train_unique_groups": len(train_groups),
            "test_unique_groups": len(test_groups),
        }
    )
    logger.info(
        "GroupShuffleSplit by '%s': train=%d rows (%d groups), test=%d rows (%d groups), overlap=0.",
        group_column,
        len(X_train),
        len(train_groups),
        len(X_test),
        len(test_groups),
    )
    return X_train, X_test, y_train, y_test


########################################################################################################################
#
# MAIN EXECUTION
#
########################################################################################################################
if __name__ == "__main__":
    df_result: DataFrame = run_data_pipeline()
    print(f"Pipeline data completed: {df_result.shape[0]:,} rows x {df_result.shape[1]} columns")
