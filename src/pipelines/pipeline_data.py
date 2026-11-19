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
import pandas as pd
from pandas.core.frame import DataFrame
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from sklearn.model_selection import train_test_split
from typing import Optional, Sequence, Union, Tuple

# Ensure src/ is importable when executed directly
_SRC_DIR = str(Path(__file__).resolve().parent.parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from etl.data_io import load_censo_consolidado, load_saeb, save_dataframe_to_db
from etl.db_make import build_database, ensure_duckdb_exists, table_exists
from etl.preprocess import (
    CENSO_MODELING_YEARS,
    SAEB_MERGE_COLUMNS,
    preprocess_modeling_data,
)
from observability.mlflow_sevice import MLFlowHandler
from util.db_handler import DBConnection
from util.util import configure_logging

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
    run_raw_import: bool = False,
    recreate_db: bool = False,
    verify_columns: bool = False,
    save_to_db: bool = False,
    output_table: str = "df_modeling",
    read_only: bool = True,
    track_mlflow: bool = True,
    experiment_name: str = "edumetric",
    mlflow_tracking_uri: Optional[str] = None,
) -> pd.DataFrame:
    """
    Execute the complete ETL data pipeline and return the preprocessed modeling DataFrame.

    Args:
        db_path: Path to the DuckDB database file.
        censo_dir: Path to raw Censo_<year>.csv files (used if raw import is needed).
        saeb_file: Path to the raw SAEB/IDEB .xlsx file (used if raw import is needed).
        years: Census years to load from 'censo_consolidado'.
        run_raw_import: Force raw Censo & SAEB ingestion and Censo aggregation before preprocessing.
        recreate_db: Delete and recreate the DuckDB database from raw files.
        verify_columns: Verify Censo column schemas during raw database build.
        save_to_db: Persist the resulting modeling DataFrame into DuckDB.
        output_table: Target DuckDB table name when save_to_db is True.
        read_only: Open DuckDB connection in read-only mode (overridden to False if save_to_db is True).
        track_mlflow: Whether to track pipeline parameters and metrics in MLflow.
        experiment_name: MLflow experiment name.
        mlflow_tracking_uri: Optional MLflow tracking URI (defaults to MLFLOW_TRACKING_URI or local SQLite).

    Returns:
        pd.DataFrame containing the curated, feature-engineered modeling dataset merged with SAEB/IDEB.
    """
    start_time: float = time.perf_counter()

    mlflow_handler: Optional[MLFlowHandler] = None
    run_ctx = nullcontext()
    if track_mlflow:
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
            mlflow_handler = None

    with run_ctx:
        if mlflow_handler is not None and mlflow_handler.enabled:
            mlflow_handler.log_params(
                {
                    "db_path": db_path,
                    "years": ",".join(str(y) for y in years),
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

        if run_raw_import or recreate_db or not has_censo or not has_saeb:
            do_censo: bool = run_raw_import or recreate_db or not has_censo
            do_saeb: bool = run_raw_import or recreate_db or not has_saeb
            build_database(
                db_path=db_path,
                censo_dir=censo_dir,
                saeb_file=saeb_file,
                recreate=recreate_db,
                import_censo=do_censo,
                import_saeb=do_saeb,
                aggregate_censo=do_censo,
                verify_columns=verify_columns,
            )

        # Connect and run ETL read -> transform -> optional write;
        effective_read_only: bool = False if save_to_db else read_only
        db_handler = DBConnection(path=db_path, read_only=effective_read_only)
        try:
            df_censo: DataFrame = load_censo_consolidado(db_handler=db_handler, years=years)
            df_saeb: DataFrame = load_saeb(db_handler=db_handler, columns=SAEB_MERGE_COLUMNS)
            df_model: DataFrame = preprocess_modeling_data(df_censo=df_censo, df_saeb=df_saeb)

            if save_to_db:
                save_dataframe_to_db(
                    db_handler=db_handler,
                    df=df_model,
                    table_name=output_table,
                    inplace=True,
                )

            elapsed_sec: float = round(time.perf_counter() - start_time, 3)
            if mlflow_handler is not None and mlflow_handler.enabled:
                metrics: dict[str, float | int] = {
                    "raw_saeb_rows": df_saeb.shape[0],
                    "final_rows": df_model.shape[0],
                    "final_cols": df_model.shape[1],
                    "unique_schools": int(df_model["CO_ENTIDADE"].nunique()),
                    "pipeline_duration_sec": elapsed_sec,
                }
                if "VL_NOTA_MEDIA" in df_model.columns:
                    metrics["non_null_saeb_rows"] = int(df_model["VL_NOTA_MEDIA"].notna().sum())
                mlflow_handler.log_metrics(metrics)
            
            # Drop columns that are not needed for the model;
            df_model = df_model.drop(columns=["VL_NOTA_MATEMATICA", "VL_NOTA_PORTUGUES", "VL_INDICADOR_REND", "VL_OBSERVADO"])
            
            # Drop rows with missing "VL_NOTA_MEDIA" target;
            df_model = df_model.dropna(subset=["VL_NOTA_MEDIA"])
            return df_model
        finally:
            db_handler.close()

def run_train_test_split(
    df: pd.DataFrame,
    target_column: str = "VL_NOTA_MEDIA",
    train_size: float = 0.8,
    test_size: float = 0.2,
    random_state: int = 42,
    shuffle: bool = True,
    stratify: Optional[pd.Series] = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
       """
       """
       #TODO: Needs to be by school ('CO_ENTIDADE') and by year ('ANO') -> Avoiding data leakeage;
       # Split the data into training and testing sets;
       X_train, X_test, y_train, y_test = train_test_split(
        test_size=test_size, 
        train_size=train_size, 
        random_state=random_state, 
        shuffle=shuffle, 
        stratify=stratify)
       return X_train, X_test, y_train, y_test


########################################################################################################################
#
# MAIN EXECUTION
#
########################################################################################################################
if __name__ == "__main__":
    df_result = run_data_pipeline()
    print(f"Pipeline data completed: {df_result.shape[0]:,} rows x {df_result.shape[1]} columns")
