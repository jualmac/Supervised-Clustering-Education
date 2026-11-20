"""
Main entrypoint for EduMetric-KDD pipelines.
Currently invokes the ETL data pipeline (src/pipelines/pipeline_data.py).
"""
########################################################################################################################
#
# LIBRARIES
#
########################################################################################################################
from sklearn.compose._column_transformer import ColumnTransformer
import argparse
from contextlib import nullcontext
import sys
from pathlib import Path

import pandas as pd

# Ensure src/ is importable regardless of working directory
_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

# Get Pipelines;
from observability.mlflow_sevice import MLFlowHandler
from pipelines.pipeline_data import run_data_pipeline, run_train_test_split
from pipelines.pipeline_encoding import run_enconding_pipeline
from pipelines.pipeline_training import run_regression_pipeline, run_clustering_pipeline
# from pipelines.pipeline_imputation import run_feature_imputation
# from pipelines.pipeline_interpretability import run_interpretability_pipeline, run_skrope_pipeline

########################################################################################################################
#
# CLI / MAIN EXECUTION
#
########################################################################################################################
def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="EduMetric-KDD main CLI entrypoint (ETL data pipeline)."
    )
    parser.add_argument(
        "--db-path",
        default="data/edumetric.db",
        help="Path to the DuckDB database file (default: data/edumetric.db).",
    )
    parser.add_argument(
        "--censo-dir",
        default="data/Censo Escolar/",
        help="Directory containing raw Censo_<year>.csv files.",
    )
    parser.add_argument(
        "--saeb-file",
        default="data/IDEB/divulgacao_anos_finais_escolas_2025/divulgacao_anos_finais_escolas_2025.xlsx",
        help="Path to the raw SAEB/IDEB school-level .xlsx file.",
    )
    parser.add_argument(
        "--import-raw",
        action="store_true",
        help="Run raw Censo CSV & SAEB XLSX import and Censo aggregation before preprocessing.",
    )
    parser.add_argument(
        "--recreate-db",
        action="store_true",
        help="Recreate the DuckDB database from scratch before running ETL.",
    )
    parser.add_argument(
        "--verify-columns",
        action="store_true",
        help="Run column verification across censo_<year> tables when building the database.",
    )
    parser.add_argument(
        "--save-to-db",
        action="store_true",
        help="Persist the processed modeling DataFrame back into DuckDB.",
    )
    parser.add_argument(
        "--output-table",
        default="df_modeling",
        help="Target DuckDB table name when --save-to-db is set (default: df_modeling).",
    )
    parser.add_argument(
        "--experiment-name",
        default="edumetric",
        help="MLflow experiment name (default: edumetric).",
    )
    parser.add_argument(
        "--mlflow-tracking-uri",
        default=None,
        help="MLflow tracking server URI (default: MLFLOW_TRACKING_URI env var or local SQLite).",
    )
    parser.add_argument(
        "--no-mlflow",
        action="store_true",
        help="Disable MLflow tracking for this run.",
    )
    parser.add_argument(
        "--target-column",
        default="VL_NOTA_MEDIA",
        help="Target column for modeling (default: VL_NOTA_MEDIA).",
    )
    parser.add_argument(
        "--group-column",
        default="CO_ENTIDADE",
        help="Group column for leak-free train/test split (default: CO_ENTIDADE).",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Proportion of school groups allocated to the test set (default: 0.2).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for reproducible train/test splitting (default: 42).",
    )
    return parser.parse_args()

#TODO: Transformar indicadores de "print" em elementos interativos, com um loading bar p.e.;
def main() -> None:
    args: argparse.Namespace = _parse_args()

    run_ctx = nullcontext()
    if not args.no_mlflow:
        try:
            mlflow_handler = MLFlowHandler(
                experiment_name=args.experiment_name,
                tracking_uri=args.mlflow_tracking_uri,
            )
            if mlflow_handler.enabled:
                run_ctx = mlflow_handler.start_run(
                    run_name="edumetric_pipeline",
                    tags={"pipeline": "main"},
                )
        except Exception as e:
            print(f"[WARNING] Failed to initialize MLflow tracking ({e}); continuing without MLflow.")

    with run_ctx:
        print("\n--- Data ETL ---")
        df_model: pd.DataFrame = run_data_pipeline(
            db_path=args.db_path,
            censo_dir=args.censo_dir,
            saeb_file=args.saeb_file,
            target_column=args.target_column,
            run_raw_import=args.import_raw,
            recreate_db=args.recreate_db,
            verify_columns=args.verify_columns,
            save_to_db=args.save_to_db,
            output_table=args.output_table,
            track_mlflow=not args.no_mlflow,
            experiment_name=args.experiment_name,
            mlflow_tracking_uri=args.mlflow_tracking_uri,
        )

        print("\n--- EduMetric-KDD ETL Pipeline Summary ---")
        print(f"Rows: {df_model.shape[0]:,}")
        print(f"Columns: {df_model.shape[1]}")
        print(f"Unique schools (CO_ENTIDADE): {df_model['CO_ENTIDADE'].nunique():,}")
        print(f"Census years (NU_ANO_CENSO): {sorted(df_model['NU_ANO_CENSO'].dropna().unique().tolist())}")
        if args.target_column in df_model.columns:
            non_null_target = int(df_model[args.target_column].notna().sum())
            print(f"Non-null {args.target_column} rows: {non_null_target:,}")
        if args.save_to_db:
            print(f"Saved output table: '{args.output_table}' in {args.db_path}")

        print("\n--- Data Splitting ---")
        X_train, X_test, y_train, y_test = run_train_test_split( 
            df=df_model,
            target_column=args.target_column,
            group_column=args.group_column,
            test_size=args.test_size,
            random_state=args.random_state,
        )
        print(
            f"Train: {X_train.shape[0]:,} rows ({X_train[args.group_column].nunique():,} unique schools) | "
            f"Test: {X_test.shape[0]:,} rows ({X_test[args.group_column].nunique():,} unique schools)"
        )

        print (df_model.columns)
    
    # print("\n--- Data Imputation ---")
    # X_train = run_feature_imputation(X_train)
    # X_test = run_feature_imputation(X_test)

    print("\n--- Data Encoding ---")
    X_train = X_train.set_index('CO_ENTIDADE', 'NU_ANO_CENSO')
    X_test = X_test.set_index('CO_ENTIDADE', 'NU_ANO_CENSO')
    preprocessor: ColumnTransformer = run_enconding_pipeline(columns=list(X_train.columns), target_column=args.target_column)
    preprocessor.fit(X_train, y_train) # Now it 'stores' the X_train and y_train, as it is fitted with them; 

    print("\n--- Regression Training ---")
    a = run_regression_pipeline(
        preprocessor=preprocessor,
        random_state=args.random_state,
        use_feature_selection=args.use_feature_selection,
        n_jobs=args.n_jobs,
        n_trials=args.n_trials,
        batch=args.batch,
        )

    # print("\n--- Interpretability (SHAP) ---")
    # a = run_interpretability_pipeline()

    # print("\n--- Clustering Training ---")
    # a = run_clustering_pipeline()

    # print("\n--- SkropeRules Training ---")
    # a = run_skrope_pipeline()

    print ("\n--- Model Evaluation ---")

########################################################################################################################
#
#
#
########################################################################################################################
if __name__ == "__main__":
    main()