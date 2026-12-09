"""
Main CLI entrypoint for EduMetric-KDD pipelines:
ETL -> Leak-Free Group Split -> Domain Imputation & Feature Encoding ->
XGBoost Regression (with GroupKFold CV & optional Optuna tuning) ->
TreeSHAP Explainability -> Supervised K-Means Clustering on SHAP Values ->
SkopeRules Cluster Rule Extraction -> Comprehensive MLflow Tracking.
"""
########################################################################################################################
#
# LIBRARIES
#
########################################################################################################################
import argparse
import sys
from contextlib import nullcontext
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer

# Pipelines & Observability
from edumetric_kdd.models.clustering_baseline import (
    format_baseline_summary,
    run_baseline_clustering_pipeline,
)
from edumetric_kdd.observability.mlflow_sevice import (
    MLFlowHandler,
    log_active_artifact,
    log_active_text,
)
from edumetric_kdd.pipelines.pipeline_data import run_data_pipeline, run_train_test_split
from edumetric_kdd.pipelines.pipeline_encoding import (
    ACTIVE_FEATURES,
    FEATURES_CONFIG_PATH,
    run_encoding_pipeline,
)
from edumetric_kdd.pipelines.pipeline_imputation import run_feature_imputation
from edumetric_kdd.pipelines.pipeline_interpretability import (
    run_interpretability_pipeline,
    run_skrope_pipeline,
)
from edumetric_kdd.pipelines.pipeline_training import (
    run_clustering_pipeline,
    run_regression_pipeline,
)

########################################################################################################################
#
# CLI / MAIN EXECUTION
#
########################################################################################################################
def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="EduMetric-KDD main CLI entrypoint (ETL, Regression, SHAP, Supervised K-Means Clustering, SkopeRules)."
    )
    parser.add_argument(
        "--mode",
        default="full",
        choices=["full", "clustering-only"],
        help="Execution mode: 'full' (Regression -> SHAP -> Clustering) or 'clustering-only' (unsupervised baseline on encoded features).",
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
        "--afd-dir",
        default="data/Docente/",
        help="Directory containing raw AFD_ESCOLAS_<year>.xlsx files.",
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
        help="Random seed for reproducible splitting, modeling, and clustering (default: 42).",
    )
    parser.add_argument(
        "--use-feature-selection",
        action="store_true",
        help="Enable SelectKBest feature selection inside the regression pipeline.",
    )
    parser.add_argument(
        "--n-features",
        type=int,
        default=50,
        help="Number of top encoded features to retain when --use-feature-selection is enabled (default: 50).",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Run Optuna hyperparameter tuning with GroupKFold CV for XGBoost.",
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=15,
        help="Number of Optuna trials when --tune is enabled (default: 15).",
    )
    parser.add_argument(
        "--cv-splits",
        type=int,
        default=5,
        help="Number of GroupKFold CV splits for regression evaluation (default: 5).",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=-1,
        help="Number of parallel CPU threads for XGBoost (default: -1).",
    )
    parser.add_argument(
        "--device",
        default="CPU",
        choices=["CPU", "GPU", "CUDA"],
        help="Compute device for XGBoost training (default: CPU).",
    )
    parser.add_argument(
        "--n-clusters",
        type=int,
        default=None,
        help="Fixed cluster count k for K-Means on SHAP values (default: auto-select in [3..7] via Silhouette).",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=None,
        help="MiniBatchKMeans batch size when clustering large SHAP matrices (default: full KMeans).",
    )
    parser.add_argument(
        "--max-shap-samples",
        type=int,
        default=None,
        help="Optional cap on rows explained with TreeSHAP per split (default: all rows).",
    )
    parser.add_argument(
        "--skip-rules",
        action="store_true",
        help="Skip SkopeRules cluster rule extraction.",
    )
    parser.add_argument(
        "--rule-precision-min",
        type=float,
        default=0.50,
        help="Minimum precision threshold for SkopeRules extraction (default: 0.50).",
    )
    parser.add_argument(
        "--rule-recall-min",
        type=float,
        default=0.05,
        help="Minimum recall threshold for SkopeRules extraction (default: 0.05).",
    )
    return parser.parse_args()


def main() -> None:
    args: argparse.Namespace = _parse_args()
    track_mlflow = not args.no_mlflow

    run_ctx = nullcontext()
    if track_mlflow:
        try:
            mlflow_handler = MLFlowHandler(
                experiment_name=args.experiment_name,
                tracking_uri=args.mlflow_tracking_uri,
            )
            if mlflow_handler.enabled:
                run_ctx = mlflow_handler.start_run(
                    run_name="edumetric_clustering_baseline" if args.mode == "clustering-only" else "edumetric_pipeline",
                    tags={
                        "pipeline": "main",
                        "mode": args.mode,
                        "clustering_algorithm": "minibatch_kmeans" if (args.batch and args.batch > 0) else "kmeans",
                    },
                )
        except Exception as e:
            print(f"[WARNING] Failed to initialize MLflow tracking ({e}); continuing without MLflow.")
            track_mlflow = False

    with run_ctx:
        print("\n--- Data ETL ---")
        df_model: pd.DataFrame = run_data_pipeline(
            db_path=args.db_path,
            censo_dir=args.censo_dir,
            saeb_file=args.saeb_file,
            afd_dir=args.afd_dir,
            target_column=args.target_column,
            run_raw_import=args.import_raw,
            recreate_db=args.recreate_db,
            verify_columns=args.verify_columns,
            save_to_db=args.save_to_db,
            output_table=args.output_table,
            track_mlflow=track_mlflow,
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

        print("\n--- Data Imputation ---")
        index_cols = [args.group_column, "NU_ANO_CENSO"]
        X_train = X_train.set_index(index_cols)
        X_test = X_test.set_index(index_cols)
        y_train.index = X_train.index
        y_test.index = X_test.index
        groups_train = pd.Series(
            X_train.index.get_level_values(args.group_column),
            index=X_train.index,
            name=args.group_column,
        )

        active_set = set(ACTIVE_FEATURES)
        selected_cols = [c for c in X_train.columns if c in active_set]
        dropped_cols = [c for c in X_train.columns if c not in active_set]
        if not selected_cols:
            raise ValueError(
                f"No active features from {FEATURES_CONFIG_PATH} match the modeling DataFrame columns."
            )
        X_train = X_train[selected_cols]
        X_test = X_test[selected_cols]
        if dropped_cols:
            print(f"Deactivated {len(dropped_cols)} feature(s) via {FEATURES_CONFIG_PATH.name}: {dropped_cols}")
        if track_mlflow and FEATURES_CONFIG_PATH.is_file():
            log_active_artifact(str(FEATURES_CONFIG_PATH), artifact_path="config")

        X_train_imp, X_test_imp, _ = run_feature_imputation(X_train=X_train, X_test=X_test)

        print("\n--- Data Encoding ---")
        preprocessor: ColumnTransformer = run_encoding_pipeline(
            columns=list(X_train.columns),
            target_column=args.target_column,
        )

        if args.mode == "clustering-only":
            print("\n--- Baseline Clustering Training (Unsupervised) ---")
            cluster_results = run_baseline_clustering_pipeline(
                preprocessor=preprocessor,
                X_train=X_train,
                X_test=X_test,
                y_train=y_train,
                y_test=y_test,
                X_domain_train=X_train_imp,
                X_domain_test=X_test_imp,
                n_clusters=args.n_clusters,
                batch=args.batch,
                random_state=args.random_state,
                log_mlflow=track_mlflow,
            )

            rules_results = None
            if not args.skip_rules:
                print("\n--- SkopeRules Training ---")
                rules_results = run_skrope_pipeline(
                    X_train_domain=X_train_imp,
                    labels_train=cluster_results["labels_train"],
                    X_test_domain=X_test_imp,
                    labels_test=cluster_results["labels_test"],
                    precision_min=args.rule_precision_min,
                    recall_min=args.rule_recall_min,
                    random_state=args.random_state,
                    log_mlflow=track_mlflow,
                )

            summary_lines = format_baseline_summary(
                n_train=len(X_train),
                n_test=len(X_test),
                selected_cols=selected_cols,
                dropped_cols=dropped_cols,
                cluster_results=cluster_results,
                rules_results=rules_results,
            )
            print("\n" + "\n".join(summary_lines))
            if track_mlflow:
                md_lines = [
                    "# Baseline Clustering Evaluation Summary",
                    "",
                    *[f"- {line}" for line in summary_lines[1:]],
                    "",
                ]
                log_active_text("\n".join(md_lines), "run_summary.md")
            return

        print("\n--- Regression Training ---")
        reg_results = run_regression_pipeline(
            preprocessor=preprocessor,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            groups_train=groups_train,
            tune=args.tune,
            n_trials=args.n_trials,
            cv_splits=args.cv_splits,
            use_feature_selection=args.use_feature_selection,
            n_features=args.n_features,
            random_state=args.random_state,
            n_jobs=args.n_jobs,
            mode=args.device,
            log_mlflow=track_mlflow,
        )

        print("\n--- Interpretability (SHAP) ---")
        shap_results = run_interpretability_pipeline(
            regression_pipeline=reg_results["pipeline"],
            X_train=X_train,
            X_test=X_test,
            max_samples=args.max_shap_samples,
            random_state=args.random_state,
            log_mlflow=track_mlflow,
        )
        shap_train_df = shap_results["shap_train"]
        shap_test_df = shap_results["shap_test"]

        y_train_aligned = y_train.loc[shap_train_df.index]
        y_test_aligned = y_test.loc[shap_test_df.index] if shap_test_df is not None else None
        X_train_dom_aligned = X_train_imp.loc[shap_train_df.index]
        X_test_dom_aligned = (
            X_test_imp.loc[shap_test_df.index]
            if shap_test_df is not None and X_test_imp is not None
            else None
        )

        print("\n--- Clustering Training ---")
        cluster_results = run_clustering_pipeline(
            X_shap_train=shap_train_df,
            X_shap_test=shap_test_df,
            y_train=y_train_aligned,
            y_test=y_test_aligned,
            X_domain_train=X_train_dom_aligned,
            X_domain_test=X_test_dom_aligned,
            n_clusters=args.n_clusters,
            batch=args.batch,
            random_state=args.random_state,
            log_mlflow=track_mlflow,
        )

        rules_results = None
        if not args.skip_rules:
            print("\n--- SkopeRules Training ---")
            rules_results = run_skrope_pipeline(
                X_train_domain=X_train_dom_aligned,
                labels_train=cluster_results["labels_train"],
                X_test_domain=X_test_dom_aligned,
                labels_test=cluster_results["labels_test"],
                precision_min=args.rule_precision_min,
                recall_min=args.rule_recall_min,
                random_state=args.random_state,
                log_mlflow=track_mlflow,
            )

        tm = reg_results["test_metrics"]
        cvm = reg_results["cv_metrics"]
        bm = reg_results["baseline_metrics"]
        top5 = shap_results["importance_df"].head(5)
        ctm = cluster_results["train_metrics"]
        cte = cluster_results["test_metrics"]

        summary_lines = [
            "--- Model Evaluation ---",
            (
                f"Dataset: {len(X_train) + len(X_test):,} rows "
                f"(Train={len(X_train):,}, Test={len(X_test):,}) | "
                f"Active Features={len(selected_cols)}"
                + (f" | Deactivated={dropped_cols}" if dropped_cols else "")
            ),
            (
                f"Baseline Test RMSE: {bm['baseline_test_rmse']:.4f} | "
                f"XGBoost Test RMSE: {tm['test_rmse']:.4f} | MAE: {tm['test_mae']:.4f} | "
                f"MedAE: {tm['test_medae']:.4f} | MAPE: {tm['test_mape']:.4f} | R2: {tm['test_r2']:.4f}"
            ),
        ]
        if cvm:
            summary_lines.append(
                f"GroupKFold ({args.cv_splits}-fold) CV RMSE: {cvm['cv_rmse_mean']:.4f} +/- {cvm['cv_rmse_std']:.4f} | "
                f"CV R2: {cvm['cv_r2_mean']:.4f} +/- {cvm['cv_r2_std']:.4f}"
            )
        summary_lines.append(
            "Top 5 SHAP Drivers: "
            + ", ".join(f"{r.feature} ({r.mean_abs_shap:.4f})" for r in top5.itertuples())
        )
        summary_lines.append(
            f"Clustering ({cluster_results['algorithm']}, k={cluster_results['n_clusters']}): "
            f"Train Sil={ctm.get('cluster_train_silhouette_score', float('nan')):.4f}, "
            f"CH={ctm.get('cluster_train_calinski_harabasz_score', float('nan')):.1f}, "
            f"DB={ctm.get('cluster_train_davies_bouldin_score', float('nan')):.4f}, "
            f"Eta2={ctm.get('cluster_train_target_eta_squared', float('nan')):.4f}"
        )
        if cte:
            summary_lines.append(
                f"Clustering Test: Sil={cte.get('cluster_test_silhouette_score', float('nan')):.4f}, "
                f"DB={cte.get('cluster_test_davies_bouldin_score', float('nan')):.4f}, "
                f"Eta2={cte.get('cluster_test_target_eta_squared', float('nan')):.4f}, "
                f"Spread={cte.get('cluster_test_target_cluster_spread', float('nan')):.4f}"
            )
        if rules_results is not None:
            rm = rules_results["metrics"]
            summary_lines.append(
                f"SkopeRules: {int(rm['rules_total_count'])} rules across "
                f"{int(rm['rules_clusters_with_rules'])}/{cluster_results['n_clusters']} clusters | "
                f"Train Prec={rm['rules_train_mean_precision']:.3f}, Lift={rm['rules_train_mean_lift']:.2f} | "
                f"Test Prec={rm.get('rules_test_mean_precision', 0.0):.3f}, Lift={rm.get('rules_test_mean_lift', 0.0):.2f}"
            )

        summary_text = "\n".join(summary_lines)
        print(f"\n{summary_text}")
        if track_mlflow:
            md_lines = [
                "# Model Evaluation Summary",
                "",
                *[f"- {line}" for line in summary_lines[1:]],
                "",
            ]
            log_active_text("\n".join(md_lines), "run_summary.md")


########################################################################################################################
#
# ENTRYPOINT
#
########################################################################################################################
if __name__ == "__main__":
    main()
