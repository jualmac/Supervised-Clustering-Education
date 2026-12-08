"""
End-to-end integration tests for MLflow fallback safety and the complete
`src/main.py` pipeline execution from DuckDB ETL through K-Means & SkopeRules.
"""
import math
import sys
from pathlib import Path

import duckdb
import mlflow
from mlflow.tracking import MlflowClient

import edumetric_kdd.main as main_cli
import edumetric_kdd.observability.mlflow_sevice as mlflow_service
from edumetric_kdd.observability.mlflow_sevice import MLFlowHandler


def test_mlflow_handler_unreachable_http_fallback(tmp_path: Path, monkeypatch) -> None:
    """Verify unreachable HTTP MLflow URIs safely fall back to local SQLite and filter NaN metrics."""
    fallback_db = tmp_path / "fallback_mlflow.db"
    fallback_artifacts = tmp_path / "fallback_mlruns"
    fallback_artifacts.mkdir(parents=True, exist_ok=True)
    fallback_uri = f"sqlite:///{fallback_db}"

    monkeypatch.setattr(mlflow_service, "_default_sqlite_uri", lambda: fallback_uri)
    mlflow.set_tracking_uri(fallback_uri)
    if mlflow.get_experiment_by_name("fallback_exp") is None:
        mlflow.create_experiment("fallback_exp", artifact_location=fallback_artifacts.as_uri())

    handler = MLFlowHandler(
        experiment_name="fallback_exp",
        tracking_uri="http://127.0.0.1:59999",
    )
    assert handler.tracking_uri == fallback_uri
    with handler.start_run(run_name="fallback_check") as run:
        handler.log_metrics({"valid_metric": 1.25, "nan_metric": float("nan"), "inf_metric": math.inf})
        run_id = run.info.run_id

    client = MlflowClient(fallback_uri)
    logged_run = client.get_run(run_id)
    assert logged_run.data.metrics["valid_metric"] == 1.25
    assert "nan_metric" not in logged_run.data.metrics
    assert "inf_metric" not in logged_run.data.metrics


def test_full_cli_main_end_to_end(
    populated_test_db: str,
    isolated_mlflow_uri: dict,
    monkeypatch,
) -> None:
    """
    Execute the complete CLI pipeline in src/main.py end-to-end against an isolated
    DuckDB database and isolated MLflow tracking backend (auto-selecting k via Silhouette).
    """
    argv = [
        "src/main.py",
        "--db-path",
        populated_test_db,
        "--save-to-db",
        "--output-table",
        "df_modeling_e2e",
        "--experiment-name",
        isolated_mlflow_uri["experiment_name"],
        "--mlflow-tracking-uri",
        isolated_mlflow_uri["tracking_uri"],
        "--tune",
        "--n-trials",
        "2",
        "--cv-splits",
        "3",
        "--rule-precision-min",
        "0.5",
        "--rule-recall-min",
        "0.05",
    ]
    monkeypatch.setattr(sys, "argv", argv)

    main_cli.main()

    # 1. Verify DuckDB modeling table persisted
    con = duckdb.connect(populated_test_db, read_only=True)
    row_count = con.execute("SELECT COUNT(*) FROM df_modeling_e2e").fetchone()[0]
    con.close()
    assert row_count == 159

    # 2. Verify MLflow run status, metrics, params, model, and K-Means-only artifacts
    client = MlflowClient(isolated_mlflow_uri["tracking_uri"])
    exp = client.get_experiment_by_name(isolated_mlflow_uri["experiment_name"])
    assert exp is not None

    runs = client.search_runs([exp.experiment_id], order_by=["start_time DESC"], max_results=1)
    assert len(runs) == 1
    run = runs[0]
    assert run.info.status == "FINISHED"

    metrics = run.data.metrics
    required_metrics = [
        "baseline_test_rmse",
        "optuna_best_cv_rmse",
        "cv_rmse_mean",
        "cv_r2_mean",
        "test_rmse",
        "test_mae",
        "test_medae",
        "test_mape",
        "test_r2",
        "test_explained_variance",
        "test_pearson_r",
        "shap_train_additivity_max_error",
        "shap_test_additivity_max_error",
        "cluster_train_silhouette_score",
        "cluster_train_calinski_harabasz_score",
        "cluster_train_davies_bouldin_score",
        "cluster_train_inertia",
        "cluster_train_normalized_cluster_entropy",
        "cluster_train_target_eta_squared",
        "cluster_train_target_anova_f",
        "cluster_train_target_cluster_spread",
        "cluster_test_silhouette_score",
        "cluster_test_calinski_harabasz_score",
        "cluster_test_davies_bouldin_score",
        "cluster_test_normalized_cluster_entropy",
        "cluster_test_target_eta_squared",
        "cluster_test_target_anova_f",
        "cluster_test_target_cluster_spread",
        "rules_total_count",
        "rules_train_mean_precision",
    ]
    for metric_key in required_metrics:
        assert metric_key in metrics, f"Missing MLflow metric: {metric_key}"

    assert not any(k.startswith(("emeans_", "h2h_")) for k in metrics)
    assert metrics["shap_train_additivity_max_error"] < 1e-3
    assert metrics["shap_test_additivity_max_error"] < 1e-3
    assert run.data.params["clustering_algorithm"] == "kmeans"

    def _list_all_artifacts(run_id: str, path: str = "") -> list[str]:
        found = []
        for item in client.list_artifacts(run_id, path):
            if item.is_dir:
                found.extend(_list_all_artifacts(run_id, item.path))
            else:
                found.append(item.path)
        return found

    artifacts = _list_all_artifacts(run.info.run_id)
    for expected_artifact in [
        "regression/predictions_vs_actual_and_residuals.png",
        "regression/optuna_trials.json",
        "shap_train/shap_train_feature_importance.json",
        "shap_train/shap_train_summary_bar.png",
        "shap_train/shap_train_beeswarm.png",
        "clustering/k_selection_sweep.json",
        "clustering/k_selection_curve.png",
        "clustering/cluster_profiles.json",
        "clustering/cluster_shap_drivers_heatmap.png",
        "clustering/cluster_target_boxplots.png",
        "rules/cluster_skope_rules.json",
        "rules/cluster_skope_rules.md",
        "config/features.toml",
        "run_summary.md",
    ]:
        assert expected_artifact in artifacts, f"Missing MLflow artifact: {expected_artifact}"

    assert "clustering/head_to_head_comparison.json" not in artifacts
    assert "clustering/emeans_shap_drivers_heatmap.png" not in artifacts
