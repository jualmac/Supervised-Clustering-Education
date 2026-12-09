"""
End-to-end integration tests for MLflow fallback safety and the complete
`src/main.py` pipeline execution from DuckDB ETL through K-Means & SkopeRules.
"""
import json
import math
import sys
from pathlib import Path

import duckdb
import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow.tracking import MlflowClient

import edumetric_kdd.main as main_cli
import edumetric_kdd.observability.mlflow_sevice as mlflow_service
from edumetric_kdd.observability.mlflow_sevice import MLFlowHandler
from edumetric_kdd.pipelines.pipeline_multiseed import (
    aggregate_seed_metrics,
    aggregate_shap_importance,
    generate_random_seeds,
)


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
        "viz_pca_pc1_explained_variance",
        "viz_pca_pc2_explained_variance",
        "viz_pca_total_explained_variance",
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
        "clustering/pca_2d_clusters.png",
        "clustering/cluster_shap_drivers_heatmap.png",
        "clustering/cluster_shap_profile_bars.png",
        "clustering/cluster_visualization_metadata.json",
        "clustering/cluster_target_boxplots.png",
        "rules/cluster_skope_rules.json",
        "rules/cluster_skope_rules.md",
        "config/features.toml",
        "run_summary.md",
    ]:
        assert expected_artifact in artifacts, f"Missing MLflow artifact: {expected_artifact}"

    assert "clustering/head_to_head_comparison.json" not in artifacts
    assert "clustering/emeans_shap_drivers_heatmap.png" not in artifacts


def test_multiseed_helpers_math_and_seed_generation() -> None:
    """Verify random seed generation uniqueness/bounds and sample std (ddof=1) aggregation."""
    seeds = generate_random_seeds(8)
    assert len(seeds) == 8
    assert len(set(seeds)) == 8
    assert all(1 <= s < 1_000_000_000 for s in seeds)

    with pytest.raises(ValueError):
        generate_random_seeds(0)

    agg = aggregate_seed_metrics(
        [
            {"test_rmse": 0.40, "test_r2": 0.60},
            {"test_rmse": 0.50, "test_r2": 0.70},
            {"test_rmse": 0.60, "test_r2": 0.80},
        ]
    )
    assert math.isclose(agg["test_rmse"]["mean"], 0.50, rel_tol=1e-9)
    assert math.isclose(agg["test_rmse"]["std"], float(np.std([0.40, 0.50, 0.60], ddof=1)), rel_tol=1e-9)
    assert math.isclose(agg["test_r2"]["mean"], 0.70, rel_tol=1e-9)

    df1 = pd.DataFrame({"feature": ["A", "B"], "mean_abs_shap": [0.4, 0.1], "importance_share": [0.8, 0.2]})
    df2 = pd.DataFrame({"feature": ["A", "B"], "mean_abs_shap": [0.6, 0.3], "importance_share": [0.67, 0.33]})
    agg_shap = aggregate_shap_importance([df1, df2])
    assert list(agg_shap["feature"]) == ["A", "B"]
    assert math.isclose(agg_shap.loc[0, "mean_abs_shap_mean"], 0.5, rel_tol=1e-9)
    assert math.isclose(agg_shap.loc[0, "mean_abs_shap_std"], float(np.std([0.4, 0.6], ddof=1)), rel_tol=1e-9)


def test_multiseed_cli_full_and_clustering_only(
    populated_test_db: str,
    isolated_mlflow_uri: dict,
    monkeypatch,
    capsys,
) -> None:
    """
    Verify `--n-repeats` runs multiple random seeds, logs each run's seed in nested MLflow runs
    and console output, and reports final metrics as `mean +/- std` in both modes.
    """
    # 1. Full mode with --n-repeats 2
    argv_full = [
        "src/main.py",
        "--db-path",
        populated_test_db,
        "--experiment-name",
        isolated_mlflow_uri["experiment_name"],
        "--mlflow-tracking-uri",
        isolated_mlflow_uri["tracking_uri"],
        "--n-repeats",
        "2",
        "--cv-splits",
        "3",
        "--n-clusters",
        "3",
    ]
    monkeypatch.setattr(sys, "argv", argv_full)
    main_cli.main()
    captured_full = capsys.readouterr().out

    assert "Aggregated Model Evaluation (N=2 Seeds)" in captured_full
    assert "XGBoost Test RMSE:" in captured_full and "+/-" in captured_full
    assert "Clustering (kmeans, k=3): Train Sil=" in captured_full

    client = MlflowClient(isolated_mlflow_uri["tracking_uri"])
    exp = client.get_experiment_by_name(isolated_mlflow_uri["experiment_name"])
    assert exp is not None

    parent_runs = client.search_runs(
        [exp.experiment_id],
        filter_string="tags.multi_seed = 'true'",
        order_by=["start_time DESC"],
    )
    assert len(parent_runs) == 1
    parent = parent_runs[0]
    assert parent.data.params["n_repeats"] == "2"
    logged_seeds = [int(s) for s in parent.data.params["seeds"].split(",")]
    assert len(logged_seeds) == 2
    for s in logged_seeds:
        assert f"Seed: {s}" in captured_full

    assert "agg_test_rmse_mean" in parent.data.metrics
    assert "agg_test_rmse_std" in parent.data.metrics
    assert "agg_cluster_test_silhouette_score_mean" in parent.data.metrics

    child_runs = client.search_runs(
        [exp.experiment_id],
        filter_string=f"tags.mlflow.parentRunId = '{parent.info.run_id}'",
    )
    assert len(child_runs) == 2
    child_seeds = {int(r.data.params["random_state"]) for r in child_runs}
    assert child_seeds == set(logged_seeds)

    local_json = client.download_artifacts(parent.info.run_id, "multi_seed_results.json")
    payload = json.loads(Path(local_json).read_text(encoding="utf-8"))
    assert payload["seeds"] == logged_seeds
    assert len(payload["per_run"]) == 2

    # 2. Clustering-only mode with --repeat-seeds alias and --no-mlflow
    argv_cluster = [
        "src/main.py",
        "--db-path",
        populated_test_db,
        "--mode",
        "clustering-only",
        "--repeat-seeds",
        "2",
        "--n-clusters",
        "3",
        "--skip-rules",
        "--no-mlflow",
    ]
    monkeypatch.setattr(sys, "argv", argv_cluster)
    main_cli.main()
    captured_cluster = capsys.readouterr().out
    assert "Aggregated Baseline Clustering Evaluation (Unsupervised, N=2 Seeds)" in captured_cluster
    assert "Train Sil=" in captured_cluster and "+/-" in captured_cluster
