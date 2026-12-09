"""
Tests for post-clustering 2D PCA projection, SHAP/baseline cluster profile summaries,
leak-free behavior, non-invasiveness, and MLflow/CLI integration.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd

import edumetric_kdd.main as main_cli
from edumetric_kdd.models.clustering_kmeans import make_kmeans
from edumetric_kdd.pipelines.pipeline_training import run_clustering_pipeline
from edumetric_kdd.pipelines.pipeline_visualization import (
    ClusterVisualizationConfig,
    run_cluster_visualization_pipeline,
)
from edumetric_kdd.visualization.cluster_plots import (
    _stratified_subsample_indices,
    fit_transform_pca_2d,
    plot_2d_cluster_projection,
    plot_baseline_centroids_heatmap,
    plot_shap_cluster_heatmap,
    plot_shap_cluster_profile_bars,
)


def _make_clustered_shap_data(n_train: int = 180, n_test: int = 60, n_features: int = 12, seed: int = 42):
    rng = np.random.default_rng(seed)
    cols = [f"FEAT_{i}" for i in range(n_features)]
    centers = np.zeros((3, n_features), dtype=np.float64)
    centers[0, :3] = [0.6, 0.4, -0.2]
    centers[1, :3] = [-0.5, -0.3, 0.3]
    centers[2, :3] = [0.05, -0.6, -0.4]

    lbl_tr = rng.choice([0, 1, 2], size=n_train, p=[0.5, 0.35, 0.15])
    lbl_te = rng.choice([0, 1, 2], size=n_test, p=[0.5, 0.35, 0.15])

    X_tr = pd.DataFrame(centers[lbl_tr] + rng.normal(0, 0.12, size=(n_train, n_features)), columns=cols)
    X_te = pd.DataFrame(centers[lbl_te] + rng.normal(0, 0.12, size=(n_test, n_features)), columns=cols)

    y_tr = pd.Series(5.0 + X_tr.sum(axis=1) + rng.normal(0, 0.05, size=n_train), name="VL_NOTA_MEDIA")
    y_te = pd.Series(5.0 + X_te.sum(axis=1) + rng.normal(0, 0.05, size=n_test), name="VL_NOTA_MEDIA")

    km = make_kmeans(n_clusters=3, random_state=seed)
    labels_tr = km.fit_predict(X_tr.to_numpy(dtype=np.float64))
    labels_te = km.predict(X_te.to_numpy(dtype=np.float64))
    return X_tr, X_te, y_tr, y_te, km.cluster_centers_, labels_tr, labels_te


def _list_all_artifacts(client: MlflowClient, run_id: str, path: str = "") -> list[str]:
    found: list[str] = []
    for item in client.list_artifacts(run_id, path):
        if item.is_dir:
            found.extend(_list_all_artifacts(client, run_id, item.path))
        else:
            found.append(item.path)
    return found


def test_pca_projection_is_strictly_leak_free() -> None:
    """Verify PCA fits solely on X_train regardless of X_test presence or extreme scale."""
    X_tr, X_te, _, _, centroids, _, _ = _make_clustered_shap_data()

    res_none = fit_transform_pca_2d(X_tr, X_test=None, centroids=centroids, random_state=42)
    res_norm = fit_transform_pca_2d(X_tr, X_test=X_te, centroids=centroids, random_state=42)
    res_extreme = fit_transform_pca_2d(X_tr, X_test=X_te * 1000.0 + 500.0, centroids=centroids, random_state=42)

    np.testing.assert_allclose(res_none["projector"].components_, res_norm["projector"].components_, atol=1e-12)
    np.testing.assert_allclose(res_none["projector"].components_, res_extreme["projector"].components_, atol=1e-12)
    np.testing.assert_allclose(res_none["projector"].mean_, res_extreme["projector"].mean_, atol=1e-12)
    np.testing.assert_allclose(res_none["coords_train"], res_extreme["coords_train"], atol=1e-12)
    np.testing.assert_allclose(res_none["explained_variance_ratio"], res_extreme["explained_variance_ratio"], atol=1e-12)

    expected_centroids_2d = res_norm["projector"].transform(centroids)
    np.testing.assert_allclose(res_norm["coords_centroids"], expected_centroids_2d, atol=1e-12)
    assert res_norm["coords_test"].shape == (len(X_te), 2)


def test_visualization_does_not_mutate_clustering_or_inputs(tmp_path: Path) -> None:
    """Verify post-clustering visualization leaves labels, centroids, metrics, and inputs untouched."""
    X_tr, X_te, y_tr, y_te, _, _, _ = _make_clustered_shap_data()
    X_tr_orig = X_tr.copy(deep=True)
    X_te_orig = X_te.copy(deep=True)

    cl_res = run_clustering_pipeline(
        X_shap_train=X_tr,
        X_shap_test=X_te,
        y_train=y_tr,
        y_test=y_te,
        n_clusters=3,
        random_state=42,
        log_mlflow=False,
    )
    labels_tr_before = cl_res["labels_train"].copy()
    labels_te_before = cl_res["labels_test"].copy()
    centers_before = cl_res["model"].cluster_centers_.copy()
    metrics_before = dict(cl_res["train_metrics"])

    cfg = ClusterVisualizationConfig(
        enabled=True,
        output_dir=tmp_path,
        artifact_prefix="clustering",
    )
    viz_res = run_cluster_visualization_pipeline(
        X_train=X_tr,
        labels_train=cl_res["labels_train"],
        X_test=X_te,
        labels_test=cl_res["labels_test"],
        y_train=y_tr,
        y_test=y_te,
        centroids=cl_res["model"].cluster_centers_,
        mode="supervised_shap",
        config=cfg,
        random_state=42,
        log_mlflow=False,
    )

    assert viz_res["enabled"] is True
    assert np.array_equal(cl_res["labels_train"], labels_tr_before)
    assert np.array_equal(cl_res["labels_test"], labels_te_before)
    np.testing.assert_array_equal(cl_res["model"].cluster_centers_, centers_before)
    assert cl_res["train_metrics"] == metrics_before
    pd.testing.assert_frame_equal(X_tr, X_tr_orig)
    pd.testing.assert_frame_equal(X_te, X_te_orig)


def test_stratified_subsampling_preserves_minority_clusters_and_determinism() -> None:
    """Verify stratified subsampling caps points, retains small clusters, and is deterministic."""
    labels = np.array([0] * 900 + [1] * 85 + [2] * 15)
    idx_a = _stratified_subsample_indices(labels, max_points=200, random_state=42)
    idx_b = _stratified_subsample_indices(labels, max_points=200, random_state=42)

    assert np.array_equal(idx_a, idx_b)
    assert len(idx_a) == 200
    sampled_labels = labels[idx_a]
    assert np.sum(sampled_labels == 2) == 15  # Full minority cluster retained
    assert np.sum(sampled_labels == 1) >= 20
    assert np.sum(sampled_labels == 0) > 0

    full_idx = _stratified_subsample_indices(labels, max_points=5000, random_state=42)
    assert np.array_equal(full_idx, np.arange(len(labels)))


def test_shap_and_baseline_plots_handle_edge_cases() -> None:
    """Verify plotting functions handle zero matrices, single features, missing targets, and top_n > n_features."""
    X_tr, _, y_tr, _, centroids, labels_tr, _ = _make_clustered_shap_data(n_train=60, n_test=20, n_features=5)

    # Normal SHAP heatmap & profile bars
    fig_h = plot_shap_cluster_heatmap(X_tr, labels_tr, y_target=y_tr, top_n_features=20)
    cbar_clim = fig_h.axes[1].get_ylim()
    assert np.isclose(abs(cbar_clim[0]), abs(cbar_clim[1]))
    plt.close(fig_h)

    fig_b = plot_shap_cluster_profile_bars(X_tr, labels_tr, y_target=None)
    plt.close(fig_b)

    # All-zero SHAP matrix edge case
    X_zero = pd.DataFrame(np.zeros((30, 3)), columns=["A", "B", "C"])
    lbl_zero = np.array([0] * 10 + [1] * 10 + [2] * 10)
    fig_z = plot_shap_cluster_heatmap(X_zero, lbl_zero, y_target=None, top_n_features=10)
    plt.close(fig_z)
    fig_zb = plot_shap_cluster_profile_bars(X_zero, lbl_zero, y_target=None)
    plt.close(fig_zb)

    # Single-feature PCA & projection with X_test=None
    X_single = X_tr[["FEAT_0"]]
    pca_single = fit_transform_pca_2d(X_single, X_test=None, centroids=centroids[:, :1], random_state=42)
    assert pca_single["coords_train"].shape == (len(X_single), 2)
    assert pca_single["explained_variance_ratio"][1] == 0.0
    fig_p = plot_2d_cluster_projection(
        coords_train=pca_single["coords_train"],
        labels_train=labels_tr,
        coords_centroids=pca_single["coords_centroids"],
        y_train=y_tr,
        method="pca",
        explained_variance_ratio=pca_single["explained_variance_ratio"],
    )
    assert len(fig_p.axes) == 1
    plt.close(fig_p)

    # Baseline heatmap
    fig_base = plot_baseline_centroids_heatmap(X_tr, labels_tr, y_target=y_tr, top_n_features=4)
    plt.close(fig_base)


def test_visualization_pipeline_logs_local_and_mlflow(
    isolated_mlflow_uri: dict,
    tmp_path: Path,
) -> None:
    """Verify pipeline writes PNGs/JSON locally and logs artifacts + PCA metrics to MLflow."""
    X_tr, X_te, y_tr, y_te, centroids, labels_tr, labels_te = _make_clustered_shap_data()

    mlflow.set_tracking_uri(isolated_mlflow_uri["tracking_uri"])
    mlflow.set_experiment(isolated_mlflow_uri["experiment_name"])

    for mode, prefix, expected_files in [
        (
            "supervised_shap",
            "clustering",
            [
                "pca_2d_clusters.png",
                "cluster_shap_drivers_heatmap.png",
                "cluster_shap_profile_bars.png",
                "cluster_visualization_metadata.json",
            ],
        ),
        (
            "unsupervised_baseline",
            "clustering_baseline",
            [
                "pca_2d_clusters.png",
                "cluster_encoded_centroids_heatmap.png",
                "cluster_visualization_metadata.json",
            ],
        ),
    ]:
        out_dir = tmp_path / mode
        cfg = ClusterVisualizationConfig(
            enabled=True,
            top_n_features=8,
            max_plot_points=100,
            output_dir=out_dir,
            artifact_prefix=prefix,
        )
        with mlflow.start_run(run_name=f"viz_{mode}") as run:
            res = run_cluster_visualization_pipeline(
                X_train=X_tr,
                labels_train=labels_tr,
                X_test=X_te,
                labels_test=labels_te,
                y_train=y_tr,
                y_test=y_te,
                centroids=centroids,
                mode=mode,
                config=cfg,
                random_state=42,
                log_mlflow=True,
            )
            run_id = run.info.run_id

        for fname in expected_files:
            assert (out_dir / prefix / fname).is_file()

        meta = json.loads((out_dir / prefix / "cluster_visualization_metadata.json").read_text(encoding="utf-8"))
        assert meta["mode"] == mode
        assert meta["method"] == "pca"
        assert meta["leak_free_projection"] is True
        assert len(meta["pca"]["explained_variance_ratio"]) == 2
        assert "viz_pca_total_explained_variance" in res["metrics"]

        client = MlflowClient(isolated_mlflow_uri["tracking_uri"])
        logged_run = client.get_run(run_id)
        assert "viz_pca_pc1_explained_variance" in logged_run.data.metrics
        assert "viz_pca_pc2_explained_variance" in logged_run.data.metrics
        assert "viz_pca_total_explained_variance" in logged_run.data.metrics

        artifacts = _list_all_artifacts(client, run_id)
        for fname in expected_files:
            assert f"{prefix}/{fname}" in artifacts


def test_cli_clustering_only_and_skip_viz_flags(
    populated_test_db: str,
    isolated_mlflow_uri: dict,
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Verify CLI integration in clustering-only mode with --viz-output-dir and --skip-viz."""
    viz_out = tmp_path / "cli_viz"
    argv_viz = [
        "src/main.py",
        "--db-path",
        populated_test_db,
        "--mode",
        "clustering-only",
        "--n-clusters",
        "3",
        "--skip-rules",
        "--experiment-name",
        isolated_mlflow_uri["experiment_name"],
        "--mlflow-tracking-uri",
        isolated_mlflow_uri["tracking_uri"],
        "--viz-output-dir",
        str(viz_out),
        "--viz-top-features",
        "10",
        "--viz-max-points",
        "100",
    ]
    monkeypatch.setattr(sys, "argv", argv_viz)
    main_cli.main()

    for fname in [
        "pca_2d_clusters.png",
        "cluster_encoded_centroids_heatmap.png",
        "cluster_visualization_metadata.json",
    ]:
        assert (viz_out / "clustering_baseline" / fname).is_file()

    client = MlflowClient(isolated_mlflow_uri["tracking_uri"])
    exp = client.get_experiment_by_name(isolated_mlflow_uri["experiment_name"])
    assert exp is not None
    runs = client.search_runs([exp.experiment_id], order_by=["start_time DESC"], max_results=1)
    assert len(runs) == 1
    run_viz = runs[0]
    artifacts_viz = _list_all_artifacts(client, run_viz.info.run_id)
    assert "clustering_baseline/pca_2d_clusters.png" in artifacts_viz
    assert "clustering_baseline/cluster_encoded_centroids_heatmap.png" in artifacts_viz
    assert "clustering_baseline/cluster_visualization_metadata.json" in artifacts_viz
    assert "viz_pca_total_explained_variance" in run_viz.data.metrics

    # Verify --skip-viz omits visualization artifacts
    argv_skip = [
        "src/main.py",
        "--db-path",
        populated_test_db,
        "--mode",
        "clustering-only",
        "--n-clusters",
        "3",
        "--skip-rules",
        "--skip-viz",
        "--experiment-name",
        isolated_mlflow_uri["experiment_name"],
        "--mlflow-tracking-uri",
        isolated_mlflow_uri["tracking_uri"],
    ]
    monkeypatch.setattr(sys, "argv", argv_skip)
    main_cli.main()

    runs_after = client.search_runs([exp.experiment_id], order_by=["start_time DESC"], max_results=1)
    run_skip = runs_after[0]
    artifacts_skip = _list_all_artifacts(client, run_skip.info.run_id)
    assert "clustering_baseline/pca_2d_clusters.png" not in artifacts_skip
    assert "clustering_baseline/cluster_visualization_metadata.json" not in artifacts_skip
