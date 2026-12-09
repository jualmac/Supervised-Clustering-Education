"""
Configurable post-clustering visualization pipeline for EduMetric-KDD.
Generates 2D PCA projections and cluster profile summaries
(SHAP heatmaps/profile bars or baseline centroid heatmaps), saving locally and
logging artifacts, metrics, and metadata to MLflow.
"""
########################################################################################################################
#
# LIBRARIES
#
########################################################################################################################
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from edumetric_kdd.observability.mlflow_sevice import (
    log_active_dict,
    log_active_figure,
    log_active_metrics,
    log_active_params,
)
from edumetric_kdd.util.util import configure_logging
from edumetric_kdd.visualization.cluster_plots import (
    fit_transform_pca_2d,
    plot_2d_cluster_projection,
    plot_baseline_centroids_heatmap,
    plot_shap_cluster_heatmap,
    plot_shap_cluster_profile_bars,
)

logger = configure_logging(__name__)

########################################################################################################################
#
# CONFIGURATION
#
########################################################################################################################
@dataclass
class ClusterVisualizationConfig:
    """Configuration for post-clustering 2D PCA projection and summary figures."""

    enabled: bool = True
    top_n_features: int = 15
    max_plot_points: int = 10000
    output_dir: Optional[Path] = None
    artifact_prefix: str = "clustering"
    include_profile_bars: bool = True
    dpi: int = 150


########################################################################################################################
#
# PIPELINE HELPERS & ORCHESTRATOR
#
########################################################################################################################
def _save_and_log_figure(
    fig: plt.Figure,
    filename: str,
    artifact_prefix: str,
    output_dir: Optional[Path],
    dpi: int,
    log_mlflow: bool,
    artifacts: List[str],
    saved_files: List[str],
) -> None:
    """Save figure locally (if configured), log to MLflow (if active), and always close figure."""
    artifact_rel = f"{artifact_prefix}/{filename}" if artifact_prefix else filename
    try:
        if output_dir is not None:
            target_dir = Path(output_dir) / artifact_prefix if artifact_prefix else Path(output_dir)
            target_dir.mkdir(parents=True, exist_ok=True)
            local_path = target_dir / filename
            fig.savefig(local_path, dpi=dpi, bbox_inches="tight")
            saved_files.append(str(local_path))

        if log_mlflow:
            log_active_figure(fig, artifact_rel)
        artifacts.append(artifact_rel)
    finally:
        plt.close(fig)


def run_cluster_visualization_pipeline(
    X_train: pd.DataFrame,
    labels_train: np.ndarray,
    X_test: Optional[pd.DataFrame] = None,
    labels_test: Optional[np.ndarray] = None,
    y_train: Optional[pd.Series] = None,
    y_test: Optional[pd.Series] = None,
    centroids: Optional[np.ndarray] = None,
    mode: str = "supervised_shap",
    config: Optional[ClusterVisualizationConfig] = None,
    random_state: int = 42,
    log_mlflow: bool = True,
) -> Dict[str, Any]:
    """
    Execute post-clustering 2D projection and profile visualization strictly on
    already-clustered data without modifying upstream models or labels.
    """
    cfg = config or ClusterVisualizationConfig()
    if not cfg.enabled:
        return {
            "enabled": False,
            "mode": mode,
            "artifacts": [],
            "saved_files": [],
            "metrics": {},
            "projections": {},
            "metadata": {},
        }

    if mode not in {"supervised_shap", "unsupervised_baseline"}:
        raise ValueError(
            f"Invalid visualization mode '{mode}'. Expected 'supervised_shap' or 'unsupervised_baseline'."
        )

    space_label = "SHAP Space" if mode == "supervised_shap" else "Encoded Feature Space"
    prefix = cfg.artifact_prefix.strip("/")
    output_dir_path = Path(cfg.output_dir) if cfg.output_dir is not None else None

    artifacts: List[str] = []
    saved_files: List[str] = []

    labels_tr_arr = np.asarray(labels_train, dtype=int).ravel()
    labels_te_arr = np.asarray(labels_test, dtype=int).ravel() if labels_test is not None else None

    pca_res = fit_transform_pca_2d(
        X_train=X_train,
        X_test=X_test,
        centroids=centroids,
        feature_names=list(X_train.columns) if isinstance(X_train, pd.DataFrame) else None,
        random_state=random_state,
    )
    var_ratio = pca_res["explained_variance_ratio"]
    metrics: Dict[str, float] = {
        "viz_pca_pc1_explained_variance": float(var_ratio[0]),
        "viz_pca_pc2_explained_variance": float(var_ratio[1]),
        "viz_pca_total_explained_variance": float(pca_res["total_explained_variance_ratio"]),
    }

    fig_pca = plot_2d_cluster_projection(
        coords_train=pca_res["coords_train"],
        labels_train=labels_tr_arr,
        coords_test=pca_res["coords_test"],
        labels_test=labels_te_arr,
        coords_centroids=pca_res["coords_centroids"],
        y_train=y_train,
        y_test=y_test,
        method="pca",
        explained_variance_ratio=var_ratio,
        space_label=space_label,
        max_plot_points=cfg.max_plot_points,
        random_state=random_state,
    )
    _save_and_log_figure(
        fig=fig_pca,
        filename="pca_2d_clusters.png",
        artifact_prefix=prefix,
        output_dir=output_dir_path,
        dpi=cfg.dpi,
        log_mlflow=log_mlflow,
        artifacts=artifacts,
        saved_files=saved_files,
    )

    pca_meta: Dict[str, Any] = {
        "explained_variance_ratio": [round(float(v), 6) for v in var_ratio],
        "total_explained_variance_ratio": round(float(pca_res["total_explained_variance_ratio"]), 6),
        "top_loadings": pca_res["top_loadings"],
    }
    if pca_res["coords_centroids"] is not None:
        pca_meta["projected_centroids"] = [
            [round(float(x), 6), round(float(y), 6)]
            for x, y in pca_res["coords_centroids"]
        ]

    metadata: Dict[str, Any] = {
        "mode": mode,
        "method": "pca",
        "space_label": space_label,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)) if X_test is not None else 0,
        "n_features": int(X_train.shape[1]),
        "n_clusters": int(len(np.unique(labels_tr_arr))),
        "max_plot_points": int(cfg.max_plot_points),
        "top_n_features": int(cfg.top_n_features),
        "leak_free_projection": True,
        "pca": pca_meta,
    }

    if mode == "supervised_shap":
        fig_heat = plot_shap_cluster_heatmap(
            X_shap=X_train,
            labels=labels_tr_arr,
            y_target=y_train,
            top_n_features=cfg.top_n_features,
        )
        _save_and_log_figure(
            fig=fig_heat,
            filename="cluster_shap_drivers_heatmap.png",
            artifact_prefix=prefix,
            output_dir=output_dir_path,
            dpi=cfg.dpi,
            log_mlflow=log_mlflow,
            artifacts=artifacts,
            saved_files=saved_files,
        )

        if cfg.include_profile_bars:
            fig_bars = plot_shap_cluster_profile_bars(
                X_shap=X_train,
                labels=labels_tr_arr,
                y_target=y_train,
            )
            _save_and_log_figure(
                fig=fig_bars,
                filename="cluster_shap_profile_bars.png",
                artifact_prefix=prefix,
                output_dir=output_dir_path,
                dpi=cfg.dpi,
                log_mlflow=log_mlflow,
                artifacts=artifacts,
                saved_files=saved_files,
            )
    else:
        fig_base_heat = plot_baseline_centroids_heatmap(
            X_encoded=X_train,
            labels=labels_tr_arr,
            y_target=y_train,
            top_n_features=cfg.top_n_features,
        )
        _save_and_log_figure(
            fig=fig_base_heat,
            filename="cluster_encoded_centroids_heatmap.png",
            artifact_prefix=prefix,
            output_dir=output_dir_path,
            dpi=cfg.dpi,
            log_mlflow=log_mlflow,
            artifacts=artifacts,
            saved_files=saved_files,
        )

    metadata_rel = f"{prefix}/cluster_visualization_metadata.json" if prefix else "cluster_visualization_metadata.json"
    metadata["artifacts"] = list(artifacts) + [metadata_rel]

    if output_dir_path is not None:
        meta_dir = output_dir_path / prefix if prefix else output_dir_path
        meta_dir.mkdir(parents=True, exist_ok=True)
        meta_path = meta_dir / "cluster_visualization_metadata.json"
        meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        saved_files.append(str(meta_path))

    if log_mlflow:
        log_active_params({
            "viz_enabled": True,
            "viz_method": "pca",
            "viz_top_n_features": cfg.top_n_features,
            "viz_max_plot_points": cfg.max_plot_points,
        })
        if metrics:
            log_active_metrics(metrics)
        log_active_dict(metadata, metadata_rel)

    logger.info(
        "Cluster visualization (%s, pca) completed | figures=%d",
        mode,
        len(artifacts),
    )

    return {
        "enabled": True,
        "mode": mode,
        "artifacts": artifacts,
        "saved_files": saved_files,
        "metrics": metrics,
        "projections": {"pca": pca_res},
        "metadata": metadata,
    }
