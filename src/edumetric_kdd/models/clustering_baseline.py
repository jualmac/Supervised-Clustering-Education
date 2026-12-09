"""
Unsupervised K-Means / MiniBatchKMeans baseline clustering directly on encoded
modeling features (without XGBoost regression or TreeSHAP projection), for
ablation comparison against the supervised SHAP clustering pipeline.
"""
########################################################################################################################
#
# LIBRARIES
#
########################################################################################################################
import time
from typing import Any, Dict, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer

from edumetric_kdd.models.clustering_kmeans import (
    evaluate_clustering,
    make_kmeans,
    select_optimal_k,
)
from edumetric_kdd.observability.mlflow_sevice import (
    log_active_dict,
    log_active_figure,
    log_active_metrics,
    log_active_params,
)
from edumetric_kdd.util.util import configure_logging

logger = configure_logging(__name__)

########################################################################################################################
#
# PROFILING & FIGURES
#
########################################################################################################################
def _build_baseline_cluster_profiles(
    X_encoded: pd.DataFrame,
    X_domain: Optional[pd.DataFrame],
    y_target: Optional[pd.Series],
    labels: np.ndarray,
    top_n_features: int = 8,
) -> Dict[str, Any]:
    """Build cluster summary profiles in encoded feature space and domain units."""
    labels_arr = np.asarray(labels, dtype=int).ravel()
    total_n = len(labels_arr)
    profiles: Dict[str, Any] = {}

    for cluster_id in sorted(int(c) for c in np.unique(labels_arr)):
        mask = labels_arr == cluster_id
        enc_mean = X_encoded.iloc[mask].mean(axis=0)
        top_pos = enc_mean.sort_values(ascending=False).head(top_n_features)
        top_neg = enc_mean.sort_values(ascending=True).head(top_n_features)

        entry: Dict[str, Any] = {
            "cluster_id": cluster_id,
            "size": int(mask.sum()),
            "share": round(float(mask.sum() / total_n), 4) if total_n > 0 else 0.0,
            "top_positive_encoded_features": {k: round(float(v), 4) for k, v in top_pos.items()},
            "top_negative_encoded_features": {k: round(float(v), 4) for k, v in top_neg.items()},
        }

        if y_target is not None:
            y_sub = np.asarray(y_target.iloc[mask], dtype=np.float64)
            entry["target_mean"] = round(float(np.nanmean(y_sub)), 4)
            entry["target_std"] = round(float(np.nanstd(y_sub)), 4)
            entry["target_median"] = round(float(np.nanmedian(y_sub)), 4)

        if X_domain is not None:
            dom_sub = X_domain.iloc[mask]
            top_cols = list(enc_mean.abs().sort_values(ascending=False).head(top_n_features).index)
            valid_cols = [c for c in top_cols if c in dom_sub.columns]
            entry["top_feature_domain_means"] = {
                col: round(float(pd.to_numeric(dom_sub[col], errors="coerce").mean()), 4)
                for col in valid_cols
            }

        profiles[f"cluster_{cluster_id}"] = entry

    return profiles


def _log_baseline_clustering_figures(
    k_sweep_df: Optional[pd.DataFrame],
    X_encoded_train: pd.DataFrame,
    labels_train: np.ndarray,
    y_train: Optional[pd.Series],
) -> None:
    """Log k-selection curve, encoded centroid heatmap, and target distribution boxplots."""
    if k_sweep_df is not None and not k_sweep_df.empty:
        fig_k, ax1 = plt.subplots(figsize=(8, 4.5))
        ax1.plot(k_sweep_df["k"], k_sweep_df["silhouette"], marker="o", color="#2b6cb0", label="Silhouette")
        ax1.set_xlabel("Number of Clusters (k)")
        ax1.set_ylabel("Silhouette Score", color="#2b6cb0")
        ax1.tick_params(axis="y", labelcolor="#2b6cb0")
        ax2 = ax1.twinx()
        ax2.plot(k_sweep_df["k"], k_sweep_df["inertia"], marker="s", linestyle="--", color="#dd6b20", label="Inertia")
        ax2.set_ylabel("Inertia (WCSS)", color="#dd6b20")
        ax2.tick_params(axis="y", labelcolor="#dd6b20")
        plt.title("Unsupervised Baseline Clustering k-Selection (Encoded Features)")
        fig_k.tight_layout()
        log_active_figure(fig_k, "clustering_baseline/k_selection_curve.png")
        plt.close(fig_k)

    df_grp = X_encoded_train.copy()
    df_grp["_cluster"] = labels_train
    centroids = df_grp.groupby("_cluster").mean()
    top_cols = centroids.abs().max(axis=0).sort_values(ascending=False).head(15).index.tolist()
    heat_df = centroids[top_cols]

    fig_h, ax_h = plt.subplots(figsize=(12, max(4.0, 0.7 * len(heat_df) + 2.0)))
    im = ax_h.imshow(heat_df.to_numpy(dtype=np.float64), aspect="auto", cmap="RdBu_r")
    ax_h.set_xticks(range(len(top_cols)))
    ax_h.set_xticklabels(top_cols, rotation=45, ha="right", fontsize=8)
    ax_h.set_yticks(range(len(heat_df)))
    ax_h.set_yticklabels([f"Cluster {c}" for c in heat_df.index])
    ax_h.set_title("Mean Encoded Feature Centroids by Cluster (Baseline K-MEANS, Top 15)")
    fig_h.colorbar(im, ax=ax_h, label="Mean Encoded Value")
    fig_h.tight_layout()
    log_active_figure(fig_h, "clustering_baseline/cluster_encoded_centroids_heatmap.png")
    plt.close(fig_h)

    if y_train is not None:
        unique_clusters = sorted(int(c) for c in np.unique(labels_train))
        data_by_cluster = [np.asarray(y_train.iloc[labels_train == c], dtype=np.float64) for c in unique_clusters]
        fig_b, ax_b = plt.subplots(figsize=(8, 5))
        ax_b.boxplot(
            data_by_cluster,
            tick_labels=[f"C{c}\n(n={len(d):,})" for c, d in zip(unique_clusters, data_by_cluster)],
        )
        ax_b.set_ylabel("VL_NOTA_MEDIA (SAEB)")
        ax_b.set_title("Target Score Distribution Across Unsupervised Baseline Clusters")
        ax_b.grid(axis="y", linestyle="--", alpha=0.4)
        fig_b.tight_layout()
        log_active_figure(fig_b, "clustering_baseline/cluster_target_boxplots.png")
        plt.close(fig_b)


########################################################################################################################
#
# BASELINE CLUSTERING PIPELINE
#
########################################################################################################################
def run_baseline_clustering_pipeline(
    preprocessor: ColumnTransformer,
    X_train: pd.DataFrame,
    X_test: Optional[pd.DataFrame] = None,
    y_train: Optional[pd.Series] = None,
    y_test: Optional[pd.Series] = None,
    X_domain_train: Optional[pd.DataFrame] = None,
    X_domain_test: Optional[pd.DataFrame] = None,
    n_clusters: Optional[int] = None,
    k_min: int = 3,
    k_max: int = 7,
    batch: Optional[int] = None,
    random_state: int = 42,
    log_mlflow: bool = True,
) -> Dict[str, Any]:
    """
    Fit the leak-free encoding ColumnTransformer on X_train and run unsupervised
    K-Means (or MiniBatchKMeans) directly on the encoded feature matrix, evaluating
    internal and target-coherence metrics for ablation comparison against SHAP clustering.
    """
    fitted_preprocessor = clone(preprocessor)
    X_enc_train = fitted_preprocessor.fit_transform(X_train)
    if not isinstance(X_enc_train, pd.DataFrame):
        X_enc_train = pd.DataFrame(X_enc_train, index=X_train.index)

    X_enc_test: Optional[pd.DataFrame] = None
    if X_test is not None and len(X_test) > 0:
        X_enc_test = fitted_preprocessor.transform(X_test)
        if not isinstance(X_enc_test, pd.DataFrame):
            X_enc_test = pd.DataFrame(X_enc_test, index=X_test.index)

    k_sweep_df: Optional[pd.DataFrame] = None
    if n_clusters is None:
        best_k, k_sweep_df = select_optimal_k(
            X_shap=X_enc_train,
            k_range=tuple(range(k_min, k_max + 1)),
            random_state=random_state,
            batch=batch,
        )
        chosen_k = best_k
    else:
        chosen_k = int(n_clusters)

    cluster_model = make_kmeans(n_clusters=chosen_k, random_state=random_state, batch=batch)
    t0 = time.perf_counter()
    labels_train = np.asarray(cluster_model.fit_predict(np.asarray(X_enc_train, dtype=np.float64)), dtype=int)
    fit_sec = round(time.perf_counter() - t0, 4)
    inertia = float(getattr(cluster_model, "inertia_", np.nan))

    train_metrics = evaluate_clustering(
        X_shap=X_enc_train,
        labels=labels_train,
        y_target=y_train,
        inertia=inertia,
        prefix="cluster_train_",
        random_state=random_state,
        log_to_mlflow=log_mlflow,
    )
    train_metrics["cluster_fit_sec"] = fit_sec
    if log_mlflow:
        log_active_metrics({"cluster_fit_sec": fit_sec})

    labels_test: Optional[np.ndarray] = None
    test_metrics: Dict[str, float] = {}
    if X_enc_test is not None and len(X_enc_test) > 0:
        labels_test = np.asarray(cluster_model.predict(np.asarray(X_enc_test, dtype=np.float64)), dtype=int)
        test_metrics = evaluate_clustering(
            X_shap=X_enc_test,
            labels=labels_test,
            y_target=y_test,
            inertia=None,
            prefix="cluster_test_",
            random_state=random_state,
            log_to_mlflow=log_mlflow,
        )

    train_profiles = _build_baseline_cluster_profiles(
        X_encoded=X_enc_train,
        X_domain=X_domain_train,
        y_target=y_train,
        labels=labels_train,
    )
    test_profiles = (
        _build_baseline_cluster_profiles(
            X_encoded=X_enc_test,
            X_domain=X_domain_test,
            y_target=y_test,
            labels=labels_test,
        )
        if X_enc_test is not None and labels_test is not None
        else {}
    )

    algorithm_label = "minibatch_kmeans" if (batch is not None and batch > 0) else "kmeans"
    if log_mlflow:
        log_active_params({
            "clustering_mode": "unsupervised_baseline",
            "clustering_algorithm": algorithm_label,
            "clustering_n_clusters": chosen_k,
            "clustering_k_auto_selected": n_clusters is None,
            "clustering_batch_size": batch if batch else "full",
            "clustering_n_encoded_features": int(X_enc_train.shape[1]),
        })
        if k_sweep_df is not None:
            log_active_dict(
                {"sweep": k_sweep_df.to_dict(orient="records")},
                "clustering_baseline/k_selection_sweep.json",
            )
        log_active_dict(
            {"train": train_profiles, "test": test_profiles},
            "clustering_baseline/cluster_profiles.json",
        )
        _log_baseline_clustering_figures(
            k_sweep_df=k_sweep_df,
            X_encoded_train=X_enc_train,
            labels_train=labels_train,
            y_train=y_train,
        )

    logger.info(
        "Unsupervised Baseline Clustering (%s, k=%d, encoded_dims=%d) completed | train_sil=%.4f, train_eta2=%.4f%s",
        algorithm_label,
        chosen_k,
        X_enc_train.shape[1],
        train_metrics.get("cluster_train_silhouette_score", float("nan")),
        train_metrics.get("cluster_train_target_eta_squared", float("nan")),
        f" | test_sil={test_metrics.get('cluster_test_silhouette_score', float('nan')):.4f}, "
        f"test_eta2={test_metrics.get('cluster_test_target_eta_squared', float('nan')):.4f}"
        if test_metrics
        else "",
    )

    return {
        "preprocessor": fitted_preprocessor,
        "model": cluster_model,
        "algorithm": algorithm_label,
        "n_clusters": chosen_k,
        "n_encoded_features": int(X_enc_train.shape[1]),
        "labels_train": labels_train,
        "labels_test": labels_test,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "k_sweep": k_sweep_df,
        "train_profiles": train_profiles,
        "test_profiles": test_profiles,
    }


def format_baseline_summary(
    n_train: int,
    n_test: int,
    selected_cols: list[str],
    dropped_cols: list[str],
    cluster_results: Dict[str, Any],
    rules_results: Optional[Dict[str, Any]] = None,
) -> list[str]:
    """Format concise evaluation summary lines for clustering-only mode."""
    ctm = cluster_results["train_metrics"]
    cte = cluster_results["test_metrics"]
    lines = [
        "--- Baseline Clustering Evaluation (Unsupervised) ---",
        (
            f"Dataset: {n_train + n_test:,} rows (Train={n_train:,}, Test={n_test:,}) | "
            f"Active Features={len(selected_cols)} -> Encoded Dims={cluster_results['n_encoded_features']}"
            + (f" | Deactivated={dropped_cols}" if dropped_cols else "")
        ),
        (
            f"Clustering ({cluster_results['algorithm']}, k={cluster_results['n_clusters']}): "
            f"Train Sil={ctm.get('cluster_train_silhouette_score', float('nan')):.4f}, "
            f"CH={ctm.get('cluster_train_calinski_harabasz_score', float('nan')):.1f}, "
            f"DB={ctm.get('cluster_train_davies_bouldin_score', float('nan')):.4f}, "
            f"Eta2={ctm.get('cluster_train_target_eta_squared', float('nan')):.4f}"
        ),
    ]
    if cte:
        lines.append(
            f"Clustering Test: Sil={cte.get('cluster_test_silhouette_score', float('nan')):.4f}, "
            f"DB={cte.get('cluster_test_davies_bouldin_score', float('nan')):.4f}, "
            f"Eta2={cte.get('cluster_test_target_eta_squared', float('nan')):.4f}, "
            f"Spread={cte.get('cluster_test_target_cluster_spread', float('nan')):.4f}"
        )
    if rules_results is not None:
        rm = rules_results["metrics"]
        lines.append(
            f"SkopeRules: {int(rm['rules_total_count'])} rules across "
            f"{int(rm['rules_clusters_with_rules'])}/{cluster_results['n_clusters']} clusters | "
            f"Train Prec={rm['rules_train_mean_precision']:.3f}, Lift={rm['rules_train_mean_lift']:.2f} | "
            f"Test Prec={rm.get('rules_test_mean_precision', 0.0):.3f}, Lift={rm.get('rules_test_mean_lift', 0.0):.2f}"
        )
    return lines
