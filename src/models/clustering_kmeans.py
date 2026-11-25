"""
K-Means / MiniBatchKMeans supervised clustering on TreeSHAP feature contributions,
with automatic optimal-k selection, internal & target-coherence evaluation metrics,
and cluster profiling.
"""
########################################################################################################################
#
# LIBRARIES
#
########################################################################################################################
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.stats import f_oneway
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

# Ensure src/ is importable when executed directly
_SRC_DIR = str(Path(__file__).resolve().parent.parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from observability.mlflow_sevice import log_active_metrics
from util.util import configure_logging

logger = configure_logging(__name__)

########################################################################################################################
#
# MODEL FACTORY, K-SELECTION & EVALUATION
#
########################################################################################################################
def make_kmeans(
    n_clusters: int = 4,
    random_state: int = 42,
    batch: Optional[int] = None,
    n_init: int = 10,
) -> Union[KMeans, MiniBatchKMeans]:
    """
    Instantiate KMeans (or MiniBatchKMeans when batch > 0) for clustering SHAP values.
    Note: SHAP matrices must NOT be standardized to unit variance prior to clustering
    so that supervised TreeSHAP importance weighting is preserved.
    """
    if batch is not None and batch > 0:
        return MiniBatchKMeans(
            n_clusters=n_clusters,
            batch_size=batch,
            random_state=random_state,
            n_init=n_init,
        )
    return KMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        n_init=n_init,
    )


def select_optimal_k(
    X_shap: pd.DataFrame,
    k_range: Sequence[int] = tuple(range(3, 8)),
    random_state: int = 42,
    batch: Optional[int] = None,
    silhouette_sample_size: int = 10000,
) -> Tuple[int, pd.DataFrame]:
    """
    Sweep candidate cluster counts k and select the optimal k maximizing sampled
    Silhouette score while recording Calinski-Harabasz, Davies-Bouldin, and Inertia.
    """
    X_arr = np.asarray(X_shap, dtype=np.float64)
    sample_n = min(silhouette_sample_size, len(X_arr))
    records: list[Dict[str, float]] = []

    for k in k_range:
        if k >= len(X_arr):
            continue
        model = make_kmeans(n_clusters=k, random_state=random_state, batch=batch)
        labels = model.fit_predict(X_arr)
        n_unique = len(np.unique(labels))
        if n_unique < 2:
            continue

        sil = float(
            silhouette_score(
                X_arr,
                labels,
                sample_size=sample_n,
                random_state=random_state,
            )
        )
        ch = float(calinski_harabasz_score(X_arr, labels))
        db = float(davies_bouldin_score(X_arr, labels))
        inertia = float(getattr(model, "inertia_", np.nan))
        records.append({
            "k": int(k),
            "silhouette": sil,
            "calinski_harabasz": ch,
            "davies_bouldin": db,
            "inertia": inertia,
        })
        logger.info(
            "K-selection k=%d: silhouette=%.4f | calinski_harabasz=%.1f | davies_bouldin=%.4f | inertia=%.1f",
            k,
            sil,
            ch,
            db,
            inertia,
        )

    if not records:
        raise RuntimeError("No valid k values produced >= 2 clusters during select_optimal_k.")

    df_sweep = pd.DataFrame(records)
    best_row = df_sweep.loc[df_sweep["silhouette"].idxmax()]
    best_k = int(best_row["k"])
    logger.info("Selected optimal k=%d (silhouette=%.4f).", best_k, best_row["silhouette"])
    return best_k, df_sweep


def evaluate_clustering(
    X_shap: pd.DataFrame,
    labels: np.ndarray,
    y_target: Optional[pd.Series] = None,
    inertia: Optional[float] = None,
    prefix: str = "",
    silhouette_sample_size: int = 12000,
    random_state: int = 42,
    log_to_mlflow: bool = True,
) -> Dict[str, float]:
    """
    Compute internal clustering quality metrics (Silhouette, Calinski-Harabasz,
    Davies-Bouldin, Inertia, cluster balance entropy) and Supervised Clustering
    target-coherence metrics (target Eta-squared, ANOVA F-statistic, cluster spread).
    """
    X_arr = np.asarray(X_shap, dtype=np.float64)
    labels_arr = np.asarray(labels, dtype=int).ravel()
    unique_labels, counts = np.unique(labels_arr, return_counts=True)
    n_clusters = len(unique_labels)
    total_n = len(labels_arr)

    shares = counts / total_n if total_n > 0 else np.array([1.0])
    entropy = float(-np.sum(shares * np.log(np.clip(shares, 1e-12, 1.0))))
    norm_entropy = float(entropy / np.log(n_clusters)) if n_clusters > 1 else 0.0

    metrics: Dict[str, float] = {
        f"{prefix}n_clusters": float(n_clusters),
        f"{prefix}min_cluster_share": float(np.min(shares)),
        f"{prefix}max_cluster_share": float(np.max(shares)),
        f"{prefix}normalized_cluster_entropy": norm_entropy,
    }
    if inertia is not None and np.isfinite(inertia):
        metrics[f"{prefix}inertia"] = float(inertia)

    if n_clusters >= 2 and total_n > n_clusters:
        sample_n = min(silhouette_sample_size, total_n)
        metrics[f"{prefix}silhouette_score"] = float(
            silhouette_score(
                X_arr,
                labels_arr,
                sample_size=sample_n,
                random_state=random_state,
            )
        )
        metrics[f"{prefix}calinski_harabasz_score"] = float(calinski_harabasz_score(X_arr, labels_arr))
        metrics[f"{prefix}davies_bouldin_score"] = float(davies_bouldin_score(X_arr, labels_arr))

    if y_target is not None and n_clusters >= 2:
        y_arr = np.asarray(y_target, dtype=np.float64)
        valid_mask = np.isfinite(y_arr)
        y_valid = y_arr[valid_mask]
        lbl_valid = labels_arr[valid_mask]

        grand_mean = float(np.mean(y_valid))
        ss_total = float(np.sum((y_valid - grand_mean) ** 2))
        cluster_groups = [y_valid[lbl_valid == c] for c in unique_labels if np.any(lbl_valid == c)]
        cluster_means = [float(np.mean(g)) for g in cluster_groups]
        ss_between = float(sum(len(g) * (float(np.mean(g)) - grand_mean) ** 2 for g in cluster_groups))

        eta_sq = (ss_between / ss_total) if ss_total > 0 else 0.0
        target_spread = (max(cluster_means) - min(cluster_means)) if cluster_means else 0.0
        f_stat, _ = f_oneway(*cluster_groups) if len(cluster_groups) >= 2 else (0.0, 1.0)

        metrics[f"{prefix}target_eta_squared"] = float(eta_sq)
        metrics[f"{prefix}target_anova_f"] = float(f_stat) if np.isfinite(f_stat) else 0.0
        metrics[f"{prefix}target_cluster_spread"] = float(target_spread)

    if log_to_mlflow:
        log_active_metrics(metrics)

    return metrics


def build_cluster_profiles(
    X_shap: pd.DataFrame,
    X_domain: Optional[pd.DataFrame],
    y_target: Optional[pd.Series],
    labels: np.ndarray,
    top_n_drivers: int = 8,
) -> Dict[str, Any]:
    """
    Build human-readable cluster summary profiles combining target distributions,
    mean SHAP drivers, and domain-unit feature averages.
    """
    labels_arr = np.asarray(labels, dtype=int).ravel()
    total_n = len(labels_arr)
    profiles: Dict[str, Any] = {}

    for cluster_id in sorted(int(c) for c in np.unique(labels_arr)):
        mask = labels_arr == cluster_id
        shap_sub = X_shap.iloc[mask]
        mean_shap = shap_sub.mean(axis=0)
        top_pos = mean_shap.sort_values(ascending=False).head(top_n_drivers)
        top_neg = mean_shap.sort_values(ascending=True).head(top_n_drivers)

        entry: Dict[str, Any] = {
            "cluster_id": cluster_id,
            "size": int(mask.sum()),
            "share": round(float(mask.sum() / total_n), 4) if total_n > 0 else 0.0,
            "top_positive_shap_drivers": {k: round(float(v), 4) for k, v in top_pos.items()},
            "top_negative_shap_drivers": {k: round(float(v), 4) for k, v in top_neg.items()},
        }

        if y_target is not None:
            y_sub = np.asarray(y_target.iloc[mask], dtype=np.float64)
            entry["target_mean"] = round(float(np.nanmean(y_sub)), 4)
            entry["target_std"] = round(float(np.nanstd(y_sub)), 4)
            entry["target_median"] = round(float(np.nanmedian(y_sub)), 4)

        if X_domain is not None:
            dom_sub = X_domain.iloc[mask]
            top_driver_cols = list(
                mean_shap.abs().sort_values(ascending=False).head(top_n_drivers).index
            )
            valid_driver_cols = [c for c in top_driver_cols if c in dom_sub.columns]
            entry["top_driver_domain_means"] = {
                col: round(float(pd.to_numeric(dom_sub[col], errors="coerce").mean()), 4)
                for col in valid_driver_cols
            }

        profiles[f"cluster_{cluster_id}"] = entry

    return profiles
