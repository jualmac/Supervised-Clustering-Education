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
from scipy.optimize import linear_sum_assignment
from scipy.stats import f_oneway
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    confusion_matrix,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
    v_measure_score,
)

# Ensure src/ is importable when executed directly
_SRC_DIR = str(Path(__file__).resolve().parent.parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from models.clustering_emeans import EMeansClustering, make_emeans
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
    include_emeans: bool = True,
) -> Tuple[int, pd.DataFrame]:
    """
    Sweep candidate cluster counts k and select the optimal k maximizing sampled
    Silhouette score while recording Calinski-Harabasz, Davies-Bouldin, Inertia,
    and optional E-Means comparison metrics across k.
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
        rec: Dict[str, float] = {
            "k": int(k),
            "silhouette": sil,
            "calinski_harabasz": ch,
            "davies_bouldin": db,
            "inertia": inertia,
        }

        if include_emeans:
            em_model = make_emeans(n_clusters=k, random_state=random_state)
            em_labels = em_model.fit_predict(X_arr)
            if len(np.unique(em_labels)) >= 2:
                rec["emeans_silhouette"] = float(
                    silhouette_score(
                        X_arr,
                        em_labels,
                        sample_size=sample_n,
                        random_state=random_state,
                    )
                )
                rec["emeans_calinski_harabasz"] = float(calinski_harabasz_score(X_arr, em_labels))
                rec["emeans_davies_bouldin"] = float(davies_bouldin_score(X_arr, em_labels))
            else:
                rec["emeans_silhouette"] = float("nan")
                rec["emeans_calinski_harabasz"] = float("nan")
                rec["emeans_davies_bouldin"] = float("nan")
            rec["emeans_inertia"] = float(getattr(em_model, "inertia_", np.nan))
            rec["emeans_fpc"] = float(getattr(em_model, "fuzzy_partition_coefficient_", np.nan))

        records.append(rec)
        logger.info(
            "K-selection k=%d: KMeans sil=%.4f (DB=%.4f)%s",
            k,
            sil,
            db,
            f" | EMeans sil={rec.get('emeans_silhouette', float('nan')):.4f} (FPC={rec.get('emeans_fpc', float('nan')):.3f})"
            if include_emeans
            else "",
        )

    if not records:
        raise RuntimeError("No valid k values produced >= 2 clusters during select_optimal_k.")

    df_sweep = pd.DataFrame(records)
    best_row = df_sweep.loc[df_sweep["silhouette"].idxmax()]
    best_k = int(best_row["k"])
    logger.info("Selected optimal k=%d (KMeans silhouette=%.4f).", best_k, best_row["silhouette"])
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


def align_and_compare_clusterings(
    labels_km_train: np.ndarray,
    labels_em_train: np.ndarray,
    em_model: EMeansClustering,
    labels_km_test: Optional[np.ndarray] = None,
    X_shap_test: Optional[pd.DataFrame] = None,
    km_train_metrics: Optional[Dict[str, float]] = None,
    em_train_metrics: Optional[Dict[str, float]] = None,
    km_test_metrics: Optional[Dict[str, float]] = None,
    em_test_metrics: Optional[Dict[str, float]] = None,
    log_to_mlflow: bool = True,
) -> Dict[str, Any]:
    """
    Align E-Means cluster IDs to K-Means cluster IDs via Hungarian optimal matching,
    compute cross-partition concordance metrics (ARI, NMI, V-Measure, exact agreement),
    compute head-to-head metric deltas (E-Means - K-Means), and vote for the overall winner.
    """
    n_clusters = int(em_model.n_clusters)
    cluster_ids = list(range(n_clusters))
    cm_raw = confusion_matrix(labels_km_train, labels_em_train, labels=cluster_ids)
    row_ind, col_ind = linear_sum_assignment(-cm_raw)
    perm = col_ind[np.argsort(row_ind)]
    em_model.reorder_clusters(perm)

    aligned_em_train = np.asarray(em_model.labels_, dtype=int)
    aligned_em_test: Optional[np.ndarray] = None
    if X_shap_test is not None and len(X_shap_test) > 0:
        aligned_em_test = np.asarray(
            em_model.predict(np.asarray(X_shap_test, dtype=np.float64)),
            dtype=int,
        )

    h2h_metrics: Dict[str, float] = {
        "h2h_train_ari": float(adjusted_rand_score(labels_km_train, aligned_em_train)),
        "h2h_train_nmi": float(normalized_mutual_info_score(labels_km_train, aligned_em_train)),
        "h2h_train_v_measure": float(v_measure_score(labels_km_train, aligned_em_train)),
        "h2h_train_exact_agreement": float(np.mean(labels_km_train == aligned_em_train)),
    }
    train_cm = confusion_matrix(labels_km_train, aligned_em_train, labels=cluster_ids)

    test_cm: Optional[np.ndarray] = None
    if labels_km_test is not None and aligned_em_test is not None:
        h2h_metrics.update({
            "h2h_test_ari": float(adjusted_rand_score(labels_km_test, aligned_em_test)),
            "h2h_test_nmi": float(normalized_mutual_info_score(labels_km_test, aligned_em_test)),
            "h2h_test_v_measure": float(v_measure_score(labels_km_test, aligned_em_test)),
            "h2h_test_exact_agreement": float(np.mean(labels_km_test == aligned_em_test)),
        })
        test_cm = confusion_matrix(labels_km_test, aligned_em_test, labels=cluster_ids)

    # Deltas (E-Means minus K-Means)
    def _add_deltas(km_m: Optional[Dict[str, float]], em_m: Optional[Dict[str, float]], split: str) -> None:
        if not km_m or not em_m:
            return
        metric_pairs = [
            ("silhouette", "silhouette_score"),
            ("calinski_harabasz", "calinski_harabasz_score"),
            ("davies_bouldin", "davies_bouldin_score"),
            ("target_eta_squared", "target_eta_squared"),
            ("target_spread", "target_cluster_spread"),
        ]
        for short_name, suffix in metric_pairs:
            k_val = km_m.get(f"kmeans_{split}_{suffix}")
            e_val = em_m.get(f"emeans_{split}_{suffix}")
            if k_val is not None and e_val is not None and np.isfinite(k_val) and np.isfinite(e_val):
                h2h_metrics[f"h2h_delta_{split}_{short_name}"] = float(e_val - k_val)

    _add_deltas(km_train_metrics, em_train_metrics, "train")
    _add_deltas(km_test_metrics, em_test_metrics, "test")

    # Determine criterion winners using test metrics when available, falling back to train
    use_test = bool(km_test_metrics and em_test_metrics)
    eval_split = "test" if use_test else "train"
    km_eval = km_test_metrics if use_test else (km_train_metrics or {})
    em_eval = em_test_metrics if use_test else (em_train_metrics or {})

    def _pick(suffix: str, higher_better: bool = True) -> str:
        k_val = km_eval.get(f"kmeans_{eval_split}_{suffix}")
        e_val = em_eval.get(f"emeans_{eval_split}_{suffix}")
        if k_val is None or e_val is None or not (np.isfinite(k_val) and np.isfinite(e_val)):
            return "kmeans"
        if higher_better:
            return "emeans" if e_val > k_val else "kmeans"
        return "emeans" if e_val < k_val else "kmeans"

    winners = {
        "winner_silhouette": _pick("silhouette_score", higher_better=True),
        "winner_calinski_harabasz": _pick("calinski_harabasz_score", higher_better=True),
        "winner_davies_bouldin": _pick("davies_bouldin_score", higher_better=False),
        "winner_target_eta_squared": _pick("target_eta_squared", higher_better=True),
    }

    em_votes = sum(1 for w in winners.values() if w == "emeans")
    km_votes = sum(1 for w in winners.values() if w == "kmeans")
    if em_votes > km_votes:
        overall_winner = "emeans"
    elif km_votes > em_votes:
        overall_winner = "kmeans"
    else:
        overall_winner = winners["winner_silhouette"]
    winners["overall_winner"] = overall_winner

    if log_to_mlflow:
        log_active_metrics(h2h_metrics)

    return {
        "permutation": perm.tolist(),
        "aligned_em_train": aligned_em_train,
        "aligned_em_test": aligned_em_test,
        "metrics": h2h_metrics,
        "winners": winners,
        "eval_split_for_winner": eval_split,
        "train_contingency_matrix": train_cm.tolist(),
        "test_contingency_matrix": test_cm.tolist() if test_cm is not None else None,
    }
