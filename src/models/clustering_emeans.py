"""
Entropy-regularized Fuzzy C-Means (E-Means / Miyamoto & Mukaidono) clustering for
Supervised SHAP Cluster Analysis, offering soft cluster membership probabilities
alongside hard assignments and fuzzy partition validity indices.
"""
########################################################################################################################
#
# LIBRARIES
#
########################################################################################################################
import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.cluster import KMeans

# Ensure src/ is importable when executed directly
_SRC_DIR = str(Path(__file__).resolve().parent.parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from util.util import configure_logging

logger = configure_logging(__name__)

########################################################################################################################
#
# E-MEANS CLUSTERING ESTIMATOR
#
########################################################################################################################
class EMeansClustering(BaseEstimator, ClusterMixin):
    """
    Entropy-regularized Fuzzy C-Means (E-Means) clustering algorithm.

    Minimizes:
        J = sum_{i,k} u_{ik} ||x_i - c_k||^2 + (1 / lambda) * sum_{i,k} u_{ik} ln(u_{ik})
    subject to sum_k u_{ik} = 1, u_{ik} >= 0.

    When lambda_scale is used (default), the effective inverse temperature lambda is
    calibrated automatically from the median squared centroid distance so soft
    assignments remain numerically stable in high-dimensional SHAP spaces.
    """

    def __init__(
        self,
        n_clusters: int = 4,
        entropy_reg: float = 1.0,
        max_iter: int = 150,
        tol: float = 1e-4,
        random_state: int = 42,
    ):
        self.n_clusters = n_clusters
        self.entropy_reg = entropy_reg
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def _compute_sq_distances(self, X_arr: np.ndarray, centers: np.ndarray) -> np.ndarray:
        x_norm = np.sum(X_arr ** 2, axis=1, keepdims=True)
        c_norm = np.sum(centers ** 2, axis=1, keepdims=True).T
        sq_dists = x_norm + c_norm - 2.0 * (X_arr @ centers.T)
        return np.maximum(sq_dists, 0.0)

    def _compute_memberships(self, sq_dists: np.ndarray, eff_lambda: float) -> np.ndarray:
        logits = -eff_lambda * sq_dists
        logits -= np.max(logits, axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        denom = np.sum(exp_logits, axis=1, keepdims=True)
        return exp_logits / np.maximum(denom, 1e-12)

    def fit(self, X, y=None):
        X_arr = np.asarray(X, dtype=np.float64)
        km_init = KMeans(
            n_clusters=self.n_clusters,
            n_init=5,
            max_iter=30,
            random_state=self.random_state,
        )
        km_init.fit(X_arr)
        centers = km_init.cluster_centers_.copy()

        init_dists = self._compute_sq_distances(X_arr, centers)
        median_dist = float(np.median(init_dists))
        base_scale = 3.0 / max(median_dist, 1e-8)
        self.effective_lambda_ = float(base_scale * max(self.entropy_reg, 1e-4))

        memberships = self._compute_memberships(init_dists, self.effective_lambda_)
        for _ in range(self.max_iter):
            weights_sum = np.sum(memberships, axis=0, keepdims=True).T
            new_centers = (memberships.T @ X_arr) / np.maximum(weights_sum, 1e-12)
            shift = float(np.linalg.norm(new_centers - centers))
            centers = new_centers

            sq_dists = self._compute_sq_distances(X_arr, centers)
            memberships = self._compute_memberships(sq_dists, self.effective_lambda_)
            if shift < self.tol:
                break

        self.cluster_centers_ = centers
        self.memberships_ = memberships
        self.labels_ = np.argmax(memberships, axis=1)

        final_sq_dists = self._compute_sq_distances(X_arr, centers)
        self.inertia_ = float(np.sum(memberships * final_sq_dists))
        self.fuzzy_partition_coefficient_ = float(np.mean(np.sum(memberships ** 2, axis=1)))
        self.partition_entropy_ = float(
            -np.mean(np.sum(memberships * np.log(np.clip(memberships, 1e-12, 1.0)), axis=1))
        )
        return self

    def predict_proba(self, X) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        sq_dists = self._compute_sq_distances(X_arr, self.cluster_centers_)
        return self._compute_memberships(sq_dists, self.effective_lambda_)

    def predict(self, X) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)

    def fit_predict(self, X, y=None) -> np.ndarray:
        return self.fit(X, y).labels_

    def reorder_clusters(self, perm: np.ndarray) -> "EMeansClustering":
        """
        Permute internal cluster centroids, soft memberships, and hard labels
        according to an index permutation `perm` (e.g., from Hungarian alignment).
        """
        perm_arr = np.asarray(perm, dtype=int)
        self.cluster_centers_ = self.cluster_centers_[perm_arr]
        self.memberships_ = self.memberships_[:, perm_arr]
        self.labels_ = np.argmax(self.memberships_, axis=1)
        return self


def compute_fuzzy_metrics(proba: np.ndarray, prefix: str = "") -> Dict[str, float]:
    """
    Compute fuzzy partition validity metrics (FPC, Partition Entropy, and mean
    maximum cluster membership probability) from a soft assignment matrix.
    """
    proba_arr = np.asarray(proba, dtype=np.float64)
    fpc = float(np.mean(np.sum(proba_arr ** 2, axis=1)))
    pe = float(-np.mean(np.sum(proba_arr * np.log(np.clip(proba_arr, 1e-12, 1.0)), axis=1)))
    mean_max = float(np.mean(np.max(proba_arr, axis=1)))
    return {
        f"{prefix}fpc": fpc,
        f"{prefix}partition_entropy": pe,
        f"{prefix}mean_max_membership": mean_max,
    }


def make_emeans(
    n_clusters: int = 4,
    entropy_reg: float = 1.0,
    max_iter: int = 150,
    tol: float = 1e-4,
    random_state: int = 42,
) -> EMeansClustering:
    """Instantiate an EMeansClustering estimator."""
    return EMeansClustering(
        n_clusters=n_clusters,
        entropy_reg=entropy_reg,
        max_iter=max_iter,
        tol=tol,
        random_state=random_state,
    )
