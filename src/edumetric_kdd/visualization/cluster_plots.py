"""
Post-clustering PCA dimensionality reduction and diagnostic visualization utilities
for EduMetric-KDD (Supervised SHAP K-Means and Unsupervised Baseline K-Means).

The 2D PCA projection is fitted strictly on training matrices and applied
out-of-sample to test matrices and cluster centroids without altering
upstream regression, SHAP, or clustering outputs.
"""
########################################################################################################################
#
# LIBRARIES
#
########################################################################################################################
from typing import Any, Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA

from edumetric_kdd.util.util import configure_logging

logger = configure_logging(__name__)

# Okabe-Ito colorblind-safe palette (extended with tab10 if k > 8)
_OKABE_ITO_PALETTE: List[str] = [
    "#0072B2",  # Blue
    "#D55E00",  # Vermilion
    "#009E73",  # Bluish green
    "#CC79A7",  # Reddish purple
    "#E69F00",  # Orange
    "#56B4E9",  # Sky blue
    "#F0E442",  # Yellow
    "#332288",  # Indigo
]


########################################################################################################################
#
# INTERNAL HELPERS
#
########################################################################################################################
def _to_clean_float_array(data: Any) -> np.ndarray:
    """Convert a DataFrame or array-like into a finite float64 2D numpy array without mutating inputs."""
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def _extract_feature_names(data: Any, feature_names: Optional[Sequence[str]], n_cols: int) -> List[str]:
    if feature_names is not None:
        return [str(c) for c in feature_names]
    if isinstance(data, pd.DataFrame):
        return [str(c) for c in data.columns]
    return [f"feature_{i}" for i in range(n_cols)]


def _build_cluster_color_map(cluster_ids: Sequence[int]) -> Dict[int, Any]:
    """Build a deterministic, colorblind-safe mapping from cluster ID to color."""
    sorted_ids = sorted(int(c) for c in set(cluster_ids))
    extra_colors = [plt.get_cmap("tab10")(i % 10) for i in range(max(0, len(sorted_ids) - len(_OKABE_ITO_PALETTE)))]
    palette = list(_OKABE_ITO_PALETTE) + extra_colors
    return {cid: palette[idx % len(palette)] for idx, cid in enumerate(sorted_ids)}


def _stratified_subsample_indices(
    labels: np.ndarray,
    max_points: int,
    random_state: int = 42,
) -> np.ndarray:
    """
    Deterministically subsample indices across clusters so total count <= max_points
    while guaranteeing representation for minority clusters.
    """
    labels_arr = np.asarray(labels, dtype=int).ravel()
    total_n = len(labels_arr)
    if max_points <= 0 or total_n <= max_points:
        return np.arange(total_n, dtype=int)

    rng = np.random.default_rng(random_state)
    unique_ids = sorted(int(c) for c in np.unique(labels_arr))
    n_clusters = len(unique_ids)
    if n_clusters == 0:
        return np.array([], dtype=int)

    cluster_indices = {cid: np.where(labels_arr == cid)[0] for cid in unique_ids}
    cluster_sizes = {cid: len(idxs) for cid, idxs in cluster_indices.items()}

    floor_per_cluster = max(1, min(50, max_points // max(1, 4 * n_clusters)))
    if floor_per_cluster * n_clusters > max_points:
        floor_per_cluster = max(1, max_points // n_clusters)

    alloc: Dict[int, int] = {}
    for cid in unique_ids:
        alloc[cid] = min(cluster_sizes[cid], floor_per_cluster)

    remaining_budget = max_points - sum(alloc.values())
    if remaining_budget > 0:
        remaining_caps = {cid: cluster_sizes[cid] - alloc[cid] for cid in unique_ids}
        total_remaining_cap = sum(remaining_caps.values())
        if total_remaining_cap > 0:
            raw_extras = {
                cid: (remaining_caps[cid] / total_remaining_cap) * remaining_budget
                for cid in unique_ids
            }
            int_extras = {cid: min(remaining_caps[cid], int(np.floor(raw_extras[cid]))) for cid in unique_ids}
            for cid in unique_ids:
                alloc[cid] += int_extras[cid]

            leftover = max_points - sum(alloc.values())
            if leftover > 0:
                remainders = sorted(
                    unique_ids,
                    key=lambda cid: (raw_extras[cid] - int_extras[cid], remaining_caps[cid] - int_extras[cid]),
                    reverse=True,
                )
                for cid in remainders:
                    if leftover <= 0:
                        break
                    if alloc[cid] < cluster_sizes[cid]:
                        alloc[cid] += 1
                        leftover -= 1

    sampled_parts: List[np.ndarray] = []
    for cid in unique_ids:
        k_take = alloc[cid]
        idxs = cluster_indices[cid]
        if k_take >= len(idxs):
            sampled_parts.append(idxs)
        elif k_take > 0:
            chosen = rng.choice(idxs, size=k_take, replace=False)
            sampled_parts.append(np.sort(chosen))

    if not sampled_parts:
        return np.array([], dtype=int)
    return np.sort(np.concatenate(sampled_parts))


def _draw_confidence_ellipse(
    ax: plt.Axes,
    points_2d: np.ndarray,
    color: Any,
    n_std: float = 1.5,
) -> None:
    """Draw an n-sigma covariance ellipse when the cluster has sufficient non-degenerate spread."""
    if len(points_2d) < 3:
        return
    finite_mask = np.all(np.isfinite(points_2d), axis=1)
    pts = points_2d[finite_mask]
    if len(pts) < 3:
        return

    cov = np.cov(pts, rowvar=False)
    if cov.shape != (2, 2) or not np.all(np.isfinite(cov)):
        return

    eigvals, eigvecs = np.linalg.eigh(cov)
    if np.any(eigvals <= 1e-12):
        return

    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    width, height = 2.0 * n_std * np.sqrt(eigvals)
    angle = float(np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0])))
    mean_xy = np.mean(pts, axis=0)

    fill_patch = Ellipse(
        xy=mean_xy,
        width=width,
        height=height,
        angle=angle,
        facecolor=color,
        edgecolor="none",
        alpha=0.06,
        zorder=2,
    )
    edge_patch = Ellipse(
        xy=mean_xy,
        width=width,
        height=height,
        angle=angle,
        facecolor="none",
        edgecolor=color,
        linestyle="--",
        linewidth=1.1,
        alpha=0.65,
        zorder=3,
    )
    ax.add_patch(fill_patch)
    ax.add_patch(edge_patch)


def _format_cluster_stats_rows(
    labels: np.ndarray,
    y_target: Optional[pd.Series] = None,
    order_by_target: bool = True,
) -> List[Dict[str, Any]]:
    """Compute cluster counts, shares, and optional target means with consistent sorting."""
    labels_arr = np.asarray(labels, dtype=int).ravel()
    total_n = len(labels_arr)
    y_arr = np.asarray(y_target, dtype=np.float64) if y_target is not None else None

    rows: List[Dict[str, Any]] = []
    for cid in sorted(int(c) for c in np.unique(labels_arr)):
        mask = labels_arr == cid
        count = int(mask.sum())
        share_pct = (100.0 * count / total_n) if total_n > 0 else 0.0
        mean_y: Optional[float] = None
        if y_arr is not None and count > 0:
            y_sub = y_arr[mask]
            finite = y_sub[np.isfinite(y_sub)]
            if len(finite) > 0:
                mean_y = float(np.mean(finite))
        rows.append(
            {
                "cluster_id": cid,
                "count": count,
                "share_pct": share_pct,
                "mean_y": mean_y,
            }
        )

    if order_by_target and y_arr is not None:
        rows.sort(
            key=lambda r: (r["mean_y"] is not None, r["mean_y"] if r["mean_y"] is not None else float("-inf")),
            reverse=True,
        )
    return rows


def _plot_diverging_centroid_heatmap(
    centroid_df: pd.DataFrame,
    labels: np.ndarray,
    y_target: Optional[pd.Series],
    top_n_features: int,
    title: str,
    cbar_label: str,
) -> plt.Figure:
    """Shared diverging zero-centered heatmap renderer for SHAP and encoded centroids."""
    stats_rows = _format_cluster_stats_rows(labels, y_target=y_target, order_by_target=True)
    ordered_cids = [r["cluster_id"] for r in stats_rows if r["cluster_id"] in centroid_df.index]
    centroid_ordered = centroid_df.loc[ordered_cids]

    n_select = max(1, min(int(top_n_features), centroid_ordered.shape[1]))
    top_cols = centroid_ordered.abs().max(axis=0).sort_values(ascending=False).head(n_select).index.tolist()
    heat_df = centroid_ordered[top_cols]

    y_tick_labels: List[str] = []
    stats_by_cid = {r["cluster_id"]: r for r in stats_rows}
    for cid in heat_df.index:
        st = stats_by_cid[int(cid)]
        if st["mean_y"] is not None:
            y_tick_labels.append(
                f"Cluster {cid}\n(n={st['count']:,} | {st['share_pct']:.1f}% | mean={st['mean_y']:.2f})"
            )
        else:
            y_tick_labels.append(f"Cluster {cid}\n(n={st['count']:,} | {st['share_pct']:.1f}%)")

    vals = heat_df.to_numpy(dtype=np.float64)
    vmax = float(np.nanmax(np.abs(vals))) if vals.size > 0 else 1.0
    if not np.isfinite(vmax) or vmax <= 0.0:
        vmax = 1.0

    fig_w = max(9.0, 0.78 * len(top_cols) + 3.5)
    fig_h = max(4.2, 0.85 * len(heat_df) + 2.2)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    sns.heatmap(
        heat_df,
        ax=ax,
        cmap="RdBu_r",
        center=0.0,
        vmin=-vmax,
        vmax=vmax,
        annot=len(top_cols) <= 25 and len(heat_df) <= 12,
        fmt="+.3f",
        annot_kws={"fontsize": 8},
        linewidths=0.6,
        linecolor="white",
        cbar_kws={"label": cbar_label},
    )
    ax.set_xticklabels(ax.get_xticklabels(), rotation=40, ha="right", fontsize=9)
    ax.set_yticklabels(y_tick_labels, rotation=0, fontsize=9)
    ax.set_xlabel("Feature")
    ax.set_ylabel("")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    fig.tight_layout()
    return fig


########################################################################################################################
#
# 2D PROJECTION FIT/TRANSFORM (LEAK-FREE)
#
########################################################################################################################
def fit_transform_pca_2d(
    X_train: Any,
    X_test: Optional[Any] = None,
    centroids: Optional[Any] = None,
    feature_names: Optional[Sequence[str]] = None,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Fit a 2D PCA projector strictly on `X_train` and transform `X_train`, optional
    `X_test`, and optional `centroids` without standardizing or mutating inputs.
    """
    X_tr_arr = _to_clean_float_array(X_train)
    if X_tr_arr.shape[0] < 1 or X_tr_arr.shape[1] < 1:
        raise ValueError("X_train must contain at least 1 row and 1 feature for PCA projection.")

    n_components = min(2, X_tr_arr.shape[0], X_tr_arr.shape[1])
    pca = PCA(n_components=n_components, random_state=random_state)
    coords_train_raw = pca.fit_transform(X_tr_arr)

    def _pad_2d(arr_2d: np.ndarray) -> np.ndarray:
        if arr_2d.shape[1] >= 2:
            return arr_2d[:, :2]
        padded = np.zeros((arr_2d.shape[0], 2), dtype=np.float64)
        padded[:, 0] = arr_2d[:, 0]
        return padded

    coords_train = _pad_2d(coords_train_raw)

    coords_test: Optional[np.ndarray] = None
    if X_test is not None and len(X_test) > 0:
        X_te_arr = _to_clean_float_array(X_test)
        coords_test = _pad_2d(pca.transform(X_te_arr))

    coords_centroids: Optional[np.ndarray] = None
    if centroids is not None and len(centroids) > 0:
        centroids_arr = _to_clean_float_array(centroids)
        coords_centroids = _pad_2d(pca.transform(centroids_arr))

    raw_var = [float(v) for v in pca.explained_variance_ratio_]
    explained_var = [raw_var[0], raw_var[1] if len(raw_var) > 1 else 0.0]
    total_explained_var = float(sum(explained_var))

    names = _extract_feature_names(X_train, feature_names, X_tr_arr.shape[1])
    top_loadings: Dict[str, List[Dict[str, Any]]] = {"PC1": [], "PC2": []}
    for pc_idx, pc_key in enumerate(("PC1", "PC2")):
        if pc_idx < pca.components_.shape[0]:
            comp = pca.components_[pc_idx]
            top_idx = np.argsort(np.abs(comp))[::-1][:10]
            top_loadings[pc_key] = [
                {
                    "feature": names[int(i)],
                    "loading": round(float(comp[int(i)]), 6),
                    "abs_loading": round(float(abs(comp[int(i)])), 6),
                }
                for i in top_idx
            ]

    return {
        "method": "pca",
        "projector": pca,
        "coords_train": coords_train,
        "coords_test": coords_test,
        "coords_centroids": coords_centroids,
        "explained_variance_ratio": explained_var,
        "total_explained_variance_ratio": total_explained_var,
        "top_loadings": top_loadings,
    }


########################################################################################################################
#
# PLOTTING FUNCTIONS
#
########################################################################################################################
def plot_2d_cluster_projection(
    coords_train: np.ndarray,
    labels_train: np.ndarray,
    coords_test: Optional[np.ndarray] = None,
    labels_test: Optional[np.ndarray] = None,
    coords_centroids: Optional[np.ndarray] = None,
    y_train: Optional[pd.Series] = None,
    y_test: Optional[pd.Series] = None,
    method: str = "pca",
    explained_variance_ratio: Optional[Sequence[float]] = None,
    space_label: str = "SHAP Space",
    max_plot_points: int = 10000,
    random_state: int = 42,
) -> plt.Figure:
    """
    Plot 2D cluster projections for Train (and Held-Out Test side-by-side when available)
    with stratified subsampling, covariance ellipses, and projected centroids.
    """
    coords_tr = np.asarray(coords_train, dtype=np.float64)
    lbls_tr = np.asarray(labels_train, dtype=int).ravel()
    has_test = (
        coords_test is not None
        and labels_test is not None
        and len(coords_test) > 0
        and len(labels_test) > 0
    )
    coords_te = np.asarray(coords_test, dtype=np.float64) if has_test else None
    lbls_te = np.asarray(labels_test, dtype=int).ravel() if has_test else None

    all_cids = list(np.unique(lbls_tr))
    if lbls_te is not None:
        all_cids.extend(list(np.unique(lbls_te)))
    unique_cids = sorted(int(c) for c in set(all_cids))
    color_map = _build_cluster_color_map(unique_cids)

    # Compute fallback 2D cluster means if centroid transform wasn't provided
    centroid_points: Dict[int, np.ndarray] = {}
    if coords_centroids is not None and len(coords_centroids) > 0:
        c_arr = np.asarray(coords_centroids, dtype=np.float64)
        for idx, cid in enumerate(sorted(int(c) for c in np.unique(lbls_tr))):
            if idx < len(c_arr) and np.all(np.isfinite(c_arr[idx])):
                centroid_points[cid] = c_arr[idx]
    for cid in unique_cids:
        if cid not in centroid_points:
            mask_tr = lbls_tr == cid
            if np.any(mask_tr):
                centroid_points[cid] = np.mean(coords_tr[mask_tr], axis=0)

    # Shared robust axis limits across panels
    coord_blocks = [coords_tr]
    if coords_te is not None:
        coord_blocks.append(coords_te)
    all_coords = np.vstack(coord_blocks)
    finite_coords = all_coords[np.all(np.isfinite(all_coords), axis=1)]
    if len(finite_coords) > 200:
        x_lo, x_hi = np.percentile(finite_coords[:, 0], [0.5, 99.5])
        y_lo, y_hi = np.percentile(finite_coords[:, 1], [0.5, 99.5])
    elif len(finite_coords) > 0:
        x_lo, x_hi = float(np.min(finite_coords[:, 0])), float(np.max(finite_coords[:, 0]))
        y_lo, y_hi = float(np.min(finite_coords[:, 1])), float(np.max(finite_coords[:, 1]))
    else:
        x_lo, x_hi, y_lo, y_hi = -1.0, 1.0, -1.0, 1.0

    if centroid_points:
        c_stack = np.vstack(list(centroid_points.values()))
        x_lo = min(x_lo, float(np.min(c_stack[:, 0])))
        x_hi = max(x_hi, float(np.max(c_stack[:, 0])))
        y_lo = min(y_lo, float(np.min(c_stack[:, 1])))
        y_hi = max(y_hi, float(np.max(c_stack[:, 1])))

    x_span = max(x_hi - x_lo, 1e-6)
    y_span = max(y_hi - y_lo, 1e-6)
    xlim = (x_lo - 0.08 * x_span, x_hi + 0.08 * x_span)
    ylim = (y_lo - 0.08 * y_span, y_hi + 0.08 * y_span)

    method_upper = method.upper()
    if method.lower() == "pca" and explained_variance_ratio is not None and len(explained_variance_ratio) >= 2:
        x_label = f"PC1 ({100.0 * float(explained_variance_ratio[0]):.1f}% var)"
        y_label = f"PC2 ({100.0 * float(explained_variance_ratio[1]):.1f}% var)"
    else:
        x_label = f"{method_upper} 1"
        y_label = f"{method_upper} 2"

    n_panels = 2 if has_test else 1
    fig, axes = plt.subplots(1, n_panels, figsize=(7.2 * n_panels, 6.2), squeeze=False)
    axes_list = list(axes[0])

    panels = [("Train", coords_tr, lbls_tr, y_train)]
    if has_test and coords_te is not None and lbls_te is not None:
        panels.append(("Held-Out Test", coords_te, lbls_te, y_test))

    for panel_idx, (split_name, p_coords, p_labels, p_y) in enumerate(panels):
        ax = axes_list[panel_idx]
        sub_idx = _stratified_subsample_indices(
            p_labels,
            max_points=max_plot_points,
            random_state=random_state + panel_idx,
        )
        n_plotted = len(sub_idx)
        point_size = 18 if n_plotted < 1000 else (10 if n_plotted < 4000 else 6)
        point_alpha = 0.55 if n_plotted < 1000 else (0.35 if n_plotted < 4000 else 0.22)

        stats_rows = _format_cluster_stats_rows(p_labels, y_target=p_y, order_by_target=False)
        stats_map = {r["cluster_id"]: r for r in stats_rows}

        plot_coords = p_coords[sub_idx]
        plot_labels = p_labels[sub_idx]

        for cid in unique_cids:
            color = color_map[cid]
            full_mask = p_labels == cid
            sub_mask = plot_labels == cid

            st = stats_map.get(cid, {"count": 0, "share_pct": 0.0, "mean_y": None})
            legend_label = f"C{cid} (n={st['count']:,}, {st['share_pct']:.1f}%"
            if st["mean_y"] is not None:
                legend_label += f", mean={st['mean_y']:.2f}"
            legend_label += ")"

            if np.any(sub_mask):
                ax.scatter(
                    plot_coords[sub_mask, 0],
                    plot_coords[sub_mask, 1],
                    s=point_size,
                    alpha=point_alpha,
                    color=color,
                    edgecolors="none",
                    rasterized=True,
                    label=legend_label,
                    zorder=4,
                )
            else:
                ax.scatter([], [], s=30, color=color, label=legend_label)

            if np.sum(full_mask) >= 3:
                _draw_confidence_ellipse(ax, p_coords[full_mask], color=color, n_std=1.5)

        for cid in unique_cids:
            if cid not in centroid_points:
                continue
            cx, cy = centroid_points[cid]
            ax.scatter(
                [cx],
                [cy],
                marker="X",
                s=170,
                color=color_map[cid],
                edgecolors="black",
                linewidths=1.4,
                zorder=10,
            )
            ax.annotate(
                f"C{cid}",
                xy=(cx, cy),
                xytext=(6, 6),
                textcoords="offset points",
                fontsize=8.5,
                fontweight="bold",
                color="#111111",
                bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "#555555", "alpha": 0.85},
                zorder=11,
            )

        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_xlabel(x_label, fontsize=10)
        ax.set_ylabel(y_label, fontsize=10)
        sub_note = f"plotted {n_plotted:,}/{len(p_labels):,}" if n_plotted < len(p_labels) else f"n={len(p_labels):,}"
        ax.set_title(f"{split_name} ({sub_note})", fontsize=11, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.4)
        ax.legend(
            loc="best",
            fontsize=8,
            framealpha=0.88,
            markerscale=1.4 if point_size < 12 else 1.1,
        )

    if method.lower() == "pca" and explained_variance_ratio is not None and len(explained_variance_ratio) >= 2:
        total_pct = 100.0 * sum(float(v) for v in explained_variance_ratio[:2])
        suptitle = f"2D {method_upper} Cluster Projection — {space_label} ({total_pct:.1f}% total variance)"
    else:
        suptitle = f"2D {method_upper} Cluster Projection — {space_label}"
    if has_test:
        suptitle += " | Fitted on Train only; Test transformed"

    fig.suptitle(suptitle, fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


def plot_shap_cluster_heatmap(
    X_shap: pd.DataFrame,
    labels: np.ndarray,
    y_target: Optional[pd.Series] = None,
    top_n_features: int = 15,
    title: Optional[str] = None,
) -> plt.Figure:
    """
    Render a zero-centered diverging heatmap of mean SHAP contributions across
    clusters, highlighting which features push predicted performance up or down.
    """
    labels_arr = np.asarray(labels, dtype=int).ravel()
    df_grp = X_shap.copy()
    df_grp["_cluster"] = labels_arr
    centroids = df_grp.groupby("_cluster").mean(numeric_only=True)

    resolved_title = title or (
        f"Mean SHAP Contribution by Cluster (Top {min(top_n_features, centroids.shape[1])} Drivers)"
    )
    return _plot_diverging_centroid_heatmap(
        centroid_df=centroids,
        labels=labels_arr,
        y_target=y_target,
        top_n_features=top_n_features,
        title=resolved_title,
        cbar_label="Mean SHAP Value (lowers <- -> raises target)",
    )


def plot_shap_cluster_profile_bars(
    X_shap: pd.DataFrame,
    labels: np.ndarray,
    y_target: Optional[pd.Series] = None,
    top_n_per_direction: int = 4,
) -> plt.Figure:
    """
    Render a small-multiples horizontal diverging bar chart per cluster showing
    its strongest positive and negative mean SHAP feature drivers.
    """
    labels_arr = np.asarray(labels, dtype=int).ravel()
    df_grp = X_shap.copy()
    df_grp["_cluster"] = labels_arr
    centroids = df_grp.groupby("_cluster").mean(numeric_only=True)

    stats_rows = _format_cluster_stats_rows(labels_arr, y_target=y_target, order_by_target=True)
    ordered_stats = [r for r in stats_rows if r["cluster_id"] in centroids.index]
    n_clusters = len(ordered_stats)
    n_cols = min(3, max(1, n_clusters))
    n_rows = int(np.ceil(n_clusters / n_cols))

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(5.6 * n_cols, max(3.6, 3.6 * n_rows)),
        squeeze=False,
    )
    flat_axes = list(axes.ravel())

    max_abs = float(np.nanmax(np.abs(centroids.to_numpy(dtype=np.float64)))) if centroids.size > 0 else 1.0
    if not np.isfinite(max_abs) or max_abs <= 0.0:
        max_abs = 0.05
    x_lim = (-1.15 * max_abs, 1.15 * max_abs)

    for idx, st in enumerate(ordered_stats):
        ax = flat_axes[idx]
        cid = st["cluster_id"]
        row_shap = centroids.loc[cid]

        pos_series = row_shap[row_shap > 0].sort_values(ascending=False).head(top_n_per_direction)
        neg_series = row_shap[row_shap < 0].sort_values(ascending=True).head(top_n_per_direction)
        combined = pd.concat([neg_series, pos_series]).sort_values(ascending=True)

        if combined.empty:
            fallback = row_shap.reindex(row_shap.abs().sort_values(ascending=False).head(top_n_per_direction).index)
            combined = fallback.sort_values(ascending=True)

        bar_colors = ["#c53030" if float(v) > 0 else "#2b6cb0" for v in combined.to_numpy(dtype=np.float64)]
        y_pos = np.arange(len(combined))
        ax.barh(y_pos, combined.to_numpy(dtype=np.float64), color=bar_colors, alpha=0.88)
        ax.axvline(0.0, color="#333333", linewidth=1.0, linestyle="--")
        ax.set_yticks(y_pos)
        ax.set_yticklabels([str(c) for c in combined.index], fontsize=8.5)
        ax.set_xlim(x_lim)
        ax.set_xlabel("Mean SHAP Value", fontsize=9)
        ax.grid(axis="x", linestyle=":", alpha=0.4)

        panel_title = f"Cluster {cid} (n={st['count']:,}, {st['share_pct']:.1f}%"
        if st["mean_y"] is not None:
            panel_title += f", mean={st['mean_y']:.2f}"
        panel_title += ")"
        ax.set_title(panel_title, fontsize=10.5, fontweight="bold")

    for extra_ax in flat_axes[n_clusters:]:
        extra_ax.set_visible(False)

    fig.suptitle(
        "Cluster SHAP Profile Drivers (Red = Raises Target, Blue = Lowers Target)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


def plot_baseline_centroids_heatmap(
    X_encoded: pd.DataFrame,
    labels: np.ndarray,
    y_target: Optional[pd.Series] = None,
    top_n_features: int = 15,
    title: Optional[str] = None,
) -> plt.Figure:
    """
    Render a zero-centered diverging heatmap of mean encoded feature centroids
    across unsupervised baseline clusters.
    """
    labels_arr = np.asarray(labels, dtype=int).ravel()
    df_grp = X_encoded.copy()
    df_grp["_cluster"] = labels_arr
    centroids = df_grp.groupby("_cluster").mean(numeric_only=True)

    resolved_title = title or (
        f"Mean Encoded Feature Centroids by Cluster (Baseline, Top {min(top_n_features, centroids.shape[1])})"
    )
    return _plot_diverging_centroid_heatmap(
        centroid_df=centroids,
        labels=labels_arr,
        y_target=y_target,
        top_n_features=top_n_features,
        title=resolved_title,
        cbar_label="Mean Encoded Value",
    )
