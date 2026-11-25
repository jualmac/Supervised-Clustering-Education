"""
Regression and Supervised SHAP Clustering training pipelines for EduMetric-KDD.
Orchestrates leak-free preprocessing, baseline comparison, GroupKFold CV,
Optuna tuning, final model evaluation, SHAP cluster discovery, and MLflow logging.
"""
########################################################################################################################
#
# LIBRARIES
#
########################################################################################################################
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.pipeline import Pipeline

# Ensure src/ is importable when executed directly
_SRC_DIR = str(Path(__file__).resolve().parent.parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from models.clustering_emeans import make_emeans
from models.clustering_kmeans import (
    build_cluster_profiles,
    evaluate_clustering,
    make_kmeans,
    select_optimal_k,
)
from models.regression_xgboost import (
    _predict_pipeline_safe,
    cross_validate_regressor,
    evaluate_regression,
    make_regressor,
    tune_regressor,
)
from observability.mlflow_sevice import (
    log_active_dict,
    log_active_figure,
    log_active_metrics,
    log_active_model,
    log_active_params,
)
from pipelines.pipeline_imputation import sanitize_nullable_dtypes
from util.util import configure_logging

logger = configure_logging(__name__)

########################################################################################################################
#
# REGRESSION PIPELINE
#
########################################################################################################################
def build_regression_pipeline(
    preprocessor: ColumnTransformer,
    regressor: Any,
    use_feature_selection: bool = False,
    n_features: int = 50,
) -> Pipeline:
    """Assemble the sklearn Pipeline: ColumnTransformer -> [SelectKBest] -> Regressor."""
    steps: list[tuple[str, Any]] = [("preprocessor", clone(preprocessor))]
    if use_feature_selection:
        steps.append(("feature_selection", SelectKBest(score_func=f_regression, k=n_features)))
    steps.append(("regression", regressor))
    return Pipeline(steps)


def _log_regression_diagnostic_figure(
    y_true: pd.Series,
    y_pred: np.ndarray,
    metrics: Dict[str, float],
) -> None:
    """Create and log a Predictions vs. Actual and Residuals diagnostic figure to MLflow."""
    y_true_arr = np.asarray(y_true, dtype=np.float64)
    residuals = y_true_arr - y_pred

    if len(y_true_arr) > 8000:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(y_true_arr), size=8000, replace=False)
        yt_plot = y_true_arr[idx]
        yp_plot = y_pred[idx]
    else:
        yt_plot = y_true_arr
        yp_plot = y_pred

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].scatter(yt_plot, yp_plot, alpha=0.25, s=10, color="#2b6cb0")
    min_v = float(min(yt_plot.min(), yp_plot.min()))
    max_v = float(max(yt_plot.max(), yp_plot.max()))
    axes[0].plot([min_v, max_v], [min_v, max_v], "r--", linewidth=1.5, label="Ideal (y = x)")
    axes[0].set_xlabel("Actual VL_NOTA_MEDIA")
    axes[0].set_ylabel("Predicted VL_NOTA_MEDIA")
    axes[0].set_title(
        f"Test Actual vs. Predicted (R2={metrics['test_r2']:.3f}, RMSE={metrics['test_rmse']:.3f})"
    )
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].hist(residuals, bins=45, color="#319795", edgecolor="white", alpha=0.85)
    axes[1].axvline(0.0, color="red", linestyle="--", linewidth=1.2)
    axes[1].set_xlabel("Residual (Actual - Predicted)")
    axes[1].set_ylabel("School-Year Count")
    axes[1].set_title(f"Test Residual Distribution (MAE={metrics['test_mae']:.3f})")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    log_active_figure(fig, "regression/predictions_vs_actual_and_residuals.png")
    plt.close(fig)


def run_regression_pipeline(
    preprocessor: ColumnTransformer,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    groups_train: Optional[pd.Series] = None,
    tune: bool = False,
    n_trials: int = 15,
    cv_splits: int = 5,
    use_feature_selection: bool = False,
    n_features: int = 50,
    random_state: int = 42,
    n_jobs: int = -1,
    mode: str = "CPU",
    log_mlflow: bool = True,
) -> Dict[str, Any]:
    """
    Train, cross-validate, optionally tune, and evaluate the XGBoost regression
    pipeline against a mean-prediction DummyRegressor baseline, logging all
    metrics, parameters, figures, and the fitted Pipeline to MLflow.
    """
    dummy = DummyRegressor(strategy="mean")
    dummy.fit(np.zeros((len(y_train), 1)), y_train)
    dummy_pred = dummy.predict(np.zeros((len(y_test), 1)))
    baseline_metrics = evaluate_regression(
        y_test, dummy_pred, prefix="baseline_test_", log_to_mlflow=log_mlflow
    )

    best_params: Optional[Dict[str, Any]] = None
    if tune and n_trials > 0:
        if groups_train is None:
            raise ValueError("groups_train must be provided when tune=True for leak-free GroupKFold.")
        best_params = tune_regressor(
            preprocessor=preprocessor,
            X_train=X_train,
            y_train=y_train,
            groups=groups_train,
            n_trials=n_trials,
            cv_splits=cv_splits,
            random_state=random_state,
            n_jobs=n_jobs,
            mode=mode,
            use_feature_selection=use_feature_selection,
            n_features=n_features,
            log_to_mlflow=log_mlflow,
        )

    regressor = make_regressor(params=best_params, random_state=random_state, n_jobs=n_jobs, mode=mode)
    pipeline_template = build_regression_pipeline(
        preprocessor=preprocessor,
        regressor=regressor,
        use_feature_selection=use_feature_selection,
        n_features=n_features,
    )

    cv_metrics: Dict[str, float] = {}
    if groups_train is not None and cv_splits >= 2:
        cv_metrics = cross_validate_regressor(
            pipeline_template=pipeline_template,
            X=X_train,
            y=y_train,
            groups=groups_train,
            n_splits=cv_splits,
            log_to_mlflow=log_mlflow,
        )

    fitted_pipeline = clone(pipeline_template)
    fitted_pipeline.fit(X_train, y_train)

    y_pred_train = _predict_pipeline_safe(fitted_pipeline, X_train)
    y_pred_test = _predict_pipeline_safe(fitted_pipeline, X_test)

    train_metrics = evaluate_regression(y_train, y_pred_train, prefix="train_", log_to_mlflow=log_mlflow)
    test_metrics = evaluate_regression(y_test, y_pred_test, prefix="test_", log_to_mlflow=log_mlflow)

    if log_mlflow:
        reg_params = fitted_pipeline.named_steps["regression"].get_params()
        log_active_params({
            "regressor_type": "XGBRegressor",
            "reg_tuned": tune,
            "reg_use_feature_selection": use_feature_selection,
            "reg_n_features": n_features if use_feature_selection else None,
            "reg_cv_splits": cv_splits,
            "xgb_n_estimators": reg_params.get("n_estimators"),
            "xgb_learning_rate": reg_params.get("learning_rate"),
            "xgb_max_depth": reg_params.get("max_depth"),
            "xgb_min_child_weight": reg_params.get("min_child_weight"),
            "xgb_subsample": reg_params.get("subsample"),
            "xgb_colsample_bytree": reg_params.get("colsample_bytree"),
            "xgb_reg_alpha": reg_params.get("reg_alpha"),
            "xgb_reg_lambda": reg_params.get("reg_lambda"),
        })
        _log_regression_diagnostic_figure(y_true=y_test, y_pred=y_pred_test, metrics=test_metrics)
        input_ex = sanitize_nullable_dtypes(X_train.iloc[:5]).reset_index(drop=True)
        log_active_model(fitted_pipeline, name="regression_model", input_example=input_ex)

    logger.info(
        "Regression pipeline completed | Baseline Test RMSE=%.4f | Test RMSE=%.4f, MAE=%.4f, R2=%.4f",
        baseline_metrics["baseline_test_rmse"],
        test_metrics["test_rmse"],
        test_metrics["test_mae"],
        test_metrics["test_r2"],
    )

    return {
        "pipeline": fitted_pipeline,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "cv_metrics": cv_metrics,
        "baseline_metrics": baseline_metrics,
        "best_params": best_params or {},
        "y_pred_train": y_pred_train,
        "y_pred_test": y_pred_test,
    }


########################################################################################################################
#
# CLUSTERING PIPELINE (SUPERVISED CLUSTERING ON SHAP)
#
########################################################################################################################
def _log_clustering_figures(
    k_sweep_df: Optional[pd.DataFrame],
    X_shap_train: pd.DataFrame,
    labels_train: np.ndarray,
    y_train: Optional[pd.Series],
    method: str,
) -> None:
    """Log k-selection curve, SHAP cluster centroid heatmap, and target distribution boxplots."""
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
        plt.title(f"Supervised SHAP Clustering k-Selection ({method.upper()})")
        fig_k.tight_layout()
        log_active_figure(fig_k, "clustering/k_selection_curve.png")
        plt.close(fig_k)

    # Cluster x Top-15 SHAP Drivers Heatmap
    df_shap_grp = X_shap_train.copy()
    df_shap_grp["_cluster"] = labels_train
    centroids = df_shap_grp.groupby("_cluster").mean()
    top_cols = centroids.abs().max(axis=0).sort_values(ascending=False).head(15).index.tolist()
    heat_df = centroids[top_cols]

    fig_h, ax_h = plt.subplots(figsize=(12, max(4.0, 0.7 * len(heat_df) + 2.0)))
    im = ax_h.imshow(heat_df.to_numpy(dtype=np.float64), aspect="auto", cmap="RdBu_r")
    ax_h.set_xticks(range(len(top_cols)))
    ax_h.set_xticklabels(top_cols, rotation=45, ha="right", fontsize=8)
    ax_h.set_yticks(range(len(heat_df)))
    ax_h.set_yticklabels([f"Cluster {c}" for c in heat_df.index])
    ax_h.set_title("Mean SHAP Contribution by Cluster (Top 15 Features)")
    fig_h.colorbar(im, ax=ax_h, label="Mean SHAP (VL_NOTA_MEDIA impact)")
    fig_h.tight_layout()
    log_active_figure(fig_h, "clustering/cluster_shap_drivers_heatmap.png")
    plt.close(fig_h)

    if y_train is not None:
        unique_clusters = sorted(int(c) for c in np.unique(labels_train))
        data_by_cluster = [np.asarray(y_train.iloc[labels_train == c], dtype=np.float64) for c in unique_clusters]
        fig_b, ax_b = plt.subplots(figsize=(8, 5))
        ax_b.boxplot(data_by_cluster, tick_labels=[f"C{c}\n(n={len(d):,})" for c, d in zip(unique_clusters, data_by_cluster)])
        ax_b.set_ylabel("VL_NOTA_MEDIA (SAEB)")
        ax_b.set_title("Target Score Distribution Across Supervised SHAP Clusters")
        ax_b.grid(axis="y", linestyle="--", alpha=0.4)
        fig_b.tight_layout()
        log_active_figure(fig_b, "clustering/cluster_target_boxplots.png")
        plt.close(fig_b)


def run_clustering_pipeline(
    X_shap_train: pd.DataFrame,
    X_shap_test: Optional[pd.DataFrame] = None,
    y_train: Optional[pd.Series] = None,
    y_test: Optional[pd.Series] = None,
    X_domain_train: Optional[pd.DataFrame] = None,
    X_domain_test: Optional[pd.DataFrame] = None,
    method: str = "kmeans",
    n_clusters: Optional[int] = None,
    k_min: int = 3,
    k_max: int = 7,
    batch: Optional[int] = None,
    random_state: int = 42,
    log_mlflow: bool = True,
) -> Dict[str, Any]:
    """
    Perform Supervised Clustering directly on TreeSHAP matrices (preserving SHAP scale),
    automatically selecting k when unspecified, evaluating internal & target-coherence
    metrics, profiling clusters, and logging everything to MLflow.
    """
    method_norm = method.lower().strip()
    k_sweep_df: Optional[pd.DataFrame] = None
    if n_clusters is None:
        best_k, k_sweep_df = select_optimal_k(
            X_shap=X_shap_train,
            k_range=tuple(range(k_min, k_max + 1)),
            random_state=random_state,
            batch=batch,
        )
        chosen_k = best_k
    else:
        chosen_k = int(n_clusters)

    if method_norm == "emeans":
        cluster_model = make_emeans(n_clusters=chosen_k, random_state=random_state)
    elif method_norm == "kmeans":
        cluster_model = make_kmeans(n_clusters=chosen_k, random_state=random_state, batch=batch)
    else:
        raise ValueError(f"Unsupported clustering method '{method}'. Choose 'kmeans' or 'emeans'.")

    X_shap_tr_arr = np.asarray(X_shap_train, dtype=np.float64)
    labels_train = np.asarray(cluster_model.fit_predict(X_shap_tr_arr), dtype=int)
    inertia = float(getattr(cluster_model, "inertia_", np.nan))

    train_metrics = evaluate_clustering(
        X_shap=X_shap_train,
        labels=labels_train,
        y_target=y_train,
        inertia=inertia,
        prefix="cluster_train_",
        random_state=random_state,
        log_to_mlflow=log_mlflow,
    )
    if method_norm == "emeans":
        fpc = float(getattr(cluster_model, "fuzzy_partition_coefficient_", np.nan))
        pe = float(getattr(cluster_model, "partition_entropy_", np.nan))
        train_metrics["cluster_train_fpc"] = fpc
        train_metrics["cluster_train_partition_entropy"] = pe
        if log_mlflow:
            log_active_metrics({"cluster_train_fpc": fpc, "cluster_train_partition_entropy": pe})

    labels_test: Optional[np.ndarray] = None
    test_metrics: Dict[str, float] = {}
    if X_shap_test is not None and len(X_shap_test) > 0:
        X_shap_te_arr = np.asarray(X_shap_test, dtype=np.float64)
        labels_test = np.asarray(cluster_model.predict(X_shap_te_arr), dtype=int)
        test_metrics = evaluate_clustering(
            X_shap=X_shap_test,
            labels=labels_test,
            y_target=y_test,
            inertia=None,
            prefix="cluster_test_",
            random_state=random_state,
            log_to_mlflow=log_mlflow,
        )

    train_profiles = build_cluster_profiles(
        X_shap=X_shap_train,
        X_domain=X_domain_train,
        y_target=y_train,
        labels=labels_train,
    )
    test_profiles = (
        build_cluster_profiles(
            X_shap=X_shap_test,
            X_domain=X_domain_test,
            y_target=y_test,
            labels=labels_test,
        )
        if X_shap_test is not None and labels_test is not None
        else {}
    )

    if log_mlflow:
        log_active_params({
            "clustering_method": method_norm,
            "clustering_n_clusters": chosen_k,
            "clustering_k_auto_selected": n_clusters is None,
            "clustering_batch_size": batch if batch else "full",
        })
        if k_sweep_df is not None:
            log_active_dict({"sweep": k_sweep_df.to_dict(orient="records")}, "clustering/k_selection_sweep.json")
        log_active_dict({"train": train_profiles, "test": test_profiles}, "clustering/cluster_profiles.json")
        _log_clustering_figures(
            k_sweep_df=k_sweep_df,
            X_shap_train=X_shap_train,
            labels_train=labels_train,
            y_train=y_train,
            method=method_norm,
        )

    logger.info(
        "Supervised Clustering (%s, k=%d) completed | train_sil=%.4f, train_eta2=%.4f%s",
        method_norm,
        chosen_k,
        train_metrics.get("cluster_train_silhouette_score", float("nan")),
        train_metrics.get("cluster_train_target_eta_squared", float("nan")),
        f" | test_sil={test_metrics.get('cluster_test_silhouette_score', float('nan')):.4f}, "
        f"test_eta2={test_metrics.get('cluster_test_target_eta_squared', float('nan')):.4f}"
        if test_metrics
        else "",
    )

    return {
        "model": cluster_model,
        "method": method_norm,
        "n_clusters": chosen_k,
        "labels_train": labels_train,
        "labels_test": labels_test,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "k_sweep": k_sweep_df,
        "train_profiles": train_profiles,
        "test_profiles": test_profiles,
    }
