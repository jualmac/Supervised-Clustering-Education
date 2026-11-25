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
import time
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

from models.clustering_emeans import compute_fuzzy_metrics, make_emeans
from models.clustering_kmeans import (
    align_and_compare_clusterings,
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
    log_active_tags,
    log_active_text,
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
def _plot_shap_drivers_heatmap(
    X_shap_train: pd.DataFrame,
    labels_train: np.ndarray,
    title: str,
    artifact_file: str,
) -> None:
    """Render and log a Cluster x Top-15 SHAP Drivers heatmap to MLflow."""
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
    ax_h.set_title(title)
    fig_h.colorbar(im, ax=ax_h, label="Mean SHAP (VL_NOTA_MEDIA impact)")
    fig_h.tight_layout()
    log_active_figure(fig_h, artifact_file)
    plt.close(fig_h)


def _log_clustering_figures(
    k_sweep_df: Optional[pd.DataFrame],
    X_shap_train: pd.DataFrame,
    labels_train: np.ndarray,
    y_train: Optional[pd.Series],
    method: str,
) -> None:
    """Log k-selection curve, SHAP cluster centroid heatmap, and target distribution boxplots."""
    if k_sweep_df is not None and not k_sweep_df.empty:
        fig_k, ax1 = plt.subplots(figsize=(8.5, 4.8))
        ax1.plot(k_sweep_df["k"], k_sweep_df["silhouette"], marker="o", color="#2b6cb0", label="K-Means Silhouette")
        if "emeans_silhouette" in k_sweep_df.columns:
            ax1.plot(
                k_sweep_df["k"],
                k_sweep_df["emeans_silhouette"],
                marker="^",
                color="#38a169",
                label="E-Means Silhouette",
            )
        ax1.set_xlabel("Number of Clusters (k)")
        ax1.set_ylabel("Silhouette Score", color="#2b6cb0")
        ax1.tick_params(axis="y", labelcolor="#2b6cb0")
        ax1.legend(loc="upper left")
        ax2 = ax1.twinx()
        ax2.plot(
            k_sweep_df["k"],
            k_sweep_df["inertia"],
            marker="s",
            linestyle="--",
            color="#dd6b20",
            label="K-Means Inertia",
        )
        ax2.set_ylabel("Inertia (WCSS)", color="#dd6b20")
        ax2.tick_params(axis="y", labelcolor="#dd6b20")
        plt.title(f"Supervised SHAP Clustering k-Selection ({method.upper()})")
        fig_k.tight_layout()
        log_active_figure(fig_k, "clustering/k_selection_curve.png")
        plt.close(fig_k)

    _plot_shap_drivers_heatmap(
        X_shap_train=X_shap_train,
        labels_train=labels_train,
        title=f"Mean SHAP Contribution by Cluster ({method.upper()}, Top 15 Features)",
        artifact_file="clustering/cluster_shap_drivers_heatmap.png",
    )

    if y_train is not None:
        unique_clusters = sorted(int(c) for c in np.unique(labels_train))
        data_by_cluster = [np.asarray(y_train.iloc[labels_train == c], dtype=np.float64) for c in unique_clusters]
        fig_b, ax_b = plt.subplots(figsize=(8, 5))
        ax_b.boxplot(
            data_by_cluster,
            tick_labels=[f"C{c}\n(n={len(d):,})" for c, d in zip(unique_clusters, data_by_cluster)],
        )
        ax_b.set_ylabel("VL_NOTA_MEDIA (SAEB)")
        ax_b.set_title(f"Target Score Distribution Across Supervised SHAP Clusters ({method.upper()})")
        ax_b.grid(axis="y", linestyle="--", alpha=0.4)
        fig_b.tight_layout()
        log_active_figure(fig_b, "clustering/cluster_target_boxplots.png")
        plt.close(fig_b)


def _log_head_to_head_artifacts(
    km_res: Dict[str, Any],
    em_res: Dict[str, Any],
    comparison: Dict[str, Any],
    y_train: Optional[pd.Series],
    y_test: Optional[pd.Series],
    selected_method: str,
) -> None:
    """Log head-to-head JSON report, Markdown table, and 2x2 comparison figure to MLflow."""
    use_test = bool(km_res["test_metrics"] and em_res["test_metrics"])
    split = "test" if use_test else "train"
    km_m = km_res["test_metrics"] if use_test else km_res["train_metrics"]
    em_m = em_res["test_metrics"] if use_test else em_res["train_metrics"]

    rows_spec = [
        ("Silhouette Score", "silhouette_score", True),
        ("Calinski-Harabasz", "calinski_harabasz_score", True),
        ("Davies-Bouldin (lower=better)", "davies_bouldin_score", False),
        ("Target Eta-Squared", "target_eta_squared", True),
        ("Target ANOVA F", "target_anova_f", True),
        ("Target Cluster Spread", "target_cluster_spread", True),
        ("Normalized Cluster Entropy", "normalized_cluster_entropy", True),
    ]

    md_lines = [
        "# Head-to-Head Clustering Comparison: K-Means vs. E-Means (on SHAP)",
        "",
        f"- **Evaluation split**: `{split}` | **Clusters (`k`)**: `{km_res['model'].n_clusters}`",
        f"- **Overall winner**: `{comparison['winners']['overall_winner'].upper()}` | **Selected for SkopeRules**: `{selected_method.upper()}`",
        f"- **Aligned concordance ({split})**: ARI=`{comparison['metrics'].get(f'h2h_{split}_ari', 0.0):.4f}`, "
        f"NMI=`{comparison['metrics'].get(f'h2h_{split}_nmi', 0.0):.4f}`, "
        f"Exact Agreement=`{comparison['metrics'].get(f'h2h_{split}_exact_agreement', 0.0):.2%}`",
        "",
        f"| Metric ({split}) | K-Means | E-Means | Delta (E - K) | Winner |",
        "| :--- | ---: | ---: | ---: | :--- |",
    ]
    for label, suffix, higher_better in rows_spec:
        k_val = km_m.get(f"kmeans_{split}_{suffix}", float("nan"))
        e_val = em_m.get(f"emeans_{split}_{suffix}", float("nan"))
        delta = e_val - k_val if np.isfinite(k_val) and np.isfinite(e_val) else float("nan")
        if np.isfinite(delta):
            win = "E-Means" if ((e_val > k_val) if higher_better else (e_val < k_val)) else "K-Means"
        else:
            win = "N/A"
        md_lines.append(f"| {label} | {k_val:.4f} | {e_val:.4f} | {delta:+.4f} | {win} |")

    fpc_val = em_m.get(f"emeans_{split}_fpc", float("nan"))
    pe_val = em_m.get(f"emeans_{split}_partition_entropy", float("nan"))
    fit_km = km_res["train_metrics"].get("kmeans_fit_sec", float("nan"))
    fit_em = em_res["train_metrics"].get("emeans_fit_sec", float("nan"))
    md_lines.extend([
        f"| E-Means Fuzzy Partition Coeff (FPC) | — | {fpc_val:.4f} | — | — |",
        f"| E-Means Partition Entropy (PE) | — | {pe_val:.4f} | — | — |",
        f"| Fit Runtime (sec) | {fit_km:.3f} | {fit_em:.3f} | {fit_em - fit_km:+.3f} | {'E-Means' if fit_em < fit_km else 'K-Means'} |",
        "",
    ])

    payload = {
        "evaluation_split": split,
        "selected_for_rules": selected_method,
        "winners": comparison["winners"],
        "h2h_metrics": comparison["metrics"],
        "kmeans": {"train_metrics": km_res["train_metrics"], "test_metrics": km_res["test_metrics"]},
        "emeans": {"train_metrics": em_res["train_metrics"], "test_metrics": em_res["test_metrics"]},
        "train_contingency_matrix": comparison["train_contingency_matrix"],
        "test_contingency_matrix": comparison["test_contingency_matrix"],
    }
    log_active_dict(payload, "clustering/head_to_head_comparison.json")
    log_active_text("\n".join(md_lines), "clustering/head_to_head_comparison.md")

    # 2x2 Head-to-Head Comparison Figure
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10))

    # 1. Normalized Quality Metrics
    ax = axes[0, 0]
    m_names = ["Silhouette", "Target Eta2", "Cluster Entropy"]
    km_vals = [
        km_m.get(f"kmeans_{split}_silhouette_score", 0.0),
        km_m.get(f"kmeans_{split}_target_eta_squared", 0.0),
        km_m.get(f"kmeans_{split}_normalized_cluster_entropy", 0.0),
    ]
    em_vals = [
        em_m.get(f"emeans_{split}_silhouette_score", 0.0),
        em_m.get(f"emeans_{split}_target_eta_squared", 0.0),
        em_m.get(f"emeans_{split}_normalized_cluster_entropy", 0.0),
    ]
    x = np.arange(len(m_names))
    w = 0.35
    ax.bar(x - w / 2, km_vals, w, label="K-Means", color="#2b6cb0")
    ax.bar(x + w / 2, em_vals, w, label="E-Means", color="#38a169")
    ax.set_xticks(x)
    ax.set_xticklabels(m_names)
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Quality & Coherence Metrics ({split.title()}, higher=better)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # 2. Davies-Bouldin & Target Cluster Spread
    ax = axes[0, 1]
    m2_names = ["Davies-Bouldin\n(lower=better)", "Target Spread\n(SAEB pts)"]
    km_v2 = [
        km_m.get(f"kmeans_{split}_davies_bouldin_score", 0.0),
        km_m.get(f"kmeans_{split}_target_cluster_spread", 0.0),
    ]
    em_v2 = [
        em_m.get(f"emeans_{split}_davies_bouldin_score", 0.0),
        em_m.get(f"emeans_{split}_target_cluster_spread", 0.0),
    ]
    x2 = np.arange(len(m2_names))
    ax.bar(x2 - w / 2, km_v2, w, label="K-Means", color="#2b6cb0")
    ax.bar(x2 + w / 2, em_v2, w, label="E-Means", color="#38a169")
    ax.set_xticks(x2)
    ax.set_xticklabels(m2_names)
    ax.set_title(f"Separation & Target Spread ({split.title()})")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # 3. Contingency Heatmap (K-Means vs Aligned E-Means)
    ax = axes[1, 0]
    cm_mat = np.asarray(
        comparison["test_contingency_matrix"]
        if comparison["test_contingency_matrix"] is not None
        else comparison["train_contingency_matrix"],
        dtype=float,
    )
    im = ax.imshow(cm_mat, cmap="Blues")
    for r in range(cm_mat.shape[0]):
        for c in range(cm_mat.shape[1]):
            ax.text(c, r, f"{int(cm_mat[r, c]):,}", ha="center", va="center", color="black", fontsize=9)
    ax.set_xticks(range(cm_mat.shape[1]))
    ax.set_xticklabels([f"EM C{i}" for i in range(cm_mat.shape[1])])
    ax.set_yticks(range(cm_mat.shape[0]))
    ax.set_yticklabels([f"KM C{i}" for i in range(cm_mat.shape[0])])
    ax.set_title(
        f"Aligned Contingency ({split.title()}, ARI={comparison['metrics'].get(f'h2h_{split}_ari', 0.0):.3f})"
    )
    fig.colorbar(im, ax=ax)

    # 4. Cluster Mean VL_NOTA_MEDIA Side-by-Side
    ax = axes[1, 1]
    y_eval = y_test if (use_test and y_test is not None) else y_train
    km_lbl = km_res["labels_test"] if (use_test and km_res["labels_test"] is not None) else km_res["labels_train"]
    em_lbl = em_res["labels_test"] if (use_test and em_res["labels_test"] is not None) else em_res["labels_train"]
    if y_eval is not None:
        k_ids = sorted(int(c) for c in np.unique(km_lbl))
        km_means = [float(np.mean(y_eval.iloc[km_lbl == c])) for c in k_ids]
        km_stds = [float(np.std(y_eval.iloc[km_lbl == c])) for c in k_ids]
        em_means = [float(np.mean(y_eval.iloc[em_lbl == c])) if np.any(em_lbl == c) else 0.0 for c in k_ids]
        em_stds = [float(np.std(y_eval.iloc[em_lbl == c])) if np.any(em_lbl == c) else 0.0 for c in k_ids]
        xk = np.arange(len(k_ids))
        ax.bar(xk - w / 2, km_means, w, yerr=km_stds, capsize=3, label="K-Means", color="#2b6cb0", alpha=0.85)
        ax.bar(xk + w / 2, em_means, w, yerr=em_stds, capsize=3, label="E-Means", color="#38a169", alpha=0.85)
        ax.set_xticks(xk)
        ax.set_xticklabels([f"Cluster {c}" for c in k_ids])
        ax.set_ylabel("VL_NOTA_MEDIA (mean +/- std)")
        ax.set_title(f"Aligned Cluster Target Means ({split.title()})")
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.35)
    else:
        ax.axis("off")

    fig.suptitle("Supervised SHAP Clustering: K-Means vs. E-Means Head-to-Head", fontsize=13, fontweight="bold")
    fig.tight_layout()
    log_active_figure(fig, "clustering/head_to_head_comparison.png")
    plt.close(fig)


def _run_single_clustering_method(
    algo: str,
    chosen_k: int,
    X_shap_train: pd.DataFrame,
    X_shap_test: Optional[pd.DataFrame],
    y_train: Optional[pd.Series],
    y_test: Optional[pd.Series],
    batch: Optional[int],
    random_state: int,
    log_mlflow: bool,
) -> Dict[str, Any]:
    """Fit and evaluate either 'kmeans' or 'emeans' without changing its cluster ordering."""
    X_shap_tr_arr = np.asarray(X_shap_train, dtype=np.float64)
    t0 = time.perf_counter()
    if algo == "emeans":
        model = make_emeans(n_clusters=chosen_k, random_state=random_state)
    else:
        model = make_kmeans(n_clusters=chosen_k, random_state=random_state, batch=batch)
    labels_train = np.asarray(model.fit_predict(X_shap_tr_arr), dtype=int)
    fit_sec = round(time.perf_counter() - t0, 4)

    inertia = float(getattr(model, "inertia_", np.nan))
    train_metrics = evaluate_clustering(
        X_shap=X_shap_train,
        labels=labels_train,
        y_target=y_train,
        inertia=inertia,
        prefix=f"{algo}_train_",
        random_state=random_state,
        log_to_mlflow=log_mlflow,
    )
    train_metrics[f"{algo}_fit_sec"] = fit_sec
    if log_mlflow:
        log_active_metrics({f"{algo}_fit_sec": fit_sec})

    if algo == "emeans":
        tr_fuzzy = compute_fuzzy_metrics(model.memberships_, prefix="emeans_train_")
        train_metrics.update(tr_fuzzy)
        if log_mlflow:
            log_active_metrics(tr_fuzzy)

    labels_test: Optional[np.ndarray] = None
    test_metrics: Dict[str, float] = {}
    if X_shap_test is not None and len(X_shap_test) > 0:
        X_shap_te_arr = np.asarray(X_shap_test, dtype=np.float64)
        labels_test = np.asarray(model.predict(X_shap_te_arr), dtype=int)
        test_metrics = evaluate_clustering(
            X_shap=X_shap_test,
            labels=labels_test,
            y_target=y_test,
            inertia=None,
            prefix=f"{algo}_test_",
            random_state=random_state,
            log_to_mlflow=log_mlflow,
        )
        if algo == "emeans":
            te_fuzzy = compute_fuzzy_metrics(model.predict_proba(X_shap_te_arr), prefix="emeans_test_")
            test_metrics.update(te_fuzzy)
            if log_mlflow:
                log_active_metrics(te_fuzzy)

    return {
        "model": model,
        "labels_train": labels_train,
        "labels_test": labels_test,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
    }


def run_clustering_pipeline(
    X_shap_train: pd.DataFrame,
    X_shap_test: Optional[pd.DataFrame] = None,
    y_train: Optional[pd.Series] = None,
    y_test: Optional[pd.Series] = None,
    X_domain_train: Optional[pd.DataFrame] = None,
    X_domain_test: Optional[pd.DataFrame] = None,
    method: str = "both",
    primary_method: str = "auto",
    n_clusters: Optional[int] = None,
    k_min: int = 3,
    k_max: int = 7,
    batch: Optional[int] = None,
    random_state: int = 42,
    log_mlflow: bool = True,
) -> Dict[str, Any]:
    """
    Perform Supervised Clustering directly on TreeSHAP matrices (preserving SHAP scale).
    When method='both' (default), runs both K-Means and E-Means, aligns cluster IDs via
    Hungarian optimal matching, logs head-to-head comparison metrics, tags, tables, and
    plots to MLflow, and returns the selected primary clustering for downstream rules.
    """
    method_norm = method.lower().strip()
    if method_norm not in ("both", "kmeans", "emeans"):
        raise ValueError(f"Unsupported clustering method '{method}'. Choose 'both', 'kmeans', or 'emeans'.")

    primary_norm = primary_method.lower().strip()
    if primary_norm not in ("auto", "kmeans", "emeans"):
        raise ValueError(f"Unsupported primary_method '{primary_method}'. Choose 'auto', 'kmeans', or 'emeans'.")

    k_sweep_df: Optional[pd.DataFrame] = None
    if n_clusters is None:
        best_k, k_sweep_df = select_optimal_k(
            X_shap=X_shap_train,
            k_range=tuple(range(k_min, k_max + 1)),
            random_state=random_state,
            batch=batch,
            include_emeans=(method_norm == "both"),
        )
        chosen_k = best_k
    else:
        chosen_k = int(n_clusters)

    models_out: Dict[str, Any] = {}
    if method_norm in ("both", "kmeans"):
        models_out["kmeans"] = _run_single_clustering_method(
            algo="kmeans",
            chosen_k=chosen_k,
            X_shap_train=X_shap_train,
            X_shap_test=X_shap_test,
            y_train=y_train,
            y_test=y_test,
            batch=batch,
            random_state=random_state,
            log_mlflow=log_mlflow,
        )
    if method_norm in ("both", "emeans"):
        models_out["emeans"] = _run_single_clustering_method(
            algo="emeans",
            chosen_k=chosen_k,
            X_shap_train=X_shap_train,
            X_shap_test=X_shap_test,
            y_train=y_train,
            y_test=y_test,
            batch=batch,
            random_state=random_state,
            log_mlflow=log_mlflow,
        )

    comparison: Optional[Dict[str, Any]] = None
    if method_norm == "both":
        km_res = models_out["kmeans"]
        em_res = models_out["emeans"]
        comparison = align_and_compare_clusterings(
            labels_km_train=km_res["labels_train"],
            labels_em_train=em_res["labels_train"],
            em_model=em_res["model"],
            labels_km_test=km_res["labels_test"],
            X_shap_test=X_shap_test,
            km_train_metrics=km_res["train_metrics"],
            em_train_metrics=em_res["train_metrics"],
            km_test_metrics=km_res["test_metrics"],
            em_test_metrics=em_res["test_metrics"],
            log_to_mlflow=log_mlflow,
        )
        em_res["labels_train"] = comparison["aligned_em_train"]
        if comparison["aligned_em_test"] is not None:
            em_res["labels_test"] = comparison["aligned_em_test"]
        selected_method = comparison["winners"]["overall_winner"] if primary_norm == "auto" else primary_norm
    else:
        selected_method = method_norm

    primary_res = models_out[selected_method]
    labels_train = primary_res["labels_train"]
    labels_test = primary_res["labels_test"]

    # Alias selected primary clustering metrics under cluster_train_* / cluster_test_*
    train_metrics = {
        k.replace(f"{selected_method}_train_", "cluster_train_"): v
        for k, v in primary_res["train_metrics"].items()
        if k.startswith(f"{selected_method}_train_")
    }
    test_metrics = {
        k.replace(f"{selected_method}_test_", "cluster_test_"): v
        for k, v in primary_res["test_metrics"].items()
        if k.startswith(f"{selected_method}_test_")
    }
    if log_mlflow:
        log_active_metrics(train_metrics)
        if test_metrics:
            log_active_metrics(test_metrics)

    profiles_payload: Dict[str, Any] = {}
    for algo, res in models_out.items():
        tr_prof = build_cluster_profiles(
            X_shap=X_shap_train,
            X_domain=X_domain_train,
            y_target=y_train,
            labels=res["labels_train"],
        )
        te_prof = (
            build_cluster_profiles(
                X_shap=X_shap_test,
                X_domain=X_domain_test,
                y_target=y_test,
                labels=res["labels_test"],
            )
            if X_shap_test is not None and res["labels_test"] is not None
            else {}
        )
        res["train_profiles"] = tr_prof
        res["test_profiles"] = te_prof
        profiles_payload[algo] = {"train": tr_prof, "test": te_prof}

    if log_mlflow:
        log_active_params({
            "clustering_method": method_norm,
            "clustering_primary_method": selected_method,
            "clustering_n_clusters": chosen_k,
            "clustering_k_auto_selected": n_clusters is None,
            "clustering_batch_size": batch if batch else "full",
        })
        if k_sweep_df is not None:
            log_active_dict({"sweep": k_sweep_df.to_dict(orient="records")}, "clustering/k_selection_sweep.json")
        log_active_dict(profiles_payload, "clustering/cluster_profiles.json")

        _log_clustering_figures(
            k_sweep_df=k_sweep_df,
            X_shap_train=X_shap_train,
            labels_train=labels_train,
            y_train=y_train,
            method=selected_method,
        )
        if method_norm == "both":
            for algo, res in models_out.items():
                _plot_shap_drivers_heatmap(
                    X_shap_train=X_shap_train,
                    labels_train=res["labels_train"],
                    title=f"Mean SHAP Contribution by Cluster ({algo.upper()}, Top 15 Features)",
                    artifact_file=f"clustering/{algo}_shap_drivers_heatmap.png",
                )
            log_active_tags({
                "clustering_winner_silhouette": comparison["winners"]["winner_silhouette"],
                "clustering_winner_target_eta2": comparison["winners"]["winner_target_eta_squared"],
                "clustering_overall_winner": comparison["winners"]["overall_winner"],
                "clustering_selected_for_rules": selected_method,
            })
            _log_head_to_head_artifacts(
                km_res=models_out["kmeans"],
                em_res=models_out["emeans"],
                comparison=comparison,
                y_train=y_train,
                y_test=y_test,
                selected_method=selected_method,
            )

    logger.info(
        "Supervised Clustering (%s, selected=%s, k=%d) completed | primary_train_sil=%.4f, primary_train_eta2=%.4f",
        method_norm,
        selected_method,
        chosen_k,
        train_metrics.get("cluster_train_silhouette_score", float("nan")),
        train_metrics.get("cluster_train_target_eta_squared", float("nan")),
    )

    return {
        "model": primary_res["model"],
        "method": selected_method,
        "requested_method": method_norm,
        "n_clusters": chosen_k,
        "labels_train": labels_train,
        "labels_test": labels_test,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "k_sweep": k_sweep_df,
        "train_profiles": primary_res["train_profiles"],
        "test_profiles": primary_res["test_profiles"],
        "models": models_out,
        "comparison": comparison,
    }
