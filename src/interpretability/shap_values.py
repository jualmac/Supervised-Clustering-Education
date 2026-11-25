"""
TreeSHAP explainability module for EduMetric-KDD.
Computes exact SHAP values on the fitted regression pipeline and aggregates
one-hot encoded dummy contributions back to their parent domain features
while preserving Shapley additivity for downstream Supervised Clustering.
"""
########################################################################################################################
#
# LIBRARIES
#
########################################################################################################################
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.pipeline import Pipeline

# Ensure src/ is importable when executed directly
_SRC_DIR = str(Path(__file__).resolve().parent.parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from observability.mlflow_sevice import (
    log_active_dict,
    log_active_figure,
    log_active_metrics,
)
from pipelines.pipeline_encoding import LOW_CARDINALITY_CATEGORICAL_COLS
from util.util import configure_logging

logger = configure_logging(__name__)

########################################################################################################################
#
# FEATURE AGGREGATION & EXPLAINABILITY
#
########################################################################################################################
def aggregate_shap_to_original_features(
    shap_encoded_df: pd.DataFrame,
    original_features: Sequence[str],
    low_card_categorical_cols: Sequence[str] = LOW_CARDINALITY_CATEGORICAL_COLS,
) -> pd.DataFrame:
    """
    Sum one-hot encoded SHAP values back into their parent domain features so that
    each original column receives its exact coalition Shapley contribution.
    """
    orig_set = set(original_features)
    # Match longest parent name first to avoid prefix collisions (e.g. IN_QUADRA_ESPORTES vs _COBERTA)
    sorted_cat_cols = sorted(
        [c for c in low_card_categorical_cols if c in orig_set],
        key=len,
        reverse=True,
    )

    shap_orig = pd.DataFrame(0.0, index=shap_encoded_df.index, columns=list(original_features))
    for enc_col in shap_encoded_df.columns:
        if enc_col in orig_set:
            shap_orig[enc_col] += shap_encoded_df[enc_col].to_numpy(dtype=np.float64)
            continue

        matched_parent: Optional[str] = None
        for cat_col in sorted_cat_cols:
            if enc_col.startswith(f"{cat_col}_"):
                matched_parent = cat_col
                break

        if matched_parent is not None:
            shap_orig[matched_parent] += shap_encoded_df[enc_col].to_numpy(dtype=np.float64)
        else:
            logger.warning("Could not map encoded SHAP column '%s' to an original feature; keeping separately.", enc_col)
            shap_orig[enc_col] = shap_encoded_df[enc_col].to_numpy(dtype=np.float64)

    return shap_orig


def _transform_to_regressor_input(
    fitted_pipeline: Pipeline,
    X_data: pd.DataFrame,
) -> pd.DataFrame:
    """Apply all pipeline steps prior to 'regression' and preserve encoded column names."""
    transform_pipe = fitted_pipeline[:-1]
    transformed = transform_pipe.transform(X_data)
    if isinstance(transformed, pd.DataFrame):
        return transformed

    try:
        col_names = list(transform_pipe.get_feature_names_out())
    except Exception:
        col_names = [f"f_{i}" for i in range(transformed.shape[1])]
    return pd.DataFrame(transformed, index=X_data.index, columns=col_names)


def _compute_raw_tree_shap(
    regressor: Any,
    X_enc: pd.DataFrame,
) -> tuple[np.ndarray, float]:
    """
    Compute TreeSHAP values using shap.TreeExplainer, falling back to XGBoost's
    native exact TreeSHAP pred_contribs if needed.
    """
    if getattr(regressor, "device", "cpu") != "cpu":
        regressor.set_params(device="cpu")

    X_arr = X_enc.to_numpy(dtype=np.float64)
    try:
        explainer = shap.TreeExplainer(regressor)
        raw_shap = explainer.shap_values(X_arr)
        expected = explainer.expected_value
        if isinstance(expected, (np.ndarray, list)):
            base_val = float(np.asarray(expected).ravel()[0])
        else:
            base_val = float(expected)
        return np.asarray(raw_shap, dtype=np.float64), base_val
    except Exception as exc:
        logger.warning("shap.TreeExplainer hit '%s'; falling back to XGBoost native pred_contribs=True.", exc)
        booster = regressor.get_booster()
        dmat = xgb.DMatrix(X_arr, feature_names=list(X_enc.columns))
        contribs = booster.predict(dmat, pred_contribs=True)
        raw_shap = contribs[:, :-1].astype(np.float64)
        base_val = float(contribs[0, -1])
        return raw_shap, base_val


def make_shap(
    fitted_pipeline: Pipeline,
    X_data: pd.DataFrame,
    max_samples: Optional[int] = None,
    random_state: int = 42,
    log_to_mlflow: bool = True,
    prefix: str = "shap",
    generate_plots: bool = True,
) -> Dict[str, Any]:
    """
    Compute TreeSHAP explanations on X_data, aggregate one-hot dummy contributions to
    original domain features, verify Shapley additivity, and optionally log SHAP
    metrics, feature importance JSON, and summary plots to MLflow.
    """
    if max_samples is not None and max_samples > 0 and len(X_data) > max_samples:
        X_sample = X_data.sample(n=max_samples, random_state=random_state)
    else:
        X_sample = X_data

    X_enc = _transform_to_regressor_input(fitted_pipeline, X_sample)
    regressor = fitted_pipeline.named_steps["regression"]

    raw_shap_arr, base_val = _compute_raw_tree_shap(regressor, X_enc)
    shap_encoded_df = pd.DataFrame(raw_shap_arr, index=X_sample.index, columns=X_enc.columns)

    shap_original_df = aggregate_shap_to_original_features(
        shap_encoded_df=shap_encoded_df,
        original_features=list(X_sample.columns),
    )

    y_pred = np.asarray(regressor.predict(X_enc), dtype=np.float64)
    reconstructed = shap_original_df.sum(axis=1).to_numpy(dtype=np.float64) + base_val
    additivity_errors = np.abs(reconstructed - y_pred)
    max_additivity_error = float(np.max(additivity_errors))
    mean_additivity_error = float(np.mean(additivity_errors))

    mean_abs = shap_original_df.abs().mean(axis=0)
    total_abs = float(mean_abs.sum())
    importance_df = pd.DataFrame({
        "feature": mean_abs.index,
        "mean_abs_shap": mean_abs.to_numpy(dtype=np.float64),
        "mean_shap": shap_original_df.mean(axis=0).to_numpy(dtype=np.float64),
        "std_shap": shap_original_df.std(axis=0).to_numpy(dtype=np.float64),
        "importance_share": (mean_abs / total_abs).to_numpy(dtype=np.float64) if total_abs > 0 else 0.0,
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    n_active_features = int((importance_df["mean_abs_shap"] > 1e-6).sum())
    top1_share = float(importance_df["importance_share"].iloc[0]) if not importance_df.empty else 0.0
    top10_share = float(importance_df["importance_share"].head(10).sum()) if not importance_df.empty else 0.0

    metrics: Dict[str, float] = {
        f"{prefix}_base_value": base_val,
        f"{prefix}_additivity_max_error": max_additivity_error,
        f"{prefix}_additivity_mean_error": mean_additivity_error,
        f"{prefix}_top1_importance_share": top1_share,
        f"{prefix}_top10_importance_share": top10_share,
        f"{prefix}_n_active_features": float(n_active_features),
        f"{prefix}_n_samples": float(len(shap_original_df)),
    }

    if log_to_mlflow:
        log_active_metrics(metrics)
        log_active_dict(
            {
                "expected_value": base_val,
                "max_additivity_error": max_additivity_error,
                "n_samples": len(shap_original_df),
                "top_features": importance_df.head(30).to_dict(orient="records"),
            },
            f"{prefix}/{prefix}_feature_importance.json",
        )

        if generate_plots and len(shap_original_df) > 0:
            _log_shap_figures(
                shap_original_df=shap_original_df,
                X_sample=X_sample,
                importance_df=importance_df,
                prefix=prefix,
                random_state=random_state,
            )

    logger.info(
        "TreeSHAP (%s) completed on %d rows x %d features | base=%.4f | max_additivity_err=%.2e | top3=%s",
        prefix,
        shap_original_df.shape[0],
        shap_original_df.shape[1],
        base_val,
        max_additivity_error,
        list(importance_df["feature"].head(3)),
    )

    return {
        "shap_original_df": shap_original_df,
        "shap_encoded_df": shap_encoded_df,
        "expected_value": base_val,
        "importance_df": importance_df,
        "metrics": metrics,
    }


def _log_shap_figures(
    shap_original_df: pd.DataFrame,
    X_sample: pd.DataFrame,
    importance_df: pd.DataFrame,
    prefix: str,
    random_state: int = 42,
) -> None:
    """Render and log SHAP global bar chart and beeswarm summary plot to MLflow."""
    top20 = importance_df.head(20).iloc[::-1]
    fig_bar, ax_bar = plt.subplots(figsize=(10, 7))
    ax_bar.barh(top20["feature"], top20["mean_abs_shap"], color="#2b6cb0")
    ax_bar.set_xlabel("Mean |SHAP value| (impact on VL_NOTA_MEDIA)")
    ax_bar.set_title(f"Top 20 Feature Drivers ({prefix.upper()})")
    ax_bar.grid(axis="x", linestyle="--", alpha=0.4)
    fig_bar.tight_layout()
    log_active_figure(fig_bar, f"{prefix}/{prefix}_summary_bar.png")
    plt.close(fig_bar)

    max_plot_rows = min(5000, len(shap_original_df))
    rng = np.random.default_rng(random_state)
    if len(shap_original_df) > max_plot_rows:
        idx = rng.choice(len(shap_original_df), size=max_plot_rows, replace=False)
        shap_plot_df = shap_original_df.iloc[idx]
        X_plot_raw = X_sample.iloc[idx]
    else:
        shap_plot_df = shap_original_df
        X_plot_raw = X_sample

    common_cols = [c for c in shap_plot_df.columns if c in X_plot_raw.columns]
    X_plot_num = pd.DataFrame(index=X_plot_raw.index)
    for col in common_cols:
        X_plot_num[col] = pd.to_numeric(X_plot_raw[col], errors="coerce").to_numpy(
            dtype=np.float64, na_value=np.nan
        )

    plt.figure(figsize=(10, 8))
    shap.summary_plot(
        shap_plot_df[common_cols].to_numpy(dtype=np.float64),
        X_plot_num,
        max_display=20,
        show=False,
    )
    fig_bee = plt.gcf()
    fig_bee.tight_layout()
    log_active_figure(fig_bee, f"{prefix}/{prefix}_beeswarm.png")
    plt.close(fig_bee)
