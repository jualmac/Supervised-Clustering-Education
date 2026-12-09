"""
Multi-seed repetition utilities for EduMetric-KDD:
random seed generation, across-seed metric and SHAP importance aggregation,
and mean +/- std summary formatting for both full and clustering-only modes.
"""
########################################################################################################################
#
# LIBRARIES
#
########################################################################################################################
import math
import random
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

# Upper bound keeps generated 32-bit seeds well below 2**31 - 1 so downstream
# seed offsets (e.g., SkopeRules depth/cluster seed increments) never overflow.
_MAX_RANDOM_SEED = 1_000_000_000


########################################################################################################################
#
# SEED GENERATION & AGGREGATION
#
########################################################################################################################
def generate_random_seeds(n_repeats: int) -> List[int]:
    """
    Generate `n_repeats` distinct random positive integer seeds using OS entropy.
    """
    if n_repeats < 1:
        raise ValueError(f"n_repeats must be >= 1 (got {n_repeats}).")
    sys_rng = random.SystemRandom()
    return sys_rng.sample(range(1, _MAX_RANDOM_SEED), k=n_repeats)


def aggregate_seed_metrics(per_run_metrics: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """
    Compute mean, sample standard deviation (ddof=1 when n > 1, else 0.0),
    min, max, and count for every finite numeric metric across repeated seed runs.
    """
    all_keys: List[str] = []
    seen = set()
    for run_dict in per_run_metrics:
        for k in run_dict.keys():
            if k not in seen:
                seen.add(k)
                all_keys.append(k)

    aggregated: Dict[str, Dict[str, float]] = {}
    for key in all_keys:
        vals: List[float] = []
        for run_dict in per_run_metrics:
            raw = run_dict.get(key)
            if raw is not None:
                val = float(raw)
                if math.isfinite(val):
                    vals.append(val)
        if not vals:
            continue
        arr = np.asarray(vals, dtype=np.float64)
        mean_val = float(np.mean(arr))
        std_val = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
        aggregated[key] = {
            "mean": mean_val,
            "std": std_val,
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "n": float(len(arr)),
        }
    return aggregated


def flatten_aggregated_metrics_for_mlflow(
    agg_stats: Dict[str, Dict[str, float]],
) -> Dict[str, float]:
    """
    Flatten aggregated stats into MLflow-safe metric keys (`agg_<metric>_mean`, `agg_<metric>_std`).
    """
    flat: Dict[str, float] = {}
    for key, stats in agg_stats.items():
        flat[f"agg_{key}_mean"] = stats["mean"]
        flat[f"agg_{key}_std"] = stats["std"]
    return flat


def aggregate_shap_importance(importance_dfs: List[pd.DataFrame]) -> pd.DataFrame:
    """
    Aggregate per-seed TreeSHAP feature importance tables into across-seed
    mean and sample standard deviation (`mean_abs_shap_mean`, `mean_abs_shap_std`).
    """
    valid_dfs = [df for df in importance_dfs if df is not None and not df.empty]
    if not valid_dfs:
        return pd.DataFrame(
            columns=[
                "feature",
                "mean_abs_shap_mean",
                "mean_abs_shap_std",
                "importance_share_mean",
                "importance_share_std",
            ]
        )

    concat_df = pd.concat(valid_dfs, axis=0, ignore_index=True)
    records: List[Dict[str, Any]] = []
    for feature, grp in concat_df.groupby("feature", sort=False):
        abs_arr = grp["mean_abs_shap"].to_numpy(dtype=np.float64)
        share_arr = grp["importance_share"].to_numpy(dtype=np.float64)
        records.append(
            {
                "feature": str(feature),
                "mean_abs_shap_mean": float(np.mean(abs_arr)),
                "mean_abs_shap_std": float(np.std(abs_arr, ddof=1)) if len(abs_arr) > 1 else 0.0,
                "importance_share_mean": float(np.mean(share_arr)),
                "importance_share_std": float(np.std(share_arr, ddof=1)) if len(share_arr) > 1 else 0.0,
            }
        )

    return (
        pd.DataFrame(records)
        .sort_values("mean_abs_shap_mean", ascending=False)
        .reset_index(drop=True)
    )


########################################################################################################################
#
# SUMMARY FORMATTING
#
########################################################################################################################
def _fmt_stat(
    agg_stats: Dict[str, Dict[str, float]],
    key: str,
    decimals: int = 4,
) -> str:
    stats = agg_stats.get(key)
    if stats is None:
        return "nan +/- nan"
    return f"{stats['mean']:.{decimals}f} +/- {stats['std']:.{decimals}f}"


def _fmt_constant_or_stat(
    agg_stats: Dict[str, Dict[str, float]],
    key: str,
    decimals: int = 2,
) -> str:
    stats = agg_stats.get(key)
    if stats is None:
        return "nan"
    if stats["std"] == 0.0 and float(stats["mean"]).is_integer():
        return str(int(round(stats["mean"])))
    return f"{stats['mean']:.{decimals}f} +/- {stats['std']:.{decimals}f}"


def format_multiseed_summary(
    mode: str,
    seeds: List[int],
    total_rows: int,
    selected_cols: List[str],
    dropped_cols: List[str],
    algorithm: str,
    agg_stats: Dict[str, Dict[str, float]],
    cv_splits: int = 5,
    agg_shap_df: Optional[pd.DataFrame] = None,
) -> List[str]:
    """
    Format the final multi-seed evaluation summary reporting all metrics as `mean +/- std`.
    """
    header = (
        f"--- Aggregated Baseline Clustering Evaluation (Unsupervised, N={len(seeds)} Seeds) ---"
        if mode == "clustering-only"
        else f"--- Aggregated Model Evaluation (N={len(seeds)} Seeds) ---"
    )

    dataset_line = (
        f"Dataset: {total_rows:,} rows "
        f"(Train={_fmt_stat(agg_stats, 'train_rows', 1)}, Test={_fmt_stat(agg_stats, 'test_rows', 1)}) | "
        f"Active Features={len(selected_cols)}"
    )
    if mode == "clustering-only" and "n_encoded_features" in agg_stats:
        dataset_line += f" -> Encoded Dims={_fmt_constant_or_stat(agg_stats, 'n_encoded_features', 1)}"
    if dropped_cols:
        dataset_line += f" | Deactivated={dropped_cols}"

    lines: List[str] = [
        header,
        f"Seeds (n={len(seeds)}): {seeds}",
        dataset_line,
    ]

    if mode != "clustering-only":
        lines.append(
            f"Baseline Test RMSE: {_fmt_stat(agg_stats, 'baseline_test_rmse', 4)} | "
            f"XGBoost Test RMSE: {_fmt_stat(agg_stats, 'test_rmse', 4)} | "
            f"MAE: {_fmt_stat(agg_stats, 'test_mae', 4)} | "
            f"MedAE: {_fmt_stat(agg_stats, 'test_medae', 4)} | "
            f"MAPE: {_fmt_stat(agg_stats, 'test_mape', 4)} | "
            f"R2: {_fmt_stat(agg_stats, 'test_r2', 4)}"
        )
        if "cv_rmse_mean" in agg_stats:
            lines.append(
                f"GroupKFold ({cv_splits}-fold) CV RMSE: {_fmt_stat(agg_stats, 'cv_rmse_mean', 4)} | "
                f"CV MAE: {_fmt_stat(agg_stats, 'cv_mae_mean', 4)} | "
                f"CV R2: {_fmt_stat(agg_stats, 'cv_r2_mean', 4)}"
            )
        if agg_shap_df is not None and not agg_shap_df.empty:
            top5 = agg_shap_df.head(5)
            lines.append(
                "Top 5 SHAP Drivers: "
                + ", ".join(
                    f"{r.feature} ({r.mean_abs_shap_mean:.4f} +/- {r.mean_abs_shap_std:.4f})"
                    for r in top5.itertuples()
                )
            )

    k_display = _fmt_constant_or_stat(agg_stats, "n_clusters", 2)
    lines.append(
        f"Clustering ({algorithm}, k={k_display}): "
        f"Train Sil={_fmt_stat(agg_stats, 'cluster_train_silhouette_score', 4)}, "
        f"CH={_fmt_stat(agg_stats, 'cluster_train_calinski_harabasz_score', 1)}, "
        f"DB={_fmt_stat(agg_stats, 'cluster_train_davies_bouldin_score', 4)}, "
        f"Eta2={_fmt_stat(agg_stats, 'cluster_train_target_eta_squared', 4)}"
    )
    if "cluster_test_silhouette_score" in agg_stats:
        lines.append(
            f"Clustering Test: Sil={_fmt_stat(agg_stats, 'cluster_test_silhouette_score', 4)}, "
            f"DB={_fmt_stat(agg_stats, 'cluster_test_davies_bouldin_score', 4)}, "
            f"Eta2={_fmt_stat(agg_stats, 'cluster_test_target_eta_squared', 4)}, "
            f"Spread={_fmt_stat(agg_stats, 'cluster_test_target_cluster_spread', 4)}"
        )
    if "rules_total_count" in agg_stats:
        lines.append(
            f"SkopeRules: Rules={_fmt_stat(agg_stats, 'rules_total_count', 2)} across "
            f"{_fmt_stat(agg_stats, 'rules_clusters_with_rules', 2)}/{k_display} clusters | "
            f"Train Prec={_fmt_stat(agg_stats, 'rules_train_mean_precision', 3)}, "
            f"Lift={_fmt_stat(agg_stats, 'rules_train_mean_lift', 2)} | "
            f"Test Prec={_fmt_stat(agg_stats, 'rules_test_mean_precision', 3)}, "
            f"Lift={_fmt_stat(agg_stats, 'rules_test_mean_lift', 2)}"
        )

    return lines


def build_multiseed_markdown_report(
    summary_lines: List[str],
    seeds: List[int],
    agg_stats: Dict[str, Dict[str, float]],
) -> str:
    """
    Build a detailed Markdown report with per-run seeds and a full `mean +/- std` table
    for logging to MLflow (`run_summary.md`).
    """
    md_lines: List[str] = [
        "# Multi-Seed Aggregated Evaluation Summary",
        "",
        *[f"- {line}" for line in summary_lines[1:]],
        "",
        "## Seed Schedule",
        "",
        *[f"- **Run {idx}:** `seed={seed}`" for idx, seed in enumerate(seeds, start=1)],
        "",
        "## Aggregated Metrics (`mean +/- std`)",
        "",
        "| Metric | Mean +/- Std | Min | Max | N |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for key, stats in agg_stats.items():
        md_lines.append(
            f"| `{key}` | {stats['mean']:.4f} +/- {stats['std']:.4f} | "
            f"{stats['min']:.4f} | {stats['max']:.4f} | {int(stats['n'])} |"
        )
    md_lines.append("")
    return "\n".join(md_lines)
