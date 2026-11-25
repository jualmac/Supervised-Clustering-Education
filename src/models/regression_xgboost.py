"""
XGBoost regression modeling, GroupKFold cross-validation, Optuna hyperparameter
tuning, and comprehensive regression metric evaluation for EduMetric-KDD.
"""
########################################################################################################################
#
# LIBRARIES
#
########################################################################################################################
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import optuna
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.metrics import (
    explained_variance_score,
    max_error,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

# Ensure src/ is importable when executed directly
_SRC_DIR = str(Path(__file__).resolve().parent.parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from observability.mlflow_sevice import (
    log_active_dict,
    log_active_metrics,
    log_active_params,
)
from util.util import configure_logging, get_device_config

logger = configure_logging(__name__)

########################################################################################################################
#
# MODEL FACTORY & EVALUATION
#
########################################################################################################################
DEFAULT_XGB_PARAMS: Dict[str, Any] = {
    "n_estimators": 400,
    "learning_rate": 0.05,
    "max_depth": 6,
    "min_child_weight": 5,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "objective": "reg:squarederror",
}


def make_regressor(
    params: Optional[Dict[str, Any]] = None,
    random_state: int = 42,
    n_jobs: int = -1,
    mode: str = "CPU",
) -> XGBRegressor:
    """
    Instantiate an XGBRegressor with default or tuned hyperparameters and
    hardware device configuration.
    """
    device_cfg = get_device_config(mode=mode, model_type="xgboost")
    model_params: Dict[str, Any] = {
        **DEFAULT_XGB_PARAMS,
        **device_cfg,
        "random_state": random_state,
        "n_jobs": n_jobs,
    }
    if params:
        model_params.update(params)
    return XGBRegressor(**model_params)


def _predict_pipeline_safe(fitted_pipeline: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Predict safely on CPU DataFrames even if the XGBRegressor was trained on CUDA."""
    reg = fitted_pipeline.named_steps.get("regression")
    if reg is not None and getattr(reg, "device", "cpu") != "cpu":
        reg.set_params(device="cpu")
    return np.asarray(fitted_pipeline.predict(X), dtype=np.float64)


def evaluate_regression(
    y_true: Union[pd.Series, np.ndarray],
    y_pred: np.ndarray,
    prefix: str = "",
    log_to_mlflow: bool = True,
) -> Dict[str, float]:
    """
    Compute standard regression evaluation metrics (RMSE, MSE, MAE, MedAE, MAPE,
    R2, Explained Variance, Max Error, Pearson r) and optionally log to MLflow.
    """
    y_true_arr = np.asarray(y_true, dtype=np.float64)
    y_pred_arr = np.asarray(y_pred, dtype=np.float64)

    if np.std(y_true_arr) > 0 and np.std(y_pred_arr) > 0:
        pearson_r = float(np.corrcoef(y_true_arr, y_pred_arr)[0, 1])
    else:
        pearson_r = 0.0

    metrics: Dict[str, float] = {
        f"{prefix}rmse": float(root_mean_squared_error(y_true_arr, y_pred_arr)),
        f"{prefix}mse": float(mean_squared_error(y_true_arr, y_pred_arr)),
        f"{prefix}mae": float(mean_absolute_error(y_true_arr, y_pred_arr)),
        f"{prefix}medae": float(median_absolute_error(y_true_arr, y_pred_arr)),
        f"{prefix}mape": float(mean_absolute_percentage_error(y_true_arr, y_pred_arr)),
        f"{prefix}r2": float(r2_score(y_true_arr, y_pred_arr)),
        f"{prefix}explained_variance": float(explained_variance_score(y_true_arr, y_pred_arr)),
        f"{prefix}max_error": float(max_error(y_true_arr, y_pred_arr)),
        f"{prefix}pearson_r": pearson_r,
    }

    if log_to_mlflow:
        log_active_metrics(metrics)

    return metrics


def cross_validate_regressor(
    pipeline_template: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    groups: Union[pd.Series, np.ndarray],
    n_splits: int = 5,
    log_to_mlflow: bool = True,
) -> Dict[str, float]:
    """
    Run leak-free GroupKFold cross-validation by cloning the full pipeline
    (preprocessing + optional feature selection + regressor) inside every fold.
    """
    gkf = GroupKFold(n_splits=n_splits)
    fold_metrics: list[Dict[str, float]] = []

    for fold_idx, (tr_idx, val_idx) in enumerate(gkf.split(X, y, groups=groups), start=1):
        X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]

        fold_pipe = clone(pipeline_template)
        fold_pipe.fit(X_tr, y_tr)
        y_val_pred = _predict_pipeline_safe(fold_pipe, X_val)
        m = evaluate_regression(y_val, y_val_pred, prefix="", log_to_mlflow=False)
        fold_metrics.append(m)
        logger.debug(
            "GroupKFold fold %d/%d: RMSE=%.4f, R2=%.4f, MAE=%.4f",
            fold_idx,
            n_splits,
            m["rmse"],
            m["r2"],
            m["mae"],
        )

    df_folds = pd.DataFrame(fold_metrics)
    cv_summary: Dict[str, float] = {}
    for metric_col in df_folds.columns:
        cv_summary[f"cv_{metric_col}_mean"] = float(df_folds[metric_col].mean())
        cv_summary[f"cv_{metric_col}_std"] = float(df_folds[metric_col].std(ddof=0))

    if log_to_mlflow:
        log_active_metrics(cv_summary)

    logger.info(
        "GroupKFold (%d-fold) CV completed: RMSE=%.4f +/- %.4f | MAE=%.4f +/- %.4f | R2=%.4f +/- %.4f",
        n_splits,
        cv_summary["cv_rmse_mean"],
        cv_summary["cv_rmse_std"],
        cv_summary["cv_mae_mean"],
        cv_summary["cv_mae_std"],
        cv_summary["cv_r2_mean"],
        cv_summary["cv_r2_std"],
    )
    return cv_summary


def tune_regressor(
    preprocessor: ColumnTransformer,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    groups: Union[pd.Series, np.ndarray],
    n_trials: int = 15,
    cv_splits: int = 5,
    random_state: int = 42,
    n_jobs: int = -1,
    mode: str = "CPU",
    use_feature_selection: bool = False,
    n_features: int = 50,
    log_to_mlflow: bool = True,
) -> Dict[str, Any]:
    """
    Tune XGBRegressor hyperparameters via Optuna TPE sampler using leak-free
    GroupKFold cross-validation minimizing mean fold RMSE.
    """
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    trial_records: list[Dict[str, Any]] = []

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 700, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            "max_depth": trial.suggest_int("max_depth", 4, 9),
            "min_child_weight": trial.suggest_int("min_child_weight", 2, 20),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
        }

        steps: list[tuple[str, Any]] = [("preprocessor", clone(preprocessor))]
        if use_feature_selection:
            steps.append(("feature_selection", SelectKBest(score_func=f_regression, k=n_features)))
        steps.append(("regression", make_regressor(params=params, random_state=random_state, n_jobs=n_jobs, mode=mode)))
        pipe_template = Pipeline(steps)

        cv_res = cross_validate_regressor(
            pipeline_template=pipe_template,
            X=X_train,
            y=y_train,
            groups=groups,
            n_splits=cv_splits,
            log_to_mlflow=False,
        )
        mean_rmse = cv_res["cv_rmse_mean"]
        trial_records.append(
            {
                "trial": int(trial.number),
                "cv_rmse_mean": mean_rmse,
                "cv_r2_mean": cv_res["cv_r2_mean"],
                "params": params,
            }
        )
        logger.info(
            "Optuna trial %d/%d: CV RMSE=%.4f, CV R2=%.4f",
            trial.number + 1,
            n_trials,
            mean_rmse,
            cv_res["cv_r2_mean"],
        )
        return mean_rmse

    sampler = optuna.samplers.TPESampler(seed=random_state)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials)

    best_params = dict(study.best_params)
    best_rmse = float(study.best_value)

    if log_to_mlflow:
        log_active_metrics({"optuna_best_cv_rmse": best_rmse, "optuna_n_trials": n_trials})
        log_active_params({f"best_xgb_{k}": v for k, v in best_params.items()})
        log_active_dict({"best_cv_rmse": best_rmse, "trials": trial_records}, "regression/optuna_trials.json")

    logger.info("Optuna tuning finished: best CV RMSE=%.4f with params=%s", best_rmse, best_params)
    return best_params
