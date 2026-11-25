"""
Interpretability pipelines for EduMetric-KDD:
1. TreeSHAP explainability over the fitted regression pipeline.
2. SkopeRules Apriori-style logical rule extraction over Supervised SHAP Clusters.
"""
########################################################################################################################
#
# LIBRARIES
#
########################################################################################################################
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

# Ensure src/ is importable when executed directly
_SRC_DIR = str(Path(__file__).resolve().parent.parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from interpretability.shap_values import make_shap
from interpretability.skrope_rules import extract_cluster_rules
from util.util import configure_logging

logger = configure_logging(__name__)

########################################################################################################################
#
# PIPELINE FUNCTIONS
#
########################################################################################################################
def run_interpretability_pipeline(
    regression_pipeline: Pipeline,
    X_train: pd.DataFrame,
    X_test: Optional[pd.DataFrame] = None,
    max_samples: Optional[int] = None,
    random_state: int = 42,
    log_mlflow: bool = True,
) -> Dict[str, Any]:
    """
    Compute aggregated domain-feature TreeSHAP explanations on X_train (and X_test)
    from the fitted regression pipeline and log SHAP metrics & plots to MLflow.
    """
    logger.info("Computing TreeSHAP explanations on training data (%d rows)...", len(X_train))
    train_shap_res = make_shap(
        fitted_pipeline=regression_pipeline,
        X_data=X_train,
        max_samples=max_samples,
        random_state=random_state,
        log_to_mlflow=log_mlflow,
        prefix="shap_train",
        generate_plots=True,
    )

    test_shap_res: Optional[Dict[str, Any]] = None
    if X_test is not None and len(X_test) > 0:
        logger.info("Computing TreeSHAP explanations on test data (%d rows)...", len(X_test))
        test_shap_res = make_shap(
            fitted_pipeline=regression_pipeline,
            X_data=X_test,
            max_samples=max_samples,
            random_state=random_state,
            log_to_mlflow=log_mlflow,
            prefix="shap_test",
            generate_plots=False,
        )

    return {
        "shap_train": train_shap_res["shap_original_df"],
        "shap_test": test_shap_res["shap_original_df"] if test_shap_res is not None else None,
        "expected_value": train_shap_res["expected_value"],
        "importance_df": train_shap_res["importance_df"],
        "train_metrics": train_shap_res["metrics"],
        "test_metrics": test_shap_res["metrics"] if test_shap_res is not None else {},
    }


def run_skrope_pipeline(
    X_train_domain: pd.DataFrame,
    labels_train: np.ndarray,
    X_test_domain: Optional[pd.DataFrame] = None,
    labels_test: Optional[np.ndarray] = None,
    precision_min: float = 0.50,
    recall_min: float = 0.05,
    n_estimators: int = 30,
    max_rules: int = 10,
    random_state: int = 42,
    log_mlflow: bool = True,
) -> Dict[str, Any]:
    """
    Extract interpretable Apriori-style rules describing each Supervised SHAP Cluster
    in original domain units and evaluate rule precision, recall, F1, and lift on train & test.
    """
    logger.info("Extracting SkopeRules across %d discovered clusters...", len(np.unique(labels_train)))
    return extract_cluster_rules(
        X_train_domain=X_train_domain,
        labels_train=labels_train,
        X_test_domain=X_test_domain,
        labels_test=labels_test,
        precision_min=precision_min,
        recall_min=recall_min,
        n_estimators=n_estimators,
        max_rules=max_rules,
        random_state=random_state,
        log_to_mlflow=log_mlflow,
    )
