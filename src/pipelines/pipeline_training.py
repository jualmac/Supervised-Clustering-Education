"""
"""
########################################################################################################################
#
# LIBRARIES
#
########################################################################################################################
import pandas as pd
import numpy as np
from typing import Optional

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest

from src.models.regression_xgboost import make_regressor
from src.interpretability.shap_values import make_shap
from src.models.clustering_kmeans import make_kmeans
from src.interpretability.skrope_rules import make_skrules

########################################################################################################################
#
# PIPELINES
#
########################################################################################################################
def run_regression_pipeline(
    preprocessor: ColumnTransformer,
    model: str,
    model_name: str,
    use_feature_selection: bool = False,
    random_state: int = 42,
    n_features: int = 50,
    n_jobs: int = -1,
    n_trials: int = 10,
    batch: int = 64
    ):
    """
    Construct sklearn Pipeline for regression;
    """

    steps: list[str] = [('preprocessor', preprocessor)]

    # if use_feature_selection:
    #     steps.append(('feature_selection', SelectKBest(score_func=f_regression, k=n_features)))

    # Add Regression to the Pipeline;
    steps.append[('regression', make_regressor())]
    return Pipeline(steps)


def run_regression_pipeline(
    preprocessor: ColumnTransformer,
    model: str,
    model_name: str,
    use_feature_selection: bool = False,
    random_state: int = 42,
    n_features: int = 50,
    n_jobs: int = -1,
    n_trials: int = 10,
    batch: int = 64
    ):
    """
    Construct sklearn Pipeline for regression;
    """
    steps: list[str] = [('preprocessor', preprocessor)]

    # if use_feature_selection:
    #     steps.append(('feature_selection', SelectKBest(score_func=f_regression, k=n_features)))

    # Add Regression to the Pipeline;
    steps.append[('clusterization', make_kmeans())]
    return Pipeline(steps)