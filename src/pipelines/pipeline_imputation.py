"""
Leak-free domain-scale imputation pipeline for EduMetric-KDD.
Produces clean, original-unit DataFrames with zero NaNs for cluster profiling
and SkopeRules rule extraction, while fitting strictly on training data.
"""
########################################################################################################################
#
# LIBRARIES
#
########################################################################################################################
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer

# Ensure src/ is importable when executed directly
_SRC_DIR = str(Path(__file__).resolve().parent.parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from observability.mlflow_sevice import log_active_metrics
from pipelines.pipeline_encoding import ALL_CATEGORICAL_COLS, NUMERICAL_COLS
from util.util import configure_logging

logger = configure_logging(__name__)

########################################################################################################################
#
# HELPERS & TRANSFORMER
#
########################################################################################################################
def sanitize_nullable_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert pandas nullable Int64/Float64/boolean columns (carrying pd.NA) into
    standard float64 with np.nan while preserving the original index and columns.
    """
    df_out = pd.DataFrame(index=df.index)
    for col in df.columns:
        series = pd.to_numeric(df[col], errors="coerce")
        df_out[col] = series.to_numpy(dtype=np.float64, na_value=np.nan)
    return df_out


class FeatureDomainImputer(BaseEstimator, TransformerMixin):
    """
    Domain-scale imputer that fits median imputation on numerical features and
    most-frequent imputation (with -1 fallback) on categorical features using
    training data only, returning a pandas DataFrame in original domain units.
    """

    def fit(self, X: pd.DataFrame, y=None):
        df_clean = sanitize_nullable_dtypes(X)
        self.columns_ = list(df_clean.columns)
        cat_set = set(ALL_CATEGORICAL_COLS)
        num_set = set(NUMERICAL_COLS)

        self.cat_cols_ = [c for c in self.columns_ if c in cat_set]
        self.num_cols_ = [
            c for c in self.columns_ if c in num_set or c not in cat_set
        ]

        self.num_imputer_: Optional[SimpleImputer] = None
        if self.num_cols_:
            self.num_imputer_ = SimpleImputer(strategy="median")
            self.num_imputer_.fit(df_clean[self.num_cols_].to_numpy(dtype=np.float64))

        self.cat_fill_values_: dict[str, float] = {}
        for col in self.cat_cols_:
            modes = df_clean[col].dropna().mode()
            self.cat_fill_values_[col] = float(modes.iloc[0]) if not modes.empty else -1.0

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df_clean = sanitize_nullable_dtypes(X)
        df_out = df_clean.copy()

        if self.num_cols_ and self.num_imputer_ is not None:
            imputed_num = self.num_imputer_.transform(
                df_clean[self.num_cols_].to_numpy(dtype=np.float64)
            )
            for idx, col in enumerate(self.num_cols_):
                df_out[col] = imputed_num[:, idx]

        for col in self.cat_cols_:
            if col in df_out.columns:
                df_out[col] = df_out[col].fillna(self.cat_fill_values_[col]).round(0)

        return df_out


########################################################################################################################
#
# PIPELINE FUNCTION
#
########################################################################################################################
def run_feature_imputation(
    X_train: pd.DataFrame,
    X_test: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], FeatureDomainImputer]:
    """
    Fit FeatureDomainImputer strictly on X_train and transform X_train (and X_test if given).
    Logs missing-cell diagnostics to the active MLflow run.
    """
    train_missing_before = int(X_train.isna().sum().sum())
    imputer = FeatureDomainImputer()
    X_train_imp = imputer.fit_transform(X_train)

    metrics: dict[str, int] = {
        "train_missing_cells_before": train_missing_before,
        "train_missing_cells_after": int(X_train_imp.isna().sum().sum()),
    }

    X_test_imp: Optional[pd.DataFrame] = None
    if X_test is not None:
        test_missing_before = int(X_test.isna().sum().sum())
        X_test_imp = imputer.transform(X_test)
        metrics["test_missing_cells_before"] = test_missing_before
        metrics["test_missing_cells_after"] = int(X_test_imp.isna().sum().sum())

    log_active_metrics(metrics)
    logger.info(
        "Domain imputation completed: train missing %d -> %d%s.",
        metrics["train_missing_cells_before"],
        metrics["train_missing_cells_after"],
        f", test missing {metrics['test_missing_cells_before']} -> {metrics['test_missing_cells_after']}"
        if X_test is not None
        else "",
    )
    return X_train_imp, X_test_imp, imputer
