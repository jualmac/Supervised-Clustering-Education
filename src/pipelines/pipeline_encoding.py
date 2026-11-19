"""
Main pipeline for sklean style of enconding for the dataset before going for the training;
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
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

########################################################################################################################
#
# FUNCTION
#
########################################################################################################################
def enconding_pipeline(
    columns: list,
    target_column: Optional[str] = None
) -> ColumnTransformer:
    """
    """
    # Define columns types;
    columns_list: type[list] = columns 
    categorical_cols: list[str] = ['a']
    numerical_cols: list[str] = ['a']

    # Define both Pipelines;
    categorical_pipeline = Pipeline(
        ('imputer', SimpleImputer(strategy='median'))
        ('scaler', StandardScaler())
    )
    
    numerical_pipeline = Pipeline(
        ('imputer', SimpleImputer(strategy='constant'))
        ('scaler', OneHotEncoder(sparse_output=False, handle_unknown='ignore'))
    )

    # Create ColumnTransformer;
    preprocessor = ColumnTransformer([
        ("numerical", numerical_pipeline, numerical_cols),
        ("categorical",  categorical_pipeline, categorical_cols),
        ], remainder="passthrough", verbose_feature_names_out=False)
    preprocessor.set_output(transform="pandas")
    return preprocessor