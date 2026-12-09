"""
Unit tests for domain-scale imputation (`pipeline_imputation.py`) and
leak-free feature encoding (`pipeline_encoding.py`).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone

from edumetric_kdd.pipelines.pipeline_data import run_train_test_split
from edumetric_kdd.pipelines.pipeline_encoding import (
    ACTIVE_FEATURES,
    FEATURES_CONFIG_PATH,
    FrequencyEncoder,
    HIGH_CARDINALITY_COLS,
    LOW_CARDINALITY_CATEGORICAL_COLS,
    NUMERICAL_COLS,
    NullableNumericCaster,
    load_feature_config,
    run_encoding_pipeline,
    run_enconding_pipeline,
)
from edumetric_kdd.pipelines.pipeline_imputation import run_feature_imputation, sanitize_nullable_dtypes


def test_nullable_dtype_sanitization_and_domain_imputer(synthetic_modeling_df: pd.DataFrame) -> None:
    """Verify nullable Int64/pd.NA sanitization and leak-free train-only domain imputation."""
    X_tr, X_te, _, _ = run_train_test_split(synthetic_modeling_df, test_size=0.2, random_state=42)
    X_tr = X_tr.set_index(["CO_ENTIDADE", "NU_ANO_CENSO"])
    X_te = X_te.set_index(["CO_ENTIDADE", "NU_ANO_CENSO"])

    assert X_tr.isna().sum().sum() > 0
    assert X_te.isna().sum().sum() > 0

    sanitized = sanitize_nullable_dtypes(X_tr)
    assert all(dtype == np.float64 for dtype in sanitized.dtypes)
    assert sanitized.index.equals(X_tr.index)

    X_tr_imp, X_te_imp, imputer = run_feature_imputation(X_tr, X_te)
    assert X_tr_imp.isna().sum().sum() == 0
    assert X_te_imp is not None and X_te_imp.isna().sum().sum() == 0
    assert list(X_tr_imp.columns) == list(X_tr.columns)
    assert X_tr_imp.index.equals(X_tr.index)
    assert X_te_imp.index.equals(X_te.index)

    # Verify imputer uses training statistics rather than test-set extremes
    X_te_extreme = X_te.copy()
    X_te_extreme["QT_DIAS_LETIVOS"] = np.nan
    X_te_extreme_imp = imputer.transform(X_te_extreme)
    assert np.allclose(
        X_te_extreme_imp["QT_DIAS_LETIVOS"],
        float(X_tr["QT_DIAS_LETIVOS"].median()),
    )


def test_frequency_encoder_and_encoding_pipeline(synthetic_modeling_df: pd.DataFrame) -> None:
    """Verify FrequencyEncoder unseen-value handling, clone compatibility, and ColumnTransformer output."""
    assert run_enconding_pipeline is run_encoding_pipeline

    X_tr, X_te, y_tr, _ = run_train_test_split(synthetic_modeling_df, test_size=0.2, random_state=42)
    X_tr = X_tr.set_index(["CO_ENTIDADE", "NU_ANO_CENSO"])
    X_te = X_te.set_index(["CO_ENTIDADE", "NU_ANO_CENSO"])

    # Standalone FrequencyEncoder check
    fe = FrequencyEncoder().fit(X_tr[["CO_MUNICIPIO", "CO_DISTRITO"]])
    te_modified = X_te[["CO_MUNICIPIO", "CO_DISTRITO"]].copy()
    te_modified.iloc[0, 0] = 99999999  # unseen municipality
    transformed_fe = fe.transform(te_modified)
    assert transformed_fe.shape == (len(te_modified), 2)
    assert transformed_fe[0, 0] == 0.0

    # NullableNumericCaster check
    caster = NullableNumericCaster().fit(X_tr[["IN_BANDA_LARGA"]])
    casted = caster.transform(X_tr[["IN_BANDA_LARGA"]])
    assert casted.dtype == np.float64

    # Full ColumnTransformer + clone check
    preprocessor = run_encoding_pipeline(columns=list(X_tr.columns), target_column="VL_NOTA_MEDIA")
    prep_clone = clone(preprocessor)
    X_tr_enc = prep_clone.fit_transform(X_tr, y_tr)
    X_te_enc = prep_clone.transform(X_te)

    assert isinstance(X_tr_enc, pd.DataFrame)
    assert isinstance(X_te_enc, pd.DataFrame)
    assert list(X_tr_enc.columns) == list(X_te_enc.columns)
    assert X_tr_enc.shape[1] < 150
    assert "AFD_FUN_AF_CAT_1" in X_tr_enc.columns
    assert not X_tr_enc.isna().any().any()
    assert not X_te_enc.isna().any().any()


def test_feature_config_loading_and_deactivation(tmp_path: Path) -> None:
    """Verify features.toml loads expected groups and supports commenting out features."""
    assert FEATURES_CONFIG_PATH.is_file()
    loaded_default = load_feature_config(FEATURES_CONFIG_PATH)
    assert HIGH_CARDINALITY_COLS == loaded_default["high_cardinality"]
    assert LOW_CARDINALITY_CATEGORICAL_COLS == loaded_default["low_cardinality_categorical"]
    assert NUMERICAL_COLS == loaded_default["numerical"]
    assert ACTIVE_FEATURES == HIGH_CARDINALITY_COLS + LOW_CARDINALITY_CATEGORICAL_COLS + NUMERICAL_COLS
    assert len(ACTIVE_FEATURES) > 0

    custom_cfg = tmp_path / "features.toml"
    custom_cfg.write_text(
        '[features]\n'
        'high_cardinality = ["CO_MUNICIPIO"]\n'
        'low_cardinality_categorical = [\n'
        '    # "CO_REGIAO",\n'
        '    "CO_UF",\n'
        ']\n'
        'numerical = ["QT_SALAS_UTILIZADAS"]\n',
        encoding="utf-8",
    )
    loaded = load_feature_config(custom_cfg)
    assert loaded["high_cardinality"] == ["CO_MUNICIPIO"]
    assert loaded["low_cardinality_categorical"] == ["CO_UF"]
    assert "CO_REGIAO" not in loaded["low_cardinality_categorical"]
    assert loaded["numerical"] == ["QT_SALAS_UTILIZADAS"]
