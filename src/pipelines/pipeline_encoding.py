"""
Scikit-learn feature encoding pipeline for EduMetric-KDD.
Handles pandas nullable dtypes, median/constant imputation, frequency encoding
for high-cardinality geographic identifiers, and one-hot encoding for low-cardinality
categorical features.
"""
########################################################################################################################
#
# LIBRARIES
#
########################################################################################################################
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

########################################################################################################################
#
# FEATURE GROUPS
#
########################################################################################################################
HIGH_CARDINALITY_COLS: list[str] = [
    "CO_MUNICIPIO",
    "CO_DISTRITO",
]

LOW_CARDINALITY_CATEGORICAL_COLS: list[str] = [
    "CO_REGIAO",
    "CO_UF",
    "TP_DEPENDENCIA",
    "TP_LOCALIZACAO",
    "TP_LOCALIZACAO_DIFERENCIADA",
    "TP_RESPONSAVEL_REGULAMENTACAO",
    "IN_LOCAL_FUNC_PREDIO_ESCOLAR",
    "TP_OCUPACAO_PREDIO_ESCOLAR",
    "IN_PREDIO_COMPARTILHADO",
    "IN_AGUA_POTAVEL",
    "IN_AGUA_REDE_PUBLICA",
    "IN_ENERGIA_REDE_PUBLICA",
    "IN_ESGOTO_REDE_PUBLICA",
    "IN_LIXO_SERVICO_COLETA",
    "IN_LABORATORIO_CIENCIAS",
    "IN_LABORATORIO_INFORMATICA",
    "IN_QUADRA_ESPORTES",
    "IN_QUADRA_ESPORTES_COBERTA",
    "IN_SALA_ATENDIMENTO_ESPECIAL",
    "IN_INTERNET_APRENDIZAGEM",
    "TP_REDE_LOCAL",
    "IN_BANDA_LARGA",
    "IN_ALIMENTACAO",
    "IN_EDUCACAO_INDIGENA",
    "IN_EXAME_SELECAO",
    "TP_PROPOSTA_PEDAGOGICA",
    "TP_AEE",
    "TP_ATIVIDADE_COMPLEMENTAR",
    "IN_MEDIACAO_PRESENCIAL",
    "IN_MEDIACAO_SEMIPRESENCIAL",
    "IN_MEDIACAO_EAD",
    "IN_EJA",
    "IN_BIBLIOTECA_OU_LEITURA",
    "IN_LOCAL_FUNC_PRECARIO",
]

ALL_CATEGORICAL_COLS: list[str] = HIGH_CARDINALITY_COLS + LOW_CARDINALITY_CATEGORICAL_COLS

NUMERICAL_COLS: list[str] = [
    "QT_SALAS_UTILIZADAS",
    "QT_DIAS_LETIVOS",
    "QT_VINCULOS_ORGAOS",
    "QT_FONTES_AGUA_ALT",
    "QT_FONTES_ENERGIA_ALT",
    "QT_DESCARTE_LIXO_PRECARIO",
    "QT_TRATAMENTO_LIXO",
    "QT_INFRA_ADMINISTRATIVA",
    "QT_INFRA_HIGIENE",
    "QT_INFRA_ALIMENTACAO",
    "QT_INFRA_ESPORTE_LAZER",
    "QT_INFRA_ARTES_CULTURA",
    "QT_ITENS_ACESSIBILIDADE",
    "QT_EQUIP_ADMIN",
    "QT_EQUIP_AUDIOVISUAL_TOTAL",
    "QT_PC_ALUNO_TOTAL",
    "QT_MODALIDADES_INTERNET",
    "QT_PROF_APOIO_OPERACIONAL",
    "QT_PROF_SUPORTE_ESPECIALIZADO",
    "QT_PROF_PEDAGOGICO_GESTAO",
    "QT_MATERIAIS_PEDAGOGICOS",
    "QT_COTAS_RESERVA",
    "QT_ORGAOS_COLEGIADOS",
    "QT_INTEGRACAO_COMUNIDADE",
    "PROP_SALAS_CLIMATIZADAS",
    "PROP_SALAS_ACESSIVEIS",
]

########################################################################################################################
#
# CUSTOM TRANSFORMERS
#
########################################################################################################################
class NullableNumericCaster(BaseEstimator, TransformerMixin):
    """
    Convert pandas nullable Int64/Float64/boolean columns (which carry pd.NA) into
    standard IEEE float64 numpy arrays with np.nan so downstream scikit-learn
    imputers and encoders operate cleanly without pd.NA ambiguity.
    """

    def fit(self, X, y=None):
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
            self.n_features_in_ = len(self.feature_names_in_)
        else:
            arr = np.asarray(X)
            self.n_features_in_ = arr.shape[1] if arr.ndim == 2 else 1
            self.feature_names_in_ = np.asarray(
                [f"x{i}" for i in range(self.n_features_in_)], dtype=object
            )
        return self

    def transform(self, X) -> np.ndarray:
        df_tmp = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        out = np.empty((len(df_tmp), df_tmp.shape[1]), dtype=np.float64)
        for idx in range(df_tmp.shape[1]):
            col_num = pd.to_numeric(df_tmp.iloc[:, idx], errors="coerce")
            out[:, idx] = col_num.to_numpy(dtype=np.float64, na_value=np.nan)
        return out

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        if hasattr(self, "feature_names_in_"):
            return self.feature_names_in_
        raise ValueError("NullableNumericCaster must be fitted before calling get_feature_names_out.")


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """
    Leak-free normalized frequency encoder for high-cardinality nominal features
    (e.g., CO_MUNICIPIO, CO_DISTRITO). Maps each category to its empirical frequency
    in the training fold; unseen or missing values map to 0.0.
    """

    def fit(self, X, y=None):
        df_tmp = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        else:
            self.feature_names_in_ = np.asarray(
                [f"x{i}" for i in range(df_tmp.shape[1])], dtype=object
            )
        self.n_features_in_ = df_tmp.shape[1]
        self.freq_maps_: list[dict[float, float]] = []
        for idx in range(df_tmp.shape[1]):
            series = pd.to_numeric(df_tmp.iloc[:, idx], errors="coerce").dropna()
            freq_map = series.value_counts(normalize=True).to_dict()
            self.freq_maps_.append({float(k): float(v) for k, v in freq_map.items()})
        return self

    def transform(self, X) -> np.ndarray:
        df_tmp = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        out = np.zeros((len(df_tmp), df_tmp.shape[1]), dtype=np.float64)
        for idx, freq_map in enumerate(self.freq_maps_):
            series = pd.to_numeric(df_tmp.iloc[:, idx], errors="coerce").astype("float64")
            out[:, idx] = series.map(freq_map).fillna(0.0).to_numpy(dtype=np.float64)
        return out

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        if hasattr(self, "feature_names_in_"):
            return self.feature_names_in_
        raise ValueError("FrequencyEncoder must be fitted before calling get_feature_names_out.")


########################################################################################################################
#
# PIPELINE BUILDER
#
########################################################################################################################
def run_encoding_pipeline(
    columns: list[str],
    target_column: Optional[str] = None,
) -> ColumnTransformer:
    """
    Construct a leak-free scikit-learn ColumnTransformer for feature preprocessing and encoding.

    - Numerical features (26): NullableNumericCaster -> SimpleImputer(median) -> StandardScaler.
    - High-cardinality geographic IDs (CO_MUNICIPIO, CO_DISTRITO):
      NullableNumericCaster -> FrequencyEncoder -> StandardScaler.
    - Low-cardinality categorical features (34):
      NullableNumericCaster -> SimpleImputer(constant=-1) -> OneHotEncoder(sparse_output=False).

    Parameters:
        columns: List of available feature column names in the input DataFrame.
        target_column: Optional target column name to exclude if present.

    Returns:
        Configured pandas-output ColumnTransformer.
    """
    available = set(columns)
    if target_column is not None:
        available.discard(target_column)

    num_cols = [c for c in NUMERICAL_COLS if c in available]
    high_card_cols = [c for c in HIGH_CARDINALITY_COLS if c in available]
    low_card_cols = [c for c in LOW_CARDINALITY_CATEGORICAL_COLS if c in available]

    transformers = []

    if num_cols:
        numerical_pipeline = Pipeline([
            ("cast", NullableNumericCaster()),
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        transformers.append(("numerical", numerical_pipeline, num_cols))

    if high_card_cols:
        high_card_pipeline = Pipeline([
            ("cast", NullableNumericCaster()),
            ("freq_encoder", FrequencyEncoder()),
            ("scaler", StandardScaler()),
        ])
        transformers.append(("high_cardinality", high_card_pipeline, high_card_cols))

    if low_card_cols:
        categorical_pipeline = Pipeline([
            ("cast", NullableNumericCaster()),
            ("imputer", SimpleImputer(strategy="constant", fill_value=-1.0)),
            ("encoder", OneHotEncoder(sparse_output=False, handle_unknown="ignore")),
        ])
        transformers.append(("categorical", categorical_pipeline, low_card_cols))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )
    preprocessor.set_output(transform="pandas")
    return preprocessor


# Backwards-compatible alias matching existing imports
run_enconding_pipeline = run_encoding_pipeline
