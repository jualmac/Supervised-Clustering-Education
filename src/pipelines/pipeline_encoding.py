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
def run_enconding_pipeline(
    columns: list,
    target_column: Optional[str] = None
) -> ColumnTransformer:
    """
    Construct sklearn ColumnTransformer for feature preprocessing and encoding;
    
    Creates a preprocessing pipeline with separate processing for numerical and categorical
    features. Numerical features: median imputation + StandardScaler. Categorical features: constant
    imputation + OneHotEncoder. Includes MissingIndicator for missing value tracking;
    
    Parameters:
        numerical_cols (list): List of numerical column names to process (default: []);
        categorical_cols (list): List of categorical column names to process (default: []);
        missing_indicator_cols (list): List of columns to track missing values (default: ['value']);
    
    Returns:
        ColumnTransformer: Configured sklearn ColumnTransformer with preprocessing steps;
            - Numerical pipeline: SimpleImputer(strategy='median') -> StandardScaler();
            - Categorical pipeline: SimpleImputer(strategy='constant') -> OneHotEncoder();
            - MissingIndicator: Tracks missing values in specified columns; #TODO;
    """
    # Define columns types;
    columns_list: type[list] = columns 
    categorical_cols: list[str] = [
        'CO_REGIAO', 'CO_UF', 'CO_MUNICIPIO', 'CO_DISTRITO', 'TP_DEPENDENCIA', 'TP_LOCALIZACAO', 
        'TP_LOCALIZACAO_DIFERENCIADA', 'TP_RESPONSAVEL_REGULAMENTACAO', 'IN_LOCAL_FUNC_PREDIO_ESCOLAR', 
        'TP_OCUPACAO_PREDIO_ESCOLAR', 'IN_PREDIO_COMPARTILHADO', 'IN_AGUA_POTAVEL', 'IN_AGUA_REDE_PUBLICA',
        'IN_ENERGIA_REDE_PUBLICA', 'IN_ESGOTO_REDE_PUBLICA', 'IN_LIXO_SERVICO_COLETA', 'IN_LABORATORIO_CIENCIAS',
        'IN_LABORATORIO_INFORMATICA', 'IN_QUADRA_ESPORTES', 'IN_QUADRA_ESPORTES_COBERTA', 
        'IN_SALA_ATENDIMENTO_ESPECIAL', 'IN_INTERNET_APRENDIZAGEM', 'TP_REDE_LOCAL', 'IN_BANDA_LARGA', 'IN_ALIMENTACAO', 
        'IN_EDUCACAO_INDIGENA', 'IN_EXAME_SELECAO', 'TP_PROPOSTA_PEDAGOGICA', 'TP_AEE', 'TP_ATIVIDADE_COMPLEMENTAR', 
        'IN_MEDIACAO_PRESENCIAL', 'IN_MEDIACAO_SEMIPRESENCIAL', 'IN_MEDIACAO_EAD', 'IN_EJA', 'IN_BIBLIOTECA_OU_LEITURA',
        'IN_LOCAL_FUNC_PRECARIO'
        ]
    
    numerical_cols: list[str] = [
        'QT_SALAS_UTILIZADAS', 'QT_DIAS_LETIVOS', 'QT_VINCULOS_ORGAOS', 'QT_FONTES_AGUA_ALT', 'QT_FONTES_ENERGIA_ALT', 
        'QT_DESCARTE_LIXO_PRECARIO', 'QT_TRATAMENTO_LIXO', 'QT_INFRA_ADMINISTRATIVA', 'QT_INFRA_HIGIENE', 
        'QT_INFRA_ALIMENTACAO', 'QT_INFRA_ESPORTE_LAZER', 'QT_INFRA_ARTES_CULTURA', 'QT_ITENS_ACESSIBILIDADE', 
        'QT_EQUIP_ADMIN', 'QT_EQUIP_AUDIOVISUAL_TOTAL', 'QT_PC_ALUNO_TOTAL', 'QT_MODALIDADES_INTERNET', 
        'QT_PROF_APOIO_OPERACIONAL', 'QT_PROF_SUPORTE_ESPECIALIZADO', 'QT_PROF_PEDAGOGICO_GESTAO',
        'QT_MATERIAIS_PEDAGOGICOS', 'QT_COTAS_RESERVA', 'QT_ORGAOS_COLEGIADOS', 'QT_INTEGRACAO_COMUNIDADE', 
        'PROP_SALAS_CLIMATIZADAS', 'PROP_SALAS_ACESSIVEIS'
        ]

    # Define both Pipelines;
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant")),
        ("encoder", OneHotEncoder(sparse_output=False, handle_unknown="ignore")),
    ])

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    # Create ColumnTransformer with the Pipelines;
    preprocessor = ColumnTransformer([
        ("numerical", numerical_pipeline, numerical_cols),
        ("categorical",  categorical_pipeline, categorical_cols),
        ], remainder="drop", verbose_feature_names_out=False)
    preprocessor.set_output(transform="pandas")
    return preprocessor