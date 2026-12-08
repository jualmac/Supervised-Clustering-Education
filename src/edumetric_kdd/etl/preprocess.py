"""
ETL preprocessing and feature engineering module extracted from notebooks/df_modeling.ipynb.
Implements Censo Escolar filtering, INEP sentinel cleaning, school-day calculation,
grouped feature engineering, column pruning, and longitudinal merge with SAEB/IDEB.
"""
########################################################################################################################
#
# LIBRARIES
#
########################################################################################################################
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from edumetric_kdd.observability.mlflow_sevice import log_active_metrics
from edumetric_kdd.util.util import configure_logging

logger = configure_logging(__name__)

########################################################################################################################
#
# CONSTANTS & SCHEMA DEFINITIONS
#
########################################################################################################################
CENSO_MODELING_YEARS: Tuple[str, ...] = ("2019", "2022", "2023", "2025")

SELECTED_CENSO_COLUMNS: List[str] = [
    "NU_ANO_CENSO",
    "CO_REGIAO",
    "CO_UF",
    "CO_MUNICIPIO",
    "CO_DISTRITO",
    "CO_ENTIDADE",
    "TP_DEPENDENCIA",
    "TP_CATEGORIA_ESCOLA_PRIVADA",
    "TP_LOCALIZACAO",
    "TP_LOCALIZACAO_DIFERENCIADA",
    "TP_SITUACAO_FUNCIONAMENTO",
    "DT_ANO_LETIVO_INICIO",
    "DT_ANO_LETIVO_TERMINO",
    # Vínculos de órgãos públicos
    "IN_VINCULO_SECRETARIA_EDUCACAO",
    "IN_VINCULO_SEGURANCA_PUBLICA",
    "IN_VINCULO_SECRETARIA_SAUDE",
    "IN_VINCULO_OUTRO_ORGAO",
    # Mantenedoras privadas (usadas antes do drop final)
    "IN_MANT_ESCOLA_PRIVADA_EMP",
    "IN_MANT_ESCOLA_PRIVADA_ONG",
    "IN_MANT_ESCOLA_PRIVADA_OSCIP",
    "IN_MANT_ESCOLA_PRIV_ONG_OSCIP",
    "IN_MANT_ESCOLA_PRIVADA_SIND",
    "IN_MANT_ESCOLA_PRIVADA_SIST_S",
    "IN_MANT_ESCOLA_PRIVADA_S_FINS",
    # Regulamentação
    "TP_REGULAMENTACAO",
    "TP_RESPONSAVEL_REGULAMENTACAO",
    # Prédio escolar
    "IN_LOCAL_FUNC_PREDIO_ESCOLAR",
    "TP_OCUPACAO_PREDIO_ESCOLAR",
    "IN_LOCAL_FUNC_SOCIOEDUCATIVO",
    "IN_LOCAL_FUNC_UNID_PRISIONAL",
    "IN_LOCAL_FUNC_PRISIONAL_SOCIO",
    "IN_LOCAL_FUNC_GALPAO",
    "IN_LOCAL_FUNC_SALAS_OUTRA_ESC",
    "IN_LOCAL_FUNC_OUTROS",
    "IN_PREDIO_COMPARTILHADO",
    # Água
    "IN_AGUA_POTAVEL",
    "IN_AGUA_REDE_PUBLICA",
    "IN_AGUA_POCO_ARTESIANO",
    "IN_AGUA_CACIMBA",
    "IN_AGUA_FONTE_RIO",
    "IN_AGUA_INEXISTENTE",
    # Energia
    "IN_ENERGIA_REDE_PUBLICA",
    "IN_ENERGIA_GERADOR_FOSSIL",
    "IN_ENERGIA_RENOVAVEL",
    "IN_ENERGIA_INEXISTENTE",
    # Esgoto
    "IN_ESGOTO_REDE_PUBLICA",
    "IN_ESGOTO_INEXISTENTE",
    # Lixo
    "IN_LIXO_SERVICO_COLETA",
    "IN_LIXO_QUEIMA",
    "IN_LIXO_ENTERRA",
    "IN_LIXO_DESTINO_FINAL_PUBLICO",
    "IN_LIXO_DESCARTA_OUTRA_AREA",
    "IN_TRATAMENTO_LIXO_SEPARACAO",
    "IN_TRATAMENTO_LIXO_REUTILIZA",
    "IN_TRATAMENTO_LIXO_RECICLAGEM",
    "IN_TRATAMENTO_LIXO_INEXISTENTE",
    # Infraestrutura física e acessibilidade
    "IN_ALMOXARIFADO",
    "IN_AREA_VERDE",
    "IN_AUDITORIO",
    "IN_BANHEIRO",
    "IN_BANHEIRO_EI",
    "IN_BANHEIRO_PNE",
    "IN_BANHEIRO_FUNCIONARIOS",
    "IN_BANHEIRO_CHUVEIRO",
    "IN_BIBLIOTECA",
    "IN_BIBLIOTECA_SALA_LEITURA",
    "IN_COZINHA",
    "IN_DESPENSA",
    "IN_DORMITORIO_ALUNO",
    "IN_DORMITORIO_PROFESSOR",
    "IN_LABORATORIO_CIENCIAS",
    "IN_LABORATORIO_INFORMATICA",
    "IN_PATIO_COBERTO",
    "IN_PATIO_DESCOBERTO",
    "IN_PARQUE_INFANTIL",
    "IN_PISCINA",
    "IN_QUADRA_ESPORTES",
    "IN_QUADRA_ESPORTES_COBERTA",
    "IN_QUADRA_ESPORTES_DESCOBERTA",
    "IN_REFEITORIO",
    "IN_SALA_ATELIE_ARTES",
    "IN_SALA_MUSICA_CORAL",
    "IN_SALA_ESTUDIO_DANCA",
    "IN_SALA_MULTIUSO",
    "IN_SALA_DIRETORIA",
    "IN_SALA_LEITURA",
    "IN_SALA_PROFESSOR",
    "IN_SALA_REPOUSO_ALUNO",
    "IN_SECRETARIA",
    "IN_SALA_ATENDIMENTO_ESPECIAL",
    "IN_TERREIRAO",
    "IN_VIVEIRO",
    "IN_DEPENDENCIAS_OUTRAS",
    "IN_ACESSIBILIDADE_CORRIMAO",
    "IN_ACESSIBILIDADE_ELEVADOR",
    "IN_ACESSIBILIDADE_PISOS_TATEIS",
    "IN_ACESSIBILIDADE_VAO_LIVRE",
    "IN_ACESSIBILIDADE_RAMPAS",
    "IN_ACESSIBILIDADE_SINAL_SONORO",
    "IN_ACESSIBILIDADE_SINAL_TATIL",
    "IN_ACESSIBILIDADE_SINAL_VISUAL",
    "IN_ACESSIBILIDADE_INEXISTENTE",
    # Utilização de salas
    "QT_SALAS_UTILIZADAS",
    "QT_SALAS_UTILIZA_CLIMATIZADAS",
    "QT_SALAS_UTILIZADAS_ACESSIVEIS",
    # Equipamentos
    "IN_EQUIP_PARABOLICA",
    "IN_COMPUTADOR",
    "IN_EQUIP_COPIADORA",
    "IN_EQUIP_IMPRESSORA",
    "IN_EQUIP_IMPRESSORA_MULT",
    "IN_EQUIP_SCANNER",
    "IN_EQUIP_NENHUM",
    "QT_EQUIP_DVD",
    "QT_EQUIP_SOM",
    "QT_EQUIP_TV",
    "QT_EQUIP_LOUSA_DIGITAL",
    "QT_EQUIP_MULTIMIDIA",
    "QT_DESKTOP_ALUNO",
    "QT_COMP_PORTATIL_ALUNO",
    "QT_TABLET_ALUNO",
    # Internet
    "IN_INTERNET",
    "IN_INTERNET_ALUNOS",
    "IN_INTERNET_ADMINISTRATIVO",
    "IN_INTERNET_APRENDIZAGEM",
    "IN_INTERNET_COMUNIDADE",
    "IN_ACESSO_INTERNET_COMPUTADOR",
    "IN_ACES_INTERNET_DISP_PESSOAIS",
    "TP_REDE_LOCAL",
    "IN_BANDA_LARGA",
    # Profissionais / Professores
    "QT_PROF_ADMINISTRATIVOS",
    "QT_PROF_SERVICOS_GERAIS",
    "QT_PROF_BIBLIOTECARIO",
    "QT_PROF_SAUDE",
    "QT_PROF_COORDENADOR",
    "QT_PROF_FONAUDIOLOGO",
    "QT_PROF_NUTRICIONISTA",
    "QT_PROF_PSICOLOGO",
    "QT_PROF_ALIMENTACAO",
    "QT_PROF_PEDAGOGIA",
    "QT_PROF_SECRETARIO",
    "QT_PROF_SEGURANCA",
    "QT_PROF_MONITORES",
    "QT_PROF_GESTAO",
    "QT_PROF_ASSIST_SOCIAL",
    # Alimentação
    "IN_ALIMENTACAO",
    # Material pedagógico
    "IN_MATERIAL_PED_MULTIMIDIA",
    "IN_MATERIAL_PED_INFANTIL",
    "IN_MATERIAL_PED_CIENTIFICO",
    "IN_MATERIAL_PED_DIFUSAO",
    "IN_MATERIAL_PED_MUSICAL",
    "IN_MATERIAL_PED_JOGOS",
    "IN_MATERIAL_PED_ARTISTICAS",
    "IN_MATERIAL_PED_DESPORTIVA",
    "IN_MATERIAL_PED_INDIGENA",
    "IN_MATERIAL_PED_ETNICO",
    "IN_MATERIAL_PED_CAMPO",
    "IN_MATERIAL_PED_NENHUM",
    # Educação indígena
    "IN_EDUCACAO_INDIGENA",
    "TP_INDIGENA_LINGUA",
    # Acesso e reservas
    "IN_EXAME_SELECAO",
    "IN_RESERVA_PPI",
    "IN_RESERVA_RENDA",
    "IN_RESERVA_PUBLICA",
    "IN_RESERVA_PCD",
    "IN_RESERVA_OUTROS",
    "IN_RESERVA_NENHUMA",
    # Integração comunitária
    "IN_REDES_SOCIAIS",
    "IN_ESPACO_ATIVIDADE",
    "IN_ESPACO_EQUIPAMENTO",
    # Órgãos em funcionamento
    "IN_ORGAO_ASS_PAIS",
    "IN_ORGAO_ASS_PAIS_MESTRES",
    "IN_ORGAO_CONSELHO_ESCOLAR",
    "IN_ORGAO_GREMIO_ESTUDANTIL",
    "IN_ORGAO_OUTROS",
    "IN_ORGAO_NENHUM",
    "TP_PROPOSTA_PEDAGOGICA",
    # Formas de educação e mediação
    "TP_AEE",
    "TP_ATIVIDADE_COMPLEMENTAR",
    "IN_MEDIACAO_PRESENCIAL",
    "IN_MEDIACAO_SEMIPRESENCIAL",
    "IN_MEDIACAO_EAD",
    "IN_REGULAR",
    "IN_EJA",
]

COLS_TRATAMENTO_LIXO: List[str] = [
    "IN_TRATAMENTO_LIXO_SEPARACAO",
    "IN_TRATAMENTO_LIXO_REUTILIZA",
    "IN_TRATAMENTO_LIXO_RECICLAGEM",
    "IN_TRATAMENTO_LIXO_INEXISTENTE",
]

GRUPOS_SOMA: Dict[str, List[str]] = {
    "QT_VINCULOS_ORGAOS": [
        "IN_VINCULO_SECRETARIA_EDUCACAO",
        "IN_VINCULO_SEGURANCA_PUBLICA",
        "IN_VINCULO_SECRETARIA_SAUDE",
        "IN_VINCULO_OUTRO_ORGAO",
    ],
    "QT_FONTES_AGUA_ALT": [
        "IN_AGUA_POCO_ARTESIANO",
        "IN_AGUA_CACIMBA",
        "IN_AGUA_FONTE_RIO",
    ],
    "QT_FONTES_ENERGIA_ALT": [
        "IN_ENERGIA_GERADOR_FOSSIL",
        "IN_ENERGIA_RENOVAVEL",
    ],
    "QT_DESCARTE_LIXO_PRECARIO": [
        "IN_LIXO_QUEIMA",
        "IN_LIXO_ENTERRA",
        "IN_LIXO_DESCARTA_OUTRA_AREA",
    ],
    "QT_TRATAMENTO_LIXO": [
        "IN_TRATAMENTO_LIXO_SEPARACAO",
        "IN_TRATAMENTO_LIXO_REUTILIZA",
        "IN_TRATAMENTO_LIXO_RECICLAGEM",
    ],
    "QT_INFRA_ADMINISTRATIVA": [
        "IN_ALMOXARIFADO",
        "IN_DESPENSA",
        "IN_SALA_DIRETORIA",
        "IN_SALA_PROFESSOR",
        "IN_SECRETARIA",
        "IN_BANHEIRO_FUNCIONARIOS",
    ],
    "QT_INFRA_HIGIENE": [
        "IN_BANHEIRO",
        "IN_BANHEIRO_EI",
        "IN_BANHEIRO_PNE",
        "IN_BANHEIRO_CHUVEIRO",
    ],
    "QT_INFRA_ALIMENTACAO": [
        "IN_COZINHA",
        "IN_REFEITORIO",
    ],
    "QT_INFRA_ESPORTE_LAZER": [
        "IN_AREA_VERDE",
        "IN_PATIO_COBERTO",
        "IN_PATIO_DESCOBERTO",
        "IN_PARQUE_INFANTIL",
        "IN_PISCINA",
        "IN_TERREIRAO",
        "IN_SALA_REPOUSO_ALUNO",
    ],
    "QT_INFRA_ARTES_CULTURA": [
        "IN_AUDITORIO",
        "IN_SALA_ATELIE_ARTES",
        "IN_SALA_MUSICA_CORAL",
        "IN_SALA_ESTUDIO_DANCA",
        "IN_SALA_MULTIUSO",
        "IN_VIVEIRO",
    ],
    "QT_ITENS_ACESSIBILIDADE": [
        "IN_ACESSIBILIDADE_CORRIMAO",
        "IN_ACESSIBILIDADE_ELEVADOR",
        "IN_ACESSIBILIDADE_PISOS_TATEIS",
        "IN_ACESSIBILIDADE_VAO_LIVRE",
        "IN_ACESSIBILIDADE_RAMPAS",
        "IN_ACESSIBILIDADE_SINAL_SONORO",
        "IN_ACESSIBILIDADE_SINAL_TATIL",
        "IN_ACESSIBILIDADE_SINAL_VISUAL",
    ],
    "QT_EQUIP_ADMIN": [
        "IN_EQUIP_PARABOLICA",
        "IN_COMPUTADOR",
        "IN_EQUIP_COPIADORA",
        "IN_EQUIP_IMPRESSORA",
        "IN_EQUIP_IMPRESSORA_MULT",
        "IN_EQUIP_SCANNER",
    ],
    "QT_EQUIP_AUDIOVISUAL_TOTAL": [
        "QT_EQUIP_DVD",
        "QT_EQUIP_SOM",
        "QT_EQUIP_TV",
        "QT_EQUIP_LOUSA_DIGITAL",
        "QT_EQUIP_MULTIMIDIA",
    ],
    "QT_PC_ALUNO_TOTAL": [
        "QT_DESKTOP_ALUNO",
        "QT_COMP_PORTATIL_ALUNO",
        "QT_TABLET_ALUNO",
    ],
    "QT_MODALIDADES_INTERNET": [
        "IN_INTERNET",
        "IN_INTERNET_ALUNOS",
        "IN_INTERNET_ADMINISTRATIVO",
        "IN_INTERNET_COMUNIDADE",
        "IN_ACESSO_INTERNET_COMPUTADOR",
        "IN_ACES_INTERNET_DISP_PESSOAIS",
    ],
    "QT_PROF_APOIO_OPERACIONAL": [
        "QT_PROF_ADMINISTRATIVOS",
        "QT_PROF_SERVICOS_GERAIS",
        "QT_PROF_ALIMENTACAO",
        "QT_PROF_SECRETARIO",
        "QT_PROF_SEGURANCA",
    ],
    "QT_PROF_SUPORTE_ESPECIALIZADO": [
        "QT_PROF_SAUDE",
        "QT_PROF_FONAUDIOLOGO",
        "QT_PROF_NUTRICIONISTA",
        "QT_PROF_PSICOLOGO",
        "QT_PROF_ASSIST_SOCIAL",
    ],
    "QT_PROF_PEDAGOGICO_GESTAO": [
        "QT_PROF_BIBLIOTECARIO",
        "QT_PROF_COORDENADOR",
        "QT_PROF_PEDAGOGIA",
        "QT_PROF_MONITORES",
        "QT_PROF_GESTAO",
    ],
    "QT_MATERIAIS_PEDAGOGICOS": [
        "IN_MATERIAL_PED_MULTIMIDIA",
        "IN_MATERIAL_PED_INFANTIL",
        "IN_MATERIAL_PED_CIENTIFICO",
        "IN_MATERIAL_PED_DIFUSAO",
        "IN_MATERIAL_PED_MUSICAL",
        "IN_MATERIAL_PED_JOGOS",
        "IN_MATERIAL_PED_ARTISTICAS",
        "IN_MATERIAL_PED_DESPORTIVA",
        "IN_MATERIAL_PED_INDIGENA",
        "IN_MATERIAL_PED_ETNICO",
        "IN_MATERIAL_PED_CAMPO",
    ],
    "QT_COTAS_RESERVA": [
        "IN_RESERVA_PPI",
        "IN_RESERVA_RENDA",
        "IN_RESERVA_PUBLICA",
        "IN_RESERVA_PCD",
        "IN_RESERVA_OUTROS",
    ],
    "QT_ORGAOS_COLEGIADOS": [
        "IN_ORGAO_ASS_PAIS",
        "IN_ORGAO_ASS_PAIS_MESTRES",
        "IN_ORGAO_CONSELHO_ESCOLAR",
        "IN_ORGAO_GREMIO_ESTUDANTIL",
        "IN_ORGAO_OUTROS",
    ],
    "QT_INTEGRACAO_COMUNIDADE": [
        "IN_REDES_SOCIAIS",
        "IN_ESPACO_ATIVIDADE",
        "IN_ESPACO_EQUIPAMENTO",
    ],
}

COLS_PRIVADAS: List[str] = [
    "TP_CATEGORIA_ESCOLA_PRIVADA",
    "IN_MANT_ESCOLA_PRIVADA_EMP",
    "IN_MANT_ESCOLA_PRIVADA_ONG",
    "IN_MANT_ESCOLA_PRIVADA_OSCIP",
    "IN_MANT_ESCOLA_PRIV_ONG_OSCIP",
    "IN_MANT_ESCOLA_PRIVADA_SIND",
    "IN_MANT_ESCOLA_PRIVADA_SIST_S",
    "IN_MANT_ESCOLA_PRIVADA_S_FINS",
]

COLS_INEXISTENTE_NENHUM: List[str] = [
    "IN_AGUA_INEXISTENTE",
    "IN_ENERGIA_INEXISTENTE",
    "IN_ESGOTO_INEXISTENTE",
    "IN_TRATAMENTO_LIXO_INEXISTENTE",
    "IN_ACESSIBILIDADE_INEXISTENTE",
    "IN_EQUIP_NENHUM",
    "IN_MATERIAL_PED_NENHUM",
    "IN_RESERVA_NENHUMA",
    "IN_ORGAO_NENHUM",
]

COLS_AUXILIARES_E_SUBSTITUIDAS: List[str] = [
    "TP_SITUACAO_FUNCIONAMENTO",
    "TP_REGULAMENTACAO",
    "IN_REGULAR",
    "DT_ANO_LETIVO_INICIO",
    "DT_ANO_LETIVO_TERMINO",
    "IN_BIBLIOTECA",
    "IN_BIBLIOTECA_SALA_LEITURA",
    "IN_SALA_LEITURA",
    "IN_LOCAL_FUNC_SOCIOEDUCATIVO",
    "IN_LOCAL_FUNC_UNID_PRISIONAL",
    "IN_LOCAL_FUNC_PRISIONAL_SOCIO",
    "IN_LOCAL_FUNC_GALPAO",
    "IN_LOCAL_FUNC_SALAS_OUTRA_ESC",
    "IN_LOCAL_FUNC_OUTROS",
    "IN_DORMITORIO_ALUNO",
    "IN_DORMITORIO_PROFESSOR",
    "IN_DEPENDENCIAS_OUTRAS",
    "IN_LIXO_DESTINO_FINAL_PUBLICO",
    "IN_QUADRA_ESPORTES_DESCOBERTA",
    "QT_SALAS_UTILIZA_CLIMATIZADAS",
    "QT_SALAS_UTILIZADAS_ACESSIVEIS",
    "TP_INDIGENA_LINGUA",
]

SAEB_MERGE_COLUMNS: List[str] = [
    "CO_ENTIDADE",
    "NU_ANO_CENSO",
    "VL_NOTA_MEDIA",
    "VL_NOTA_MATEMATICA",
    "VL_NOTA_PORTUGUES",
    "VL_INDICADOR_REND",
    "VL_OBSERVADO",
]

AFD_MERGE_COLUMNS: List[str] = [
    "CO_ENTIDADE",
    "NU_ANO_CENSO",
    "FUN_AF_CAT_1",
    "FUN_AF_CAT_2",
    "FUN_AF_CAT_3",
    "FUN_AF_CAT_4",
    "FUN_AF_CAT_5",
]

TDI_MERGE_COLUMNS: List[str] = [
    "CO_ENTIDADE",
    "NU_ANO_CENSO",
    "FUN_AF_CAT_0",
]

########################################################################################################################
#
# PREPROCESSING FUNCTIONS
#
########################################################################################################################
def filter_and_clean_censo(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Select modeling columns, map census year 2022 -> 2021, retain active regular public schools
    present across all census years, and replace INEP sentinel codes with NaN.
    """
    target_cols = columns if columns is not None else SELECTED_CENSO_COLUMNS
    available_cols = [col for col in target_cols if col in df.columns]
    missing_cols = sorted(set(target_cols) - set(available_cols))
    if missing_cols:
        logger.warning("Missing %d expected Censo columns: %s", len(missing_cols), missing_cols)

    df_proc = df[available_cols].copy()

    # Use 2022 as proxy for 2021 due to the COVID-19 pandemic
    df_proc["NU_ANO_CENSO"] = pd.to_numeric(df_proc["NU_ANO_CENSO"], errors="coerce").replace(2022, 2021)

    for col in ("TP_SITUACAO_FUNCIONAMENTO", "TP_DEPENDENCIA", "TP_REGULAMENTACAO", "IN_REGULAR"):
        if col in df_proc.columns:
            df_proc[col] = pd.to_numeric(df_proc[col], errors="coerce")

    n_anos = df_proc["NU_ANO_CENSO"].nunique()
    is_active = df_proc["TP_SITUACAO_FUNCIONAMENTO"].eq(1).fillna(False)
    active_counts = is_active.groupby(df_proc["CO_ENTIDADE"]).transform("sum")
    total_counts = df_proc["CO_ENTIDADE"].groupby(df_proc["CO_ENTIDADE"]).transform("size")
    escolas_sempre_ativas = (active_counts == n_anos) & (total_counts == n_anos)

    df_proc = df_proc[
        escolas_sempre_ativas
        & (df_proc["TP_DEPENDENCIA"].isin([1, 2, 3]))
        & (df_proc["TP_REGULAMENTACAO"].isin([1, 2]))
        & (df_proc["IN_REGULAR"] == 1)
    ].copy()

    # INEP placeholders -> NaN
    df_proc.replace([88888, 99999], np.nan, inplace=True)
    in_cols = [c for c in df_proc.columns if c.startswith("IN_") and c != "IN_REGULAR"]
    tp_sentinel_9_cols = [
        c for c in ("TP_REDE_LOCAL", "TP_PROPOSTA_PEDAGOGICA", "TP_RESPONSAVEL_REGULAMENTACAO")
        if c in df_proc.columns
    ]
    lixo_cols = [col for col in COLS_TRATAMENTO_LIXO if col in df_proc.columns]
    sentinel_9_cols = sorted(set(in_cols + tp_sentinel_9_cols + lixo_cols))
    for col in sentinel_9_cols:
        df_proc[col] = pd.to_numeric(df_proc[col], errors="coerce").replace(9, np.nan)

    log_active_metrics({"censo_filtered_rows": df_proc.shape[0], "censo_filtered_cols": df_proc.shape[1]})
    logger.info("Filtered and cleaned Censo data: %d rows x %d columns.", df_proc.shape[0], df_proc.shape[1])
    return df_proc


def compute_school_days(df_proc: pd.DataFrame) -> pd.DataFrame:
    """
    Compute school calendar duration in days ('QT_DIAS_LETIVOS') from start and end dates.
    Supports both 4-digit (%Y) and 2-digit (%y, used in 2023 Censo) year formats and
    masks implausible calendar durations outside [100, 366] days to NaN.
    """
    df_out = df_proc.copy()
    if "DT_ANO_LETIVO_INICIO" in df_out.columns and "DT_ANO_LETIVO_TERMINO" in df_out.columns:
        dt_ini = pd.to_datetime(df_out["DT_ANO_LETIVO_INICIO"], format="%d%b%Y:%H:%M:%S", errors="coerce")
        dt_ini = dt_ini.fillna(
            pd.to_datetime(df_out["DT_ANO_LETIVO_INICIO"], format="%d%b%y:%H:%M:%S", errors="coerce")
        )
        dt_fim = pd.to_datetime(df_out["DT_ANO_LETIVO_TERMINO"], format="%d%b%Y:%H:%M:%S", errors="coerce")
        dt_fim = dt_fim.fillna(
            pd.to_datetime(df_out["DT_ANO_LETIVO_TERMINO"], format="%d%b%y:%H:%M:%S", errors="coerce")
        )
        days = (dt_fim - dt_ini).dt.days.astype("float64")
        days = days.mask((days < 100) | (days > 366), np.nan)
        df_out["QT_DIAS_LETIVOS"] = days
    return df_out


def engineer_grouped_features(df_proc: pd.DataFrame) -> pd.DataFrame:
    """
    Build cumulative count groupings and consolidated room/infrastructure indicators.
    """
    df_out = df_proc.copy()

    for nova_col, cols_orig in GRUPOS_SOMA.items():
        present_cols = [col for col in cols_orig if col in df_out.columns]
        if present_cols:
            numeric_block = df_out[present_cols].apply(pd.to_numeric, errors="coerce")
            df_out[nova_col] = numeric_block.sum(axis=1, min_count=1)

    bib_cols = [c for c in ["IN_BIBLIOTECA", "IN_BIBLIOTECA_SALA_LEITURA", "IN_SALA_LEITURA"] if c in df_out.columns]
    if bib_cols:
        df_out["IN_BIBLIOTECA_OU_LEITURA"] = (
            df_out[bib_cols].apply(pd.to_numeric, errors="coerce").max(axis=1, skipna=True)
        )

    prec_cols = [c for c in ["IN_LOCAL_FUNC_GALPAO", "IN_LOCAL_FUNC_SALAS_OUTRA_ESC", "IN_LOCAL_FUNC_OUTROS"] if c in df_out.columns]
    if prec_cols:
        df_out["IN_LOCAL_FUNC_PRECARIO"] = (
            df_out[prec_cols].apply(pd.to_numeric, errors="coerce").max(axis=1, skipna=True)
        )

    if "QT_SALAS_UTILIZADAS" in df_out.columns:
        salas_denom = pd.to_numeric(df_out["QT_SALAS_UTILIZADAS"], errors="coerce").replace(0, np.nan)
        if "QT_SALAS_UTILIZA_CLIMATIZADAS" in df_out.columns:
            df_out["PROP_SALAS_CLIMATIZADAS"] = (
                (pd.to_numeric(df_out["QT_SALAS_UTILIZA_CLIMATIZADAS"], errors="coerce") / salas_denom)
                .fillna(0)
                .clip(0, 1)
            )
        if "QT_SALAS_UTILIZADAS_ACESSIVEIS" in df_out.columns:
            df_out["PROP_SALAS_ACESSIVEIS"] = (
                (pd.to_numeric(df_out["QT_SALAS_UTILIZADAS_ACESSIVEIS"], errors="coerce") / salas_denom)
                .fillna(0)
                .clip(0, 1)
            )

    log_active_metrics({"censo_engineered_cols": df_out.shape[1]})
    logger.info("Engineered grouped features: %d rows x %d columns.", df_out.shape[0], df_out.shape[1])
    return df_out


def drop_unused_columns(df_proc: pd.DataFrame) -> pd.DataFrame:
    """
    Drop raw component columns replaced by grouped features, redundant indicators,
    and private-school-only attributes.
    """
    cols_para_remover = (
        [col for lista in GRUPOS_SOMA.values() for col in lista]
        + COLS_PRIVADAS
        + COLS_INEXISTENTE_NENHUM
        + COLS_AUXILIARES_E_SUBSTITUIDAS
    )
    df_model = df_proc.drop(columns=cols_para_remover, errors="ignore")
    log_active_metrics({"censo_post_drop_cols": df_model.shape[1]})
    logger.info("Dropped raw/redundant columns: %d rows x %d columns.", df_model.shape[0], df_model.shape[1])
    return df_model


def _merge_longitudinal_indicators(
    df_model: pd.DataFrame,
    df_source: pd.DataFrame,
    selected_cols: List[str],
    prefix: str = "",
) -> pd.DataFrame:
    """
    Left-merge a longitudinal school-year DataFrame onto df_model on ['CO_ENTIDADE', 'NU_ANO_CENSO'],
    coercing keys to int64, deduplicating source keys, and optionally prefixing metric columns.
    """
    available_cols = [col for col in selected_cols if col in df_source.columns]

    df_left = df_model.copy()
    df_right = df_source[available_cols].copy()

    for frame in (df_left, df_right):
        frame["CO_ENTIDADE"] = pd.to_numeric(frame["CO_ENTIDADE"], errors="coerce")
        frame["NU_ANO_CENSO"] = pd.to_numeric(frame["NU_ANO_CENSO"], errors="coerce")

    df_left = df_left.dropna(subset=["CO_ENTIDADE", "NU_ANO_CENSO"]).copy()
    df_left["CO_ENTIDADE"] = df_left["CO_ENTIDADE"].astype("int64")
    df_left["NU_ANO_CENSO"] = df_left["NU_ANO_CENSO"].astype("int64")

    df_right = df_right.dropna(subset=["CO_ENTIDADE", "NU_ANO_CENSO"]).copy()
    df_right["CO_ENTIDADE"] = df_right["CO_ENTIDADE"].astype("int64")
    df_right["NU_ANO_CENSO"] = df_right["NU_ANO_CENSO"].astype("int64")
    df_right = df_right.drop_duplicates(subset=["CO_ENTIDADE", "NU_ANO_CENSO"], keep="first")

    metric_cols = [col for col in df_right.columns if col not in ("CO_ENTIDADE", "NU_ANO_CENSO")]
    for col in metric_cols:
        df_right[col] = pd.to_numeric(df_right[col], errors="coerce").astype("float64")

    if prefix:
        rename_map = {
            col: (col if col.startswith(prefix) else f"{prefix}{col}")
            for col in metric_cols
        }
        df_right = df_right.rename(columns=rename_map)

    return df_left.merge(df_right, on=["CO_ENTIDADE", "NU_ANO_CENSO"], how="left")


def merge_censo_afd(
    df_model: pd.DataFrame,
    df_afd: pd.DataFrame,
    cols_afd: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Left-merge preprocessed Censo modeling data with longitudinal AFD metrics
    on ['CO_ENTIDADE', 'NU_ANO_CENSO'], prefixing merged metric columns with 'AFD_'.
    """
    selected_afd_cols = cols_afd if cols_afd is not None else AFD_MERGE_COLUMNS
    merged = _merge_longitudinal_indicators(df_model, df_afd, selected_afd_cols, prefix="AFD_")
    log_active_metrics({"afd_merged_rows": merged.shape[0], "afd_merged_cols": merged.shape[1]})
    logger.info("Merged Censo + AFD dataset: %d rows x %d columns.", merged.shape[0], merged.shape[1])
    return merged


def merge_censo_tdi(
    df_model: pd.DataFrame,
    df_tdi: pd.DataFrame,
    cols_tdi: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Left-merge preprocessed Censo modeling data with longitudinal TDI metrics
    on ['CO_ENTIDADE', 'NU_ANO_CENSO'], prefixing merged metric columns with 'TDI_'.
    """
    selected_tdi_cols = cols_tdi if cols_tdi is not None else TDI_MERGE_COLUMNS
    merged = _merge_longitudinal_indicators(df_model, df_tdi, selected_tdi_cols, prefix="TDI_")
    log_active_metrics({"tdi_merged_rows": merged.shape[0], "tdi_merged_cols": merged.shape[1]})
    logger.info("Merged Censo + TDI dataset: %d rows x %d columns.", merged.shape[0], merged.shape[1])
    return merged


def merge_censo_saeb(
    df_model: pd.DataFrame,
    df_saeb: pd.DataFrame,
    cols_saeb: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Left-merge preprocessed Censo modeling data with longitudinal SAEB/IDEB metrics
    on ['CO_ENTIDADE', 'NU_ANO_CENSO'].
    """
    selected_saeb_cols = cols_saeb if cols_saeb is not None else SAEB_MERGE_COLUMNS
    merged = _merge_longitudinal_indicators(df_model, df_saeb, selected_saeb_cols, prefix="")
    log_active_metrics({"merged_rows": merged.shape[0], "merged_cols": merged.shape[1]})
    logger.info("Merged Censo + SAEB dataset: %d rows x %d columns.", merged.shape[0], merged.shape[1])
    return merged


def preprocess_modeling_data(
    df_censo: pd.DataFrame,
    df_saeb: Optional[pd.DataFrame] = None,
    df_afd: Optional[pd.DataFrame] = None,
    df_tdi: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Execute the complete preprocessing and feature engineering pipeline from notebooks/df_modeling.ipynb.

    Args:
        df_censo: Raw DataFrame queried from 'censo_consolidado'.
        df_saeb: Optional longitudinal DataFrame queried from 'saeb'. When provided, left-merges SAEB metrics.
        df_afd: Optional longitudinal DataFrame queried from 'afd_consolidado'.
        df_tdi: Optional longitudinal DataFrame queried from 'tdi_consolidado'.

    Returns:
        Preprocessed modeling DataFrame ready for downstream encoding/modeling.
    """
    log_active_metrics({"censo_raw_rows": df_censo.shape[0], "censo_raw_cols": df_censo.shape[1]})
    logger.info("Starting preprocessing on %d raw Censo rows...", df_censo.shape[0])
    df_proc = filter_and_clean_censo(df_censo)
    df_proc = compute_school_days(df_proc)
    df_proc = engineer_grouped_features(df_proc)
    df_model = drop_unused_columns(df_proc)

    if df_afd is not None and not df_afd.empty:
        df_model = merge_censo_afd(df_model, df_afd)

    if df_tdi is not None and not df_tdi.empty:
        df_model = merge_censo_tdi(df_model, df_tdi)

    if df_saeb is not None and not df_saeb.empty:
        df_model = merge_censo_saeb(df_model, df_saeb)

    logger.info("Preprocessing finished: final shape %d rows x %d columns.", df_model.shape[0], df_model.shape[1])
    return df_model
