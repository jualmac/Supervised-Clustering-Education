"""
Shared pytest fixtures for EduMetric-KDD unit and end-to-end tests.
All fixtures run in isolated temporary directories (`tmp_path`) so production
databases (`data/edumetric.db`, `data/mlflow.db`) and `./mlruns/` are never touched.
"""
import os
import sys
from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from etl.aggregate_censo import aggregate_censo_tables
from etl.data_io import import_censo_csvs
from etl.db_make import create_duckdb_database
from etl.preprocess import COLS_TRATAMENTO_LIXO, SELECTED_CENSO_COLUMNS
from pipelines.pipeline_encoding import ALL_CATEGORICAL_COLS
from util.db_handler import DBConnection


def _build_raw_censo_row(
    school_idx: int,
    year: int,
    tp_dependencia: int = 2,
    tp_situacao: int = 1,
    tp_regulamentacao: int = 1,
    in_regular: int = 1,
) -> Dict[str, object]:
    """Build a single synthetic raw Censo Escolar row matching SELECTED_CENSO_COLUMNS."""
    row: Dict[str, object] = {col: 0 for col in SELECTED_CENSO_COLUMNS}

    uf = 11 + (school_idx % 5)
    mun = uf * 100000 + (school_idx % 12) + 1
    dist = mun * 100 + (school_idx % 3) + 1
    salas = 4 + (school_idx % 10)
    esgoto = 1 if school_idx % 3 != 0 else 0
    lab_ciencias = 1 if school_idx % 2 == 0 else 0
    lab_info = 1 if school_idx % 3 != 0 else 0
    quadra = 1 if school_idx % 2 == 0 else 0

    row.update({
        "NU_ANO_CENSO": year,
        "CO_REGIAO": 1 + (school_idx % 5),
        "CO_UF": uf,
        "CO_MUNICIPIO": mun,
        "CO_DISTRITO": dist,
        "CO_ENTIDADE": 10000000 + school_idx,
        "TP_DEPENDENCIA": tp_dependencia,
        "TP_CATEGORIA_ESCOLA_PRIVADA": 1 if tp_dependencia == 4 else np.nan,
        "TP_LOCALIZACAO": 1 if school_idx % 4 != 0 else 2,
        "TP_LOCALIZACAO_DIFERENCIADA": 0,
        "TP_SITUACAO_FUNCIONAMENTO": tp_situacao,
        "TP_REGULAMENTACAO": tp_regulamentacao,
        "TP_RESPONSAVEL_REGULAMENTACAO": 2,
        "IN_LOCAL_FUNC_PREDIO_ESCOLAR": 1,
        "TP_OCUPACAO_PREDIO_ESCOLAR": 1,
        "IN_PREDIO_COMPARTILHADO": 0,
        "IN_VINCULO_SECRETARIA_EDUCACAO": 1,
        "IN_AGUA_POTAVEL": 1,
        "IN_AGUA_REDE_PUBLICA": 1,
        "IN_ENERGIA_REDE_PUBLICA": 1,
        "IN_ESGOTO_REDE_PUBLICA": esgoto,
        "IN_LIXO_SERVICO_COLETA": 1,
        "IN_TRATAMENTO_LIXO_SEPARACAO": 1 if school_idx % 2 == 0 else 0,
        "IN_BANHEIRO": 1,
        "IN_COZINHA": 1,
        "IN_REFEITORIO": 1,
        "IN_BIBLIOTECA": 1 if school_idx % 3 != 0 else 0,
        "IN_LABORATORIO_CIENCIAS": lab_ciencias,
        "IN_LABORATORIO_INFORMATICA": lab_info,
        "IN_QUADRA_ESPORTES": quadra,
        "IN_QUADRA_ESPORTES_COBERTA": 1 if (quadra and school_idx % 4 == 0) else 0,
        "IN_INTERNET": 1,
        "IN_INTERNET_APRENDIZAGEM": 1,
        "TP_REDE_LOCAL": 3,
        "IN_BANDA_LARGA": 1 if school_idx % 10 != 0 else np.nan,
        "IN_ALIMENTACAO": 1,
        "IN_PROPOSTA_PEDAGOGICA": 0,
        "TP_PROPOSTA_PEDAGOGICA": 1,
        "IN_MEDIACAO_PRESENCIAL": 1,
        "IN_REGULAR": in_regular,
        "QT_SALAS_UTILIZADAS": salas,
        "QT_SALAS_UTILIZA_CLIMATIZADAS": max(0, salas - (school_idx % 4)),
        "QT_SALAS_UTILIZADAS_ACESSIVEIS": max(0, salas // 2),
        "QT_EQUIP_TV": 2 + (school_idx % 5),
        "QT_EQUIP_MULTIMIDIA": 1 + (school_idx % 4),
        "QT_DESKTOP_ALUNO": 5 + (school_idx % 15),
        "QT_PROF_PEDAGOGIA": 2 + (school_idx % 4),
        "QT_PROF_GESTAO": 1 + (school_idx % 3),
        "IN_MATERIAL_PED_MULTIMIDIA": 1,
        "IN_MATERIAL_PED_CIENTIFICO": lab_ciencias,
        "IN_MATERIAL_PED_JOGOS": 1 if school_idx % 2 == 0 else 0,
        "IN_ORGAO_CONSELHO_ESCOLAR": 1,
        "IN_REDES_SOCIAIS": 1,
    })

    # Format dates: 2-digit year in 2023 (matching INEP microdata), 4-digit in other years
    if year == 2023:
        row["DT_ANO_LETIVO_INICIO"] = "06FEB23:00:00:00"
        row["DT_ANO_LETIVO_TERMINO"] = "15DEC23:00:00:00"
    else:
        row["DT_ANO_LETIVO_INICIO"] = f"04FEB{year}:00:00:00"
        row["DT_ANO_LETIVO_TERMINO"] = f"20DEC{year}:00:00:00"

    # Inject edge cases that preprocessing must handle cleanly:
    if school_idx == 1 and year == 2019:
        row["DT_ANO_LETIVO_INICIO"] = "0"
        row["DT_ANO_LETIVO_TERMINO"] = "0"
    if school_idx == 2 and year == 2022:
        # Implausible < 100 days typo -> must become NaN
        row["DT_ANO_LETIVO_INICIO"] = "01DEC2022:00:00:00"
        row["DT_ANO_LETIVO_TERMINO"] = "10DEC2022:00:00:00"
    if school_idx == 3 and year == 2025:
        # Implausible > 366 days typo -> must become NaN
        row["DT_ANO_LETIVO_INICIO"] = "01JAN2024:00:00:00"
        row["DT_ANO_LETIVO_TERMINO"] = "20DEC2025:00:00:00"
    if school_idx == 4 and year == 2023:
        # Sentinel 88888 / 99999 and sentinel 9 in IN_* / TP_*
        row["QT_DESKTOP_ALUNO"] = 88888
        row["TP_OCUPACAO_PREDIO_ESCOLAR"] = 99999
        row["IN_EXAME_SELECAO"] = 9
        row["TP_REDE_LOCAL"] = 9
        row["TP_PROPOSTA_PEDAGOGICA"] = 9
        for lixo_col in COLS_TRATAMENTO_LIXO:
            row[lixo_col] = 9
        # All materials = 9 -> group QT_MATERIAIS_PEDAGOGICOS must stay NaN (not 99 or 0)
        for mat_col in (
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
        ):
            row[mat_col] = 9
    if school_idx == 5 and year == 2019:
        row["QT_SALAS_UTILIZADAS"] = 0  # Zero-denominator guard test

    return row


@pytest.fixture
def raw_censo_and_saeb_files(tmp_path: Path):
    """
    Create raw Censo_<year>.csv files (2019, 2022, 2023, 2025) and longitudinal SAEB DataFrame.
    Includes 40 valid public active regular schools + 8 invalid schools to test cohort filtering.
    """
    censo_dir = tmp_path / "censo"
    censo_dir.mkdir(parents=True, exist_ok=True)
    years = (2019, 2022, 2023, 2025)
    rng = np.random.default_rng(42)

    saeb_rows = []
    for year in years:
        year_rows = []
        for s_idx in range(40):
            r = _build_raw_censo_row(s_idx, year)
            year_rows.append(r)

            saeb_year = 2021 if year == 2022 else year
            target_val = (
                4.1
                + 0.45 * float(r["IN_ESGOTO_REDE_PUBLICA"])
                + 0.35 * float(r["IN_LABORATORIO_CIENCIAS"])
                + 0.05 * float(r["QT_SALAS_UTILIZADAS"])
                + 0.25 * float(r["IN_QUADRA_ESPORTES"])
                + float(rng.normal(0, 0.12))
            )
            saeb_rows.append({
                "NU_ANO_CENSO": saeb_year,
                "CO_ENTIDADE": int(r["CO_ENTIDADE"]),
                "VL_NOTA_MEDIA": round(target_val, 4),
                "VL_NOTA_MATEMATICA": round(220.0 + 10.0 * target_val, 2),
                "VL_NOTA_PORTUGUES": round(215.0 + 10.0 * target_val, 2),
                "VL_INDICADOR_REND": 0.91,
                "VL_OBSERVADO": round(target_val * 0.91, 2),
            })

        # Add invalid schools that must be filtered out:
        # 40-41: Private schools (TP_DEPENDENCIA=4)
        year_rows.append(_build_raw_censo_row(40, year, tp_dependencia=4))
        year_rows.append(_build_raw_censo_row(41, year, tp_dependencia=4))
        # 42-43: Inactive in 2023 (TP_SITUACAO_FUNCIONAMENTO=2) -> must drop across ALL years
        year_rows.append(_build_raw_censo_row(42, year, tp_situacao=2 if year == 2023 else 1))
        year_rows.append(_build_raw_censo_row(43, year, tp_situacao=3 if year == 2025 else 1))
        # 44-45: Unregulated (TP_REGULAMENTACAO=0)
        year_rows.append(_build_raw_censo_row(44, year, tp_regulamentacao=0))
        year_rows.append(_build_raw_censo_row(45, year, tp_regulamentacao=0))
        # 46-47: Non-regular (IN_REGULAR=0)
        year_rows.append(_build_raw_censo_row(46, year, in_regular=0))
        year_rows.append(_build_raw_censo_row(47, year, in_regular=0))

        # School 39 gets NaN target in 2025 only to test dropna(subset=[target_column])
        if year == 2025:
            saeb_rows[-1]["VL_NOTA_MEDIA"] = np.nan

        df_year = pd.DataFrame(year_rows)
        csv_path = censo_dir / f"Censo_{year}.csv"
        df_year.to_csv(csv_path, sep=";", index=False, encoding="latin-1")

    df_saeb = pd.DataFrame(saeb_rows)
    return {
        "censo_dir": str(censo_dir),
        "df_saeb": df_saeb,
        "valid_school_ids": {10000000 + i for i in range(40)},
        "invalid_school_ids": {10000000 + i for i in range(40, 48)},
    }


@pytest.fixture
def populated_test_db(tmp_path: Path, raw_censo_and_saeb_files) -> str:
    """Create an isolated DuckDB database populated with censo_<year>, censo_consolidado, and saeb."""
    db_path = str(tmp_path / "test_edumetric.db")
    conn = create_duckdb_database(path=db_path, recreate=True)
    conn.close()

    import_censo_csvs(csv_dir=raw_censo_and_saeb_files["censo_dir"], db_path=db_path)
    aggregate_censo_tables(db_path=db_path, target_table="censo_consolidado")

    db_conn = DBConnection(path=db_path, read_only=False)
    try:
        db_conn.write(raw_censo_and_saeb_files["df_saeb"], table_name="saeb", inplace=True)
    finally:
        db_conn.close()

    return db_path


@pytest.fixture
def synthetic_modeling_df() -> pd.DataFrame:
    """
    Create a clean 120-school x 3-year (360 rows) preprocessed-schema DataFrame
    with nullable Int64 categoricals, missing values, and clusterable signal.
    """
    rng = np.random.default_rng(42)
    rows = []
    for s in range(120):
        uf = 11 + (s % 5)
        mun = uf * 10000 + (s % 15)
        dist = mun * 100 + (s % 3)
        dep = 2 if s % 2 == 0 else 3
        esgoto = 1 if s % 3 != 0 else 0
        salas = float(5 + (s % 12))
        lab_c = 1 if s % 3 == 0 else 0
        prop_clim = float((s % 5) / 4.0)

        for y in (2019, 2021, 2023):
            row = {
                "CO_ENTIDADE": 1000000 + s,
                "NU_ANO_CENSO": y,
                "CO_REGIAO": 1 + (s % 5),
                "CO_UF": uf,
                "CO_MUNICIPIO": mun,
                "CO_DISTRITO": dist,
                "TP_DEPENDENCIA": dep,
                "TP_LOCALIZACAO": 1 if s % 4 != 0 else 2,
                "TP_LOCALIZACAO_DIFERENCIADA": 0,
                "TP_RESPONSAVEL_REGULAMENTACAO": 2,
                "IN_LOCAL_FUNC_PREDIO_ESCOLAR": 1,
                "TP_OCUPACAO_PREDIO_ESCOLAR": 1 if s % 20 != 0 else pd.NA,
                "IN_PREDIO_COMPARTILHADO": 0,
                "IN_AGUA_POTAVEL": 1,
                "IN_AGUA_REDE_PUBLICA": 1,
                "IN_ENERGIA_REDE_PUBLICA": 1,
                "IN_ESGOTO_REDE_PUBLICA": esgoto,
                "IN_LIXO_SERVICO_COLETA": 1,
                "IN_LABORATORIO_CIENCIAS": lab_c,
                "IN_LABORATORIO_INFORMATICA": 1 if s % 2 == 0 else 0,
                "IN_QUADRA_ESPORTES": 1 if s % 2 == 0 else 0,
                "IN_QUADRA_ESPORTES_COBERTA": 1 if s % 4 == 0 else 0,
                "IN_SALA_ATENDIMENTO_ESPECIAL": 0,
                "IN_INTERNET_APRENDIZAGEM": 1,
                "TP_REDE_LOCAL": 3,
                "IN_BANDA_LARGA": 1 if s % 15 != 0 else pd.NA,
                "IN_ALIMENTACAO": 1,
                "IN_EDUCACAO_INDIGENA": 0,
                "IN_EXAME_SELECAO": 0,
                "TP_PROPOSTA_PEDAGOGICA": 1,
                "TP_AEE": 0,
                "TP_ATIVIDADE_COMPLEMENTAR": 0,
                "IN_MEDIACAO_PRESENCIAL": 1,
                "IN_MEDIACAO_SEMIPRESENCIAL": 0,
                "IN_MEDIACAO_EAD": 0,
                "IN_EJA": 0,
                "IN_BIBLIOTECA_OU_LEITURA": 1 if s % 3 != 0 else 0,
                "IN_LOCAL_FUNC_PRECARIO": 0,
                "QT_SALAS_UTILIZADAS": salas,
                "QT_DIAS_LETIVOS": 200.0 if s % 10 != 0 else np.nan,
                "QT_VINCULOS_ORGAOS": 1.0,
                "QT_FONTES_AGUA_ALT": 0.0,
                "QT_FONTES_ENERGIA_ALT": 0.0,
                "QT_DESCARTE_LIXO_PRECARIO": 0.0,
                "QT_TRATAMENTO_LIXO": 1.0,
                "QT_INFRA_ADMINISTRATIVA": float(2 + (s % 4)),
                "QT_INFRA_HIGIENE": 2.0,
                "QT_INFRA_ALIMENTACAO": 2.0,
                "QT_INFRA_ESPORTE_LAZER": float(s % 5),
                "QT_INFRA_ARTES_CULTURA": float(s % 3),
                "QT_ITENS_ACESSIBILIDADE": float(s % 6),
                "QT_EQUIP_ADMIN": 3.0,
                "QT_EQUIP_AUDIOVISUAL_TOTAL": float(2 + (s % 8)),
                "QT_PC_ALUNO_TOTAL": float(s % 25),
                "QT_MODALIDADES_INTERNET": float(1 + (s % 4)),
                "QT_PROF_APOIO_OPERACIONAL": float(2 + (s % 6)),
                "QT_PROF_SUPORTE_ESPECIALIZADO": float(s % 3),
                "QT_PROF_PEDAGOGICO_GESTAO": float(1 + (s % 5)),
                "QT_MATERIAIS_PEDAGOGICOS": float(2 + (s % 6)),
                "QT_COTAS_RESERVA": 0.0,
                "QT_ORGAOS_COLEGIADOS": float(1 + (s % 3)),
                "QT_INTEGRACAO_COMUNIDADE": float(s % 3),
                "PROP_SALAS_CLIMATIZADAS": prop_clim,
                "PROP_SALAS_ACESSIVEIS": float((s % 3) / 2.0),
            }
            target = (
                4.3
                + 0.45 * esgoto
                + 0.04 * salas
                + 0.30 * lab_c
                + 0.25 * prop_clim
                + float(rng.normal(0, 0.15))
            )
            row["VL_NOTA_MEDIA"] = target
            rows.append(row)

    df = pd.DataFrame(rows)
    for col in ALL_CATEGORICAL_COLS:
        df[col] = pd.array(df[col], dtype="Int64")
    return df


@pytest.fixture
def isolated_mlflow_uri(tmp_path: Path):
    """Provide an isolated SQLite MLflow URI & artifact root in tmp_path."""
    mlflow_db = tmp_path / "mlflow_test.db"
    artifacts_dir = tmp_path / "mlruns_test"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    uri = f"sqlite:///{mlflow_db}"
    exp_name = "edumetric_pytest"

    mlflow.set_tracking_uri(uri)
    if mlflow.get_experiment_by_name(exp_name) is None:
        mlflow.create_experiment(exp_name, artifact_location=artifacts_dir.as_uri())

    yield {"tracking_uri": uri, "experiment_name": exp_name, "artifacts_dir": artifacts_dir}

    while mlflow.active_run() is not None:
        mlflow.end_run()
