"""
Unit tests for DuckDB handler, schema verification, Censo aggregation,
domain preprocessing/cleaning, and leak-free GroupShuffleSplit.
"""
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from edumetric_kdd.etl.aggregate_censo import aggregate_censo_tables
from edumetric_kdd.etl.preprocess import SELECTED_CENSO_COLUMNS, preprocess_modeling_data
from edumetric_kdd.etl.verify_columns import verify_censo_columns
from edumetric_kdd.pipelines.pipeline_data import run_data_pipeline, run_train_test_split
from edumetric_kdd.util.db_handler import DBConnection


def test_db_connection_crud(tmp_path: Path) -> None:
    """Verify DBConnection connect, query, write (replace & schema-aligned append), and drop."""
    db_file = str(tmp_path / "crud.db")
    con = duckdb.connect(db_file)
    con.execute("CREATE TABLE seed (id INTEGER, name VARCHAR);")
    con.execute("INSERT INTO seed VALUES (1, 'a');")
    con.close()

    db = DBConnection(path=db_file, read_only=False)
    try:
        res_single = db.run("SELECT * FROM seed")
        assert len(res_single["result"]) == 1

        res_multi = db.run({"cnt": "SELECT COUNT(*) AS n FROM seed"})
        assert int(res_multi["cnt"]["n"].iloc[0]) == 1

        df1 = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
        db.write(df1, table_name="items", inplace=True)

        # Append with missing column 'b' and extra column 'c' -> aligned safely
        df2 = pd.DataFrame({"a": [3], "c": [99]})
        db.write(df2, table_name="items", inplace=False)

        out = db.run("SELECT a, b FROM items ORDER BY a")["result"]
        assert list(out["a"]) == [1, 2, 3]
        assert pd.isna(out["b"].iloc[2])

        db.drop({"table": ["items"]})
        remaining = db.run(
            "SELECT table_name FROM information_schema.tables WHERE table_schema='main'"
        )["result"]["table_name"].tolist()
        assert "items" not in remaining
    finally:
        db.close()


def test_verify_and_aggregate_censo(tmp_path: Path, populated_test_db: str) -> None:
    """Verify schema verification (pass & mismatch) and Censo consolidation row counts."""
    diff_log = str(tmp_path / "col_diff.log")
    assert verify_censo_columns(db_path=populated_test_db, log_path=diff_log) is True

    agg = aggregate_censo_tables(db_path=populated_test_db, target_table="censo_agg_check")
    assert agg["years"] == 4
    assert agg["total_rows"] == 4 * 48

    # Inject a schema mismatch into censo_2025 and verify verify_censo_columns detects it
    con = duckdb.connect(populated_test_db)
    con.execute("ALTER TABLE censo_2025 ADD COLUMN EXTRA_TEST_COL INTEGER DEFAULT 0;")
    con.close()

    assert verify_censo_columns(db_path=populated_test_db, log_path=diff_log) is False
    assert Path(diff_log).exists()
    assert "EXTRA_TEST_COL" in Path(diff_log).read_text(encoding="utf-8")


def test_preprocess_sentinels_dates_and_cohort_filters(
    populated_test_db: str,
    raw_censo_and_saeb_files,
) -> None:
    """Verify cohort filtering, 2022->2021 proxy, INEP 9/88888/99999 cleaning, and 2023 dates."""
    db = DBConnection(path=populated_test_db, read_only=True)
    try:
        df_censo = db.run("SELECT * FROM censo_consolidado")["result"]
        df_saeb = db.run("SELECT * FROM saeb")["result"]
        df_afd = db.run("SELECT * FROM afd_consolidado")["result"]
        df_tdi = db.run("SELECT * FROM tdi_consolidado")["result"]
    finally:
        db.close()

    assert len(df_afd) == 160
    assert len(df_tdi) == 160

    df_proc = preprocess_modeling_data(df_censo=df_censo, df_saeb=df_saeb, df_afd=df_afd, df_tdi=df_tdi)

    retained_ids = set(df_proc["CO_ENTIDADE"].unique())
    assert retained_ids == raw_censo_and_saeb_files["valid_school_ids"]
    assert retained_ids.isdisjoint(raw_censo_and_saeb_files["invalid_school_ids"])
    assert sorted(df_proc["NU_ANO_CENSO"].unique().tolist()) == [2019, 2021, 2023, 2025]

    # Sentinel 9, 88888, 99999 cleanup
    assert df_proc["QT_MATERIAIS_PEDAGOGICOS"].max() <= 11
    assert 9 not in df_proc["IN_EXAME_SELECAO"].dropna().unique()
    assert 9 not in df_proc["TP_REDE_LOCAL"].dropna().unique()
    assert 9 not in df_proc["TP_PROPOSTA_PEDAGOGICA"].dropna().unique()
    assert 99999 not in df_proc["TP_OCUPACAO_PREDIO_ESCOLAR"].dropna().unique()

    # School 4 in 2023 had all materials == 9 -> must be NaN (not 99 or 0)
    s4_2023 = df_proc[(df_proc["CO_ENTIDADE"] == 10000004) & (df_proc["NU_ANO_CENSO"] == 2023)]
    assert pd.isna(s4_2023["QT_MATERIAIS_PEDAGOGICOS"].iloc[0])
    assert pd.isna(s4_2023["QT_TRATAMENTO_LIXO"].iloc[0])

    # 2023 2-digit dates parsed properly; typos (<100 or >366) masked to NaN
    dias_2023 = df_proc[df_proc["NU_ANO_CENSO"] == 2023]["QT_DIAS_LETIVOS"]
    assert dias_2023.notna().all()
    assert ((dias_2023 >= 100) & (dias_2023 <= 366)).all()

    s2_2021 = df_proc[(df_proc["CO_ENTIDADE"] == 10000002) & (df_proc["NU_ANO_CENSO"] == 2021)]
    s3_2025 = df_proc[(df_proc["CO_ENTIDADE"] == 10000003) & (df_proc["NU_ANO_CENSO"] == 2025)]
    assert pd.isna(s2_2021["QT_DIAS_LETIVOS"].iloc[0])
    assert pd.isna(s3_2025["QT_DIAS_LETIVOS"].iloc[0])

    # Zero-denominator safety on QT_SALAS_UTILIZADAS == 0
    s5_2019 = df_proc[(df_proc["CO_ENTIDADE"] == 10000005) & (df_proc["NU_ANO_CENSO"] == 2019)]
    assert float(s5_2019["PROP_SALAS_CLIMATIZADAS"].iloc[0]) == 0.0
    assert float(s5_2019["PROP_SALAS_ACESSIVEIS"].iloc[0]) == 0.0

    # AFD & TDI '--' sentinels parsed to NaN while valid rows stay populated
    s6_2023 = df_proc[(df_proc["CO_ENTIDADE"] == 10000006) & (df_proc["NU_ANO_CENSO"] == 2023)]
    assert pd.isna(s6_2023["AFD_FUN_AF_CAT_1"].iloc[0])
    assert pd.isna(s6_2023["TDI_FUN_AF_CAT_0"].iloc[0])
    s1_2023 = df_proc[(df_proc["CO_ENTIDADE"] == 10000001) & (df_proc["NU_ANO_CENSO"] == 2023)]
    assert float(s1_2023["AFD_FUN_AF_CAT_1"].iloc[0]) == 46.0
    assert float(s1_2023["TDI_FUN_AF_CAT_0"].iloc[0]) == 6.0


def test_run_data_pipeline_and_leak_free_split(populated_test_db: str) -> None:
    """Verify end-to-end ETL execution, target leakage removal, DB persistence, and GroupShuffleSplit."""
    df_model = run_data_pipeline(
        db_path=populated_test_db,
        save_to_db=True,
        output_table="df_modeling_test",
        track_mlflow=False,
    )

    # 40 valid schools x 4 years = 160 minus 1 NaN target row (school 39 in 2025)
    assert len(df_model) == 159
    for leak_col in ("VL_NOTA_MATEMATICA", "VL_NOTA_PORTUGUES", "VL_INDICADOR_REND", "VL_OBSERVADO"):
        assert leak_col not in df_model.columns
    for new_col in (
        "AFD_FUN_AF_CAT_1",
        "AFD_FUN_AF_CAT_2",
        "AFD_FUN_AF_CAT_3",
        "AFD_FUN_AF_CAT_4",
        "AFD_FUN_AF_CAT_5",
        "TDI_FUN_AF_CAT_0",
    ):
        assert new_col in df_model.columns
    assert "VL_NOTA_MEDIA" in df_model.columns
    assert df_model["VL_NOTA_MEDIA"].notna().all()

    con = duckdb.connect(populated_test_db, read_only=True)
    saved_cnt = con.execute("SELECT COUNT(*) FROM df_modeling_test").fetchone()[0]
    con.close()
    assert saved_cnt == 159

    X_train, X_test, y_train, y_test = run_train_test_split(
        df=df_model,
        target_column="VL_NOTA_MEDIA",
        group_column="CO_ENTIDADE",
        test_size=0.2,
        random_state=42,
    )
    assert len(X_train) + len(X_test) == len(df_model)
    assert set(X_train["CO_ENTIDADE"]).isdisjoint(set(X_test["CO_ENTIDADE"]))

    with pytest.raises(ValueError, match="Target column"):
        run_train_test_split(df_model.drop(columns=["VL_NOTA_MEDIA"]))
