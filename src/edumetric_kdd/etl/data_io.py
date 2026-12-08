"""
Data I/O module for raw ingestion (Censo Escolar CSVs and SAEB/IDEB XLSX)
and DuckDB read/write operations for ETL pipelines.
Database creation and initialization logic lives in etl.db_make.
"""
########################################################################################################################
#
# LIBRARIES
#
########################################################################################################################
import argparse
import glob
import os
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import duckdb
import pandas as pd

from edumetric_kdd.etl.db_make import create_duckdb_database
from edumetric_kdd.util.db_handler import DBConnection
from edumetric_kdd.util.util import configure_logging

logger = configure_logging(__name__)

########################################################################################################################
#
# RAW INGESTION FUNCTIONS
#
########################################################################################################################
def import_censo_csvs(
    csv_dir: str = "data/Censo Escolar/",
    db_path: str = "data/edumetric.db",
    storage_compatibility_version: str = "v1.0.0",
    recreate: bool = False,
    connection: Optional[duckdb.DuckDBPyConnection] = None,
) -> Dict[str, int]:
    """
    Read each Censo_<year>.csv file from csv_dir and load each into a separate
    table in the DuckDB database (censo_<year>).

    Args:
        csv_dir: Path to directory containing Censo_<year>.csv files.
        db_path: Path to DuckDB database file.
        storage_compatibility_version: Storage layout compatibility version (defaults to 'v1.0.0').
        recreate: If True, recreate the database file to ensure compatibility.
        connection: Optional existing DuckDB connection. If None, one is created.

    Returns:
        Dict mapping table names to their imported row counts.
    """
    should_close = False
    if connection is None:
        connection = create_duckdb_database(
            path=db_path,
            storage_compatibility_version=storage_compatibility_version,
            recreate=recreate,
        )
        should_close = True

    try:
        # Find all CSV files matching Censo_<year>.csv (case-insensitive extension)
        pattern_lower = os.path.join(csv_dir, "Censo_*.csv")
        pattern_upper = os.path.join(csv_dir, "Censo_*.CSV")
        candidate_files = sorted(set(glob.glob(pattern_lower) + glob.glob(pattern_upper)))

        file_regex = re.compile(r"^Censo_(\d{4})\.(?:csv|CSV)$", re.IGNORECASE)
        matched_files = []
        for file_path in candidate_files:
            file_name = os.path.basename(file_path)
            match = file_regex.match(file_name)
            if match:
                year = match.group(1)
                matched_files.append((year, file_path))

        matched_files.sort(key=lambda item: item[0])

        if not matched_files:
            logger.warning("No Censo_<year>.csv files found in %s", csv_dir)
            return {}

        logger.info("Found %d Censo CSV files to import from %s", len(matched_files), csv_dir)
        imported_counts: Dict[str, int] = {}

        for year, file_path in matched_files:
            table_name = f"censo_{year}"
            logger.info("Importing %s into table '%s'...", file_path, table_name)

            escaped_path = file_path.replace("'", "''")
            query = f"""
                CREATE OR REPLACE TABLE {table_name} AS
                SELECT * FROM read_csv(
                    '{escaped_path}',
                    delim=';',
                    header=True,
                    encoding='latin-1',
                    null_padding=True,
                    ignore_errors=True
                )
            """
            connection.execute(query)

            count_res = connection.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()
            count = count_res[0] if count_res else 0
            imported_counts[table_name] = count
            logger.info("Successfully loaded table '%s' with %d rows.", table_name, count)

        connection.execute("CHECKPOINT;")
        logger.info("Database checkpoint completed.")

        return imported_counts

    finally:
        if should_close:
            connection.close()
            logger.info("DuckDB connection closed.")


def _parse_ideb_escolas_xlsx(
    xlsx_path: str,
    header_row: int = 10,
) -> pd.DataFrame:
    """
    Parse the INEP IDEB/SAEB school-level .xlsx file
    (e.g. divulgacao_anos_finais_escolas_2025.xlsx) into a longitudinal Pandas DataFrame.
    Uses standard library zipfile + xml.etree.ElementTree.iterparse for fast, low-memory streaming.

    Args:
        xlsx_path: Path to the .xlsx file.
        header_row: 1-based row index containing machine-readable column names (default 10: SG_UF, CO_MUNICIPIO, ...).

    Returns:
        pd.DataFrame in longitudinal format (CO_ENTIDADE, CO_MUNICIPIO, NU_ANO_CENSO, VL_NOTA_MEDIA, ...).
    """
    ns_main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    ns = {"main": ns_main}

    tag_row = f"{{{ns_main}}}row"
    tag_c = f"{{{ns_main}}}c"
    tag_v = f"{{{ns_main}}}v"
    tag_t = f"{{{ns_main}}}t"

    int_columns = {"CO_MUNICIPIO", "ID_ESCOLA"}
    str_columns = {"SG_UF", "NO_MUNICIPIO", "NO_ESCOLA", "REDE"}

    with zipfile.ZipFile(xlsx_path, "r") as z:
        # 1. Load shared strings table
        shared_strings: List[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            ss_root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in ss_root.findall("main:si", ns):
                texts = [t.text or "" for t in si.findall(".//main:t", ns)]
                shared_strings.append("".join(texts))

        # 2. Locate first worksheet XML
        target_xml = "xl/worksheets/sheet1.xml"
        logger.info("Parsing worksheet '%s' from %s...", target_xml, xlsx_path)

        header_map: Dict[str, str] = {}
        ordered_columns: List[str] = []
        records: List[Dict[str, object]] = []

        with z.open(target_xml) as f:
            for _, elem in ET.iterparse(f, events=("end",)):
                if elem.tag == tag_row:
                    r_num = int(elem.attrib.get("r", "0"))
                    if r_num < header_row:
                        elem.clear()
                        continue
                    elif r_num == header_row:
                        for c in elem:
                            if c.tag == tag_c:
                                ref = c.attrib.get("r", "")
                                col_let = "".join(ch for ch in ref if ch.isalpha())
                                c_type = c.attrib.get("t", "")
                                v_el = c.find(tag_v)
                                if v_el is not None and v_el.text is not None:
                                    col_name = (
                                        shared_strings[int(v_el.text)]
                                        if c_type == "s"
                                        else v_el.text
                                    ).strip()
                                    if col_name:
                                        header_map[col_let] = col_name
                                        ordered_columns.append(col_name)
                    else:
                        row_data: Dict[str, object] = {}
                        for c in elem:
                            if c.tag == tag_c:
                                ref = c.attrib.get("r", "")
                                col_let = "".join(ch for ch in ref if ch.isalpha())
                                col_name = header_map.get(col_let)
                                if not col_name:
                                    continue

                                c_type = c.attrib.get("t", "")
                                v_el = c.find(tag_v)
                                raw_val = None
                                if v_el is not None and v_el.text is not None:
                                    raw_val = (
                                        shared_strings[int(v_el.text)]
                                        if c_type == "s"
                                        else v_el.text
                                    )
                                elif c_type == "inlineStr":
                                    t_el = c.find(f".//{tag_t}")
                                    if t_el is not None:
                                        raw_val = t_el.text

                                if raw_val is None:
                                    continue
                                raw_str = str(raw_val).strip()
                                if not raw_str or raw_str in ("-", "ND", "nd", "*", "**", "***"):
                                    continue

                                if col_name in int_columns:
                                    try:
                                        row_data[col_name] = int(float(raw_str))
                                    except ValueError:
                                        row_data[col_name] = None
                                elif col_name in str_columns:
                                    row_data[col_name] = raw_str
                                else:
                                    try:
                                        row_data[col_name] = round(float(raw_str.replace(",", ".")), 6)
                                    except ValueError:
                                        row_data[col_name] = None

                        # Only keep valid school rows (filters out trailing footnote rows at bottom of sheet)
                        if row_data.get("ID_ESCOLA") is not None and row_data.get("CO_MUNICIPIO") is not None:
                            records.append(row_data)

                    elem.clear()

        logger.info("Parsed %d school records across %d columns.", len(records), len(ordered_columns))

    df_wide = pd.DataFrame(records, columns=ordered_columns)
    for col in ordered_columns:
        if col in int_columns:
            df_wide[col] = pd.to_numeric(df_wide[col], errors="coerce").astype("Int64")
        elif col in str_columns:
            df_wide[col] = df_wide[col].astype("string")
        else:
            df_wide[col] = pd.to_numeric(df_wide[col], errors="coerce").astype("float64")

    # Standardize identification columns to match Censo Escolar:
    # ID_ESCOLA ("Código da Escola") -> CO_ENTIDADE
    # NO_ESCOLA ("Nome da Escola") -> NO_ENTIDADE
    df_wide = df_wide.rename(
        columns={
            "ID_ESCOLA": "CO_ENTIDADE",
            "NO_ESCOLA": "NO_ENTIDADE",
        }
    )

    # Convert from wide (year-suffixed columns) into standard longitudinal format (school x NU_ANO_CENSO),
    # prioritizing Nota Média Padronizada (VL_NOTA_MEDIA) alongside complementary annual SAEB/IDEB metrics.
    anos_saeb = sorted(
        {
            int(m.group(1))
            for col in df_wide.columns
            for m in [re.search(r"_(20\d{2})(?:_|$)", col)]
            if m
        }
    )

    id_cols = ["SG_UF", "CO_MUNICIPIO", "NO_MUNICIPIO", "CO_ENTIDADE", "NO_ENTIDADE", "REDE"]
    long_frames: List[pd.DataFrame] = []

    for ano in anos_saeb:
        df_ano = df_wide[id_cols].copy()
        df_ano.insert(0, "NU_ANO_CENSO", pd.Series(ano, index=df_wide.index, dtype="Int64"))

        # Main metric: Nota Média Padronizada (N)
        col_media = f"VL_NOTA_MEDIA_{ano}"
        df_ano["VL_NOTA_MEDIA"] = df_wide[col_media] if col_media in df_wide.columns else float("nan")

        # Complementary SAEB / IDEB metrics for the year
        metric_mapping = {
            "VL_NOTA_MATEMATICA": f"VL_NOTA_MATEMATICA_{ano}",
            "VL_NOTA_PORTUGUES": f"VL_NOTA_PORTUGUES_{ano}",
            "VL_OBSERVADO": f"VL_OBSERVADO_{ano}",
            "VL_INDICADOR_REND": f"VL_INDICADOR_REND_{ano}",
            "VL_PROJECAO": f"VL_PROJECAO_{ano}",
            "VL_APROVACAO_SI_4": f"VL_APROVACAO_{ano}_SI_4",
            "VL_APROVACAO_1": f"VL_APROVACAO_{ano}_1",
            "VL_APROVACAO_2": f"VL_APROVACAO_{ano}_2",
            "VL_APROVACAO_3": f"VL_APROVACAO_{ano}_3",
            "VL_APROVACAO_4": f"VL_APROVACAO_{ano}_4",
        }
        for target_col, src_col in metric_mapping.items():
            df_ano[target_col] = df_wide[src_col] if src_col in df_wide.columns else float("nan")

        long_frames.append(df_ano)

    df_long = pd.concat(long_frames, ignore_index=True)
    df_long = df_long.sort_values(["CO_ENTIDADE", "NU_ANO_CENSO"]).reset_index(drop=True)
    logger.info(
        "Transformed SAEB table into longitudinal format: %d rows (%d schools x %d years) and %d columns.",
        len(df_long),
        len(df_wide),
        len(anos_saeb),
        len(df_long.columns),
    )
    return df_long


def import_saeb_xlsx(
    xlsx_path: str = "data/IDEB/divulgacao_anos_finais_escolas_2025/divulgacao_anos_finais_escolas_2025.xlsx",
    table_name: str = "saeb",
    db_path: str = "data/edumetric.db",
    storage_compatibility_version: str = "v1.0.0",
    connection: Optional[duckdb.DuckDBPyConnection] = None,
) -> int:
    """
    Parse the IDEB/SAEB school-level .xlsx file and load its records into a dedicated DuckDB table.

    Args:
        xlsx_path: Path to the IDEB/SAEB schools .xlsx file.
        table_name: Target table name in DuckDB (defaults to 'saeb').
        db_path: Path to DuckDB database file.
        storage_compatibility_version: Storage layout compatibility version (defaults to 'v1.0.0').
        connection: Optional existing DuckDB connection. If None, one is created.

    Returns:
        int: Total number of rows imported into the table.
    """
    if not os.path.exists(xlsx_path):
        raise FileNotFoundError(f"SAEB/IDEB XLSX file not found at: {xlsx_path}")

    should_close = False
    if connection is None:
        connection = create_duckdb_database(
            path=db_path,
            storage_compatibility_version=storage_compatibility_version,
            recreate=False,
        )
        should_close = True

    try:
        logger.info("Reading and parsing SAEB/IDEB schools XLSX file: %s", xlsx_path)
        df = _parse_ideb_escolas_xlsx(xlsx_path)
        logger.info(
            "Creating table '%s' in %s with %d rows and %d columns...",
            table_name,
            db_path,
            len(df),
            len(df.columns),
        )

        connection.register("tmp_saeb_df", df)
        connection.execute(f"CREATE OR REPLACE TABLE {table_name} AS SELECT * FROM tmp_saeb_df")
        connection.unregister("tmp_saeb_df")

        count_res = connection.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()
        count = count_res[0] if count_res else 0

        connection.execute("CHECKPOINT;")
        logger.info("Successfully loaded table '%s' with %d rows.", table_name, count)
        return count

    finally:
        if should_close:
            connection.close()
            logger.info("DuckDB connection closed.")


_INEP_INT_COLUMNS = frozenset({"NU_ANO_CENSO", "CO_MUNICIPIO", "CO_ENTIDADE"})
_INEP_STR_COLUMNS = frozenset({
    "NO_REGIAO",
    "SG_UF",
    "NO_MUNICIPIO",
    "NO_ENTIDADE",
    "NO_CATEGORIA",
    "NO_DEPENDENCIA",
})


def _detect_inep_xlsx_layout(xlsx_path: str) -> Tuple[str, int, str, str, List[str]]:
    """
    Inspect an INEP school-indicator .xlsx workbook (AFD/TDI) to locate its first
    worksheet name, the 1-based header row containing CO_ENTIDADE & NU_ANO_CENSO,
    the column letter span, and ordered header names.
    """
    ns_main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    ns_rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    ns = {"main": ns_main}

    tag_row = f"{{{ns_main}}}row"
    tag_c = f"{{{ns_main}}}c"
    tag_v = f"{{{ns_main}}}v"
    tag_t = f"{{{ns_main}}}t"

    with zipfile.ZipFile(xlsx_path, "r") as z:
        shared_strings: List[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            ss_root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in ss_root.findall("main:si", ns):
                texts = [t.text or "" for t in si.findall(".//main:t", ns)]
                shared_strings.append("".join(texts))

        sheet_name = ""
        target_xml = "xl/worksheets/sheet1.xml"
        if "xl/workbook.xml" in z.namelist():
            wb_root = ET.fromstring(z.read("xl/workbook.xml"))
            first_sheet = wb_root.find(".//main:sheet", ns)
            if first_sheet is not None:
                sheet_name = first_sheet.attrib.get("name", "")
                rel_id = first_sheet.attrib.get(f"{{{ns_rel}}}id")
                if rel_id and "xl/_rels/workbook.xml.rels" in z.namelist():
                    rels_root = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
                    for rel in rels_root:
                        if rel.attrib.get("Id") == rel_id:
                            target = rel.attrib.get("Target", "").lstrip("/")
                            if target:
                                target_xml = target if target.startswith("xl/") else f"xl/{target}"
                            break

        with z.open(target_xml) as f:
            for _, elem in ET.iterparse(f, events=("end",)):
                if elem.tag == tag_row:
                    r_num = int(elem.attrib.get("r", "0"))
                    row_cells: List[Tuple[str, str]] = []
                    for c in elem:
                        if c.tag != tag_c:
                            continue
                        ref = c.attrib.get("r", "")
                        col_let = "".join(ch for ch in ref if ch.isalpha())
                        c_type = c.attrib.get("t", "")
                        v_el = c.find(tag_v)
                        raw_val: Optional[str] = None
                        if v_el is not None and v_el.text is not None:
                            raw_val = (
                                shared_strings[int(v_el.text)]
                                if c_type == "s"
                                else v_el.text
                            )
                        elif c_type == "inlineStr":
                            t_el = c.find(f".//{tag_t}")
                            if t_el is not None:
                                raw_val = t_el.text

                        if raw_val is not None:
                            cleaned = str(raw_val).strip()
                            if cleaned:
                                row_cells.append((col_let, cleaned))

                    elem.clear()
                    values_set = {val for _, val in row_cells}
                    if "CO_ENTIDADE" in values_set and "NU_ANO_CENSO" in values_set:
                        col_letters = [let for let, _ in row_cells if let]
                        ordered_cols = [val for _, val in row_cells]
                        if not col_letters:
                            raise ValueError(f"Could not determine column span in {xlsx_path}")
                        return sheet_name, r_num, col_letters[0], col_letters[-1], ordered_cols

    raise ValueError(f"Header row containing CO_ENTIDADE and NU_ANO_CENSO not found in {xlsx_path}")


def _import_inep_yearly_xlsx_dir(
    xlsx_dir: str,
    file_prefix: str,
    table_prefix: str,
    db_path: str = "data/edumetric.db",
    storage_compatibility_version: str = "v1.0.0",
    recreate: bool = False,
    connection: Optional[duckdb.DuckDBPyConnection] = None,
) -> Dict[str, int]:
    """
    Read each <file_prefix>_<year>.xlsx file from xlsx_dir using DuckDB's native read_xlsx
    and load it into '<table_prefix>_<year>' with typed BIGINT/VARCHAR/DOUBLE columns.
    """
    should_close = False
    if connection is None:
        connection = create_duckdb_database(
            path=db_path,
            storage_compatibility_version=storage_compatibility_version,
            recreate=recreate,
        )
        should_close = True

    try:
        candidate_files = sorted(
            set(
                glob.glob(os.path.join(xlsx_dir, f"{file_prefix}_*.xlsx"))
                + glob.glob(os.path.join(xlsx_dir, f"{file_prefix}_*.XLSX"))
            )
        )
        file_regex = re.compile(rf"^{re.escape(file_prefix)}_(\d{{4}})\.xlsx$", re.IGNORECASE)
        matched_files: List[Tuple[str, str]] = []
        for file_path in candidate_files:
            match = file_regex.match(os.path.basename(file_path))
            if match:
                matched_files.append((match.group(1), file_path))

        matched_files.sort(key=lambda item: item[0])
        if not matched_files:
            logger.warning("No %s_<year>.xlsx files found in %s", file_prefix, xlsx_dir)
            return {}

        logger.info("Found %d %s XLSX files to import from %s", len(matched_files), file_prefix, xlsx_dir)
        imported_counts: Dict[str, int] = {}

        for year, file_path in matched_files:
            table_name = f"{table_prefix}_{year}"
            sheet_name, header_row, first_col, last_col, ordered_cols = _detect_inep_xlsx_layout(file_path)
            logger.info(
                "Importing %s (sheet='%s', range=%s%d:%s) into table '%s'...",
                file_path,
                sheet_name,
                first_col,
                header_row,
                last_col,
                table_name,
            )

            select_exprs: List[str] = []
            for col in ordered_cols:
                escaped_col = col.replace('"', '""')
                if col in _INEP_INT_COLUMNS:
                    select_exprs.append(f'TRY_CAST(TRIM("{escaped_col}") AS BIGINT) AS "{escaped_col}"')
                elif col in _INEP_STR_COLUMNS:
                    select_exprs.append(f'NULLIF(TRIM("{escaped_col}"), \'\') AS "{escaped_col}"')
                else:
                    select_exprs.append(
                        f'ROUND(TRY_CAST(REPLACE(TRIM("{escaped_col}"), \',\', \'.\') AS DOUBLE), 6) AS "{escaped_col}"'
                    )

            escaped_path = file_path.replace("'", "''")
            sheet_arg = f"sheet='{sheet_name.replace(chr(39), chr(39) * 2)}', " if sheet_name else ""
            query = f"""
                CREATE OR REPLACE TABLE "{table_name}" AS
                SELECT {", ".join(select_exprs)}
                FROM read_xlsx(
                    '{escaped_path}',
                    {sheet_arg}range='{first_col}{header_row}:{last_col}',
                    header=true,
                    all_varchar=true,
                    stop_at_empty=true
                )
                WHERE TRY_CAST(TRIM("CO_ENTIDADE") AS BIGINT) IS NOT NULL
                  AND TRY_CAST(TRIM("NU_ANO_CENSO") AS BIGINT) IS NOT NULL
            """
            connection.execute(query)

            count_res = connection.execute(f'SELECT COUNT(*) FROM "{table_name}"').fetchone()
            count = count_res[0] if count_res else 0
            imported_counts[table_name] = count
            logger.info("Successfully loaded table '%s' with %d rows.", table_name, count)

        connection.execute("CHECKPOINT;")
        logger.info("Database checkpoint completed.")
        return imported_counts

    finally:
        if should_close:
            connection.close()
            logger.info("DuckDB connection closed.")


def import_afd_xlsx(
    afd_dir: str = "data/Docente/",
    db_path: str = "data/edumetric.db",
    storage_compatibility_version: str = "v1.0.0",
    recreate: bool = False,
    connection: Optional[duckdb.DuckDBPyConnection] = None,
) -> Dict[str, int]:
    """
    Import AFD_ESCOLAS_<year>.xlsx files from afd_dir into DuckDB tables 'afd_<year>'.
    """
    return _import_inep_yearly_xlsx_dir(
        xlsx_dir=afd_dir,
        file_prefix="AFD_ESCOLAS",
        table_prefix="afd",
        db_path=db_path,
        storage_compatibility_version=storage_compatibility_version,
        recreate=recreate,
        connection=connection,
    )


def import_tdi_xlsx(
    tdi_dir: str = "data/Distor/",
    db_path: str = "data/edumetric.db",
    storage_compatibility_version: str = "v1.0.0",
    recreate: bool = False,
    connection: Optional[duckdb.DuckDBPyConnection] = None,
) -> Dict[str, int]:
    """
    Import TDI_ESCOLAS_<year>.xlsx files from tdi_dir into DuckDB tables 'tdi_<year>'.
    """
    return _import_inep_yearly_xlsx_dir(
        xlsx_dir=tdi_dir,
        file_prefix="TDI_ESCOLAS",
        table_prefix="tdi",
        db_path=db_path,
        storage_compatibility_version=storage_compatibility_version,
        recreate=recreate,
        connection=connection,
    )


########################################################################################################################
#
# PIPELINE READ / WRITE I/O HELPERS
#
########################################################################################################################
def _format_select_columns(columns: Optional[Sequence[str]]) -> str:
    if not columns:
        return "*"
    quoted = [f'"{col.replace(chr(34), chr(34) * 2)}"' for col in columns]
    return ", ".join(quoted)


def load_censo_consolidado(
    db_handler: DBConnection,
    years: Sequence[Union[str, int]] = ("2019", "2022", "2023", "2025"),
    columns: Optional[Sequence[str]] = None,
    table_name: str = "censo_consolidado",
) -> pd.DataFrame:
    """
    Query consolidated Censo Escolar data for the given census years from DuckDB.

    Args:
        db_handler: Active DBConnection instance.
        years: Census years to select (default: ('2019', '2022', '2023', '2025')).
        columns: Optional subset of columns to retrieve. Defaults to all columns (*).
        table_name: Source table name (default: 'censo_consolidado').

    Returns:
        pd.DataFrame with the queried Censo Escolar records.
    """
    select_clause = _format_select_columns(columns)
    escaped_table = table_name.replace('"', '""')

    if years:
        year_literals = ", ".join(f"'{str(y).strip()}'" for y in years)
        sql_query = (
            f'SELECT {select_clause}\n'
            f'FROM "{escaped_table}"\n'
            f'WHERE NU_ANO_CENSO IN ({year_literals})'
        )
    else:
        sql_query = f'SELECT {select_clause}\nFROM "{escaped_table}"'

    logger.info("Loading '%s' from DuckDB for years=%s...", table_name, list(years))
    result = db_handler.run(query=sql_query)
    if "result" not in result:
        raise RuntimeError(f"Failed to query table '{table_name}' from DuckDB.")

    df = pd.DataFrame(result["result"])
    logger.info("Loaded %d rows and %d columns from '%s'.", df.shape[0], df.shape[1], table_name)
    return df


def _load_table(
    db_handler: DBConnection,
    table_name: str,
    columns: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Query all rows (and optional column subset) from a DuckDB table."""
    select_clause = _format_select_columns(columns)
    escaped_table = table_name.replace('"', '""')
    sql_query = f'SELECT {select_clause}\nFROM "{escaped_table}"'

    logger.info("Loading '%s' from DuckDB...", table_name)
    result = db_handler.run(query=sql_query)
    if "result" not in result:
        raise RuntimeError(f"Failed to query table '{table_name}' from DuckDB.")

    df = pd.DataFrame(result["result"])
    logger.info("Loaded %d rows and %d columns from '%s'.", df.shape[0], df.shape[1], table_name)
    return df


def load_saeb(
    db_handler: DBConnection,
    columns: Optional[Sequence[str]] = None,
    table_name: str = "saeb",
) -> pd.DataFrame:
    """
    Query longitudinal SAEB/IDEB school records from DuckDB.

    Args:
        db_handler: Active DBConnection instance.
        columns: Optional subset of columns to retrieve. Defaults to all columns (*).
        table_name: Source table name (default: 'saeb').

    Returns:
        pd.DataFrame with SAEB records.
    """
    return _load_table(db_handler=db_handler, table_name=table_name, columns=columns)


def load_afd(
    db_handler: DBConnection,
    columns: Optional[Sequence[str]] = None,
    table_name: str = "afd_consolidado",
) -> pd.DataFrame:
    """
    Query longitudinal AFD (Adequação da Formação Docente) records from DuckDB.
    """
    return _load_table(db_handler=db_handler, table_name=table_name, columns=columns)


def load_tdi(
    db_handler: DBConnection,
    columns: Optional[Sequence[str]] = None,
    table_name: str = "tdi_consolidado",
) -> pd.DataFrame:
    """
    Query longitudinal TDI (Taxa de Distorção Idade-Série) records from DuckDB.
    """
    return _load_table(db_handler=db_handler, table_name=table_name, columns=columns)


def save_dataframe_to_db(
    db_handler: DBConnection,
    df: pd.DataFrame,
    table_name: str = "df_modeling",
    inplace: bool = True,
) -> None:
    """
    Persist a processed Pandas DataFrame into a DuckDB table.

    Args:
        db_handler: Active writable DBConnection instance.
        df: DataFrame to persist.
        table_name: Target DuckDB table name.
        inplace: Whether to replace an existing table (True) or append (False).
    """
    logger.info("Writing DataFrame (%d rows x %d cols) to table '%s'...", df.shape[0], df.shape[1], table_name)
    db_handler.write(df=df, table_name=table_name, inplace=inplace)


########################################################################################################################
#
# MAIN EXECUTION
#
########################################################################################################################
def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Import raw Censo Escolar CSVs and SAEB/IDEB XLSX files into DuckDB."
    )
    parser.add_argument(
        "--db-path",
        default="data/edumetric.db",
        help="Path to DuckDB database file (default: data/edumetric.db).",
    )
    parser.add_argument(
        "--censo-dir",
        default="data/Censo Escolar/",
        help="Directory containing Censo_<year>.csv files.",
    )
    parser.add_argument(
        "--saeb-file",
        default="data/IDEB/divulgacao_anos_finais_escolas_2025/divulgacao_anos_finais_escolas_2025.xlsx",
        help="Path to the SAEB/IDEB school-level .xlsx file.",
    )
    parser.add_argument(
        "--afd-dir",
        default="data/Docente/",
        help="Directory containing AFD_ESCOLAS_<year>.xlsx files.",
    )
    parser.add_argument(
        "--tdi-dir",
        default="data/Distor/",
        help="Directory containing TDI_ESCOLAS_<year>.xlsx files.",
    )
    parser.add_argument(
        "--saeb-only",
        action="store_true",
        help="Import only the SAEB/IDEB XLSX file into the 'saeb' table.",
    )
    parser.add_argument(
        "--censo-only",
        action="store_true",
        help="Import only the Censo Escolar CSV files.",
    )
    parser.add_argument(
        "--afd-only",
        action="store_true",
        help="Import only the AFD XLSX files.",
    )
    parser.add_argument(
        "--tdi-only",
        action="store_true",
        help="Import only the TDI XLSX files.",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Recreate the DuckDB database file from scratch before importing.",
    )
    parser.add_argument(
        "--storage-version",
        default="v1.0.0",
        help="DuckDB storage compatibility version (default: v1.0.0).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    any_only = args.saeb_only or args.censo_only or args.afd_only or args.tdi_only
    do_censo = args.censo_only if any_only else True
    do_saeb = args.saeb_only if any_only else True
    do_afd = args.afd_only if any_only else True
    do_tdi = args.tdi_only if any_only else True

    results: Dict[str, int] = {}
    if do_censo:
        results.update(
            import_censo_csvs(
                csv_dir=args.censo_dir,
                db_path=args.db_path,
                storage_compatibility_version=args.storage_version,
                recreate=args.recreate,
            )
        )
    if do_saeb:
        results["saeb"] = import_saeb_xlsx(
            xlsx_path=args.saeb_file,
            table_name="saeb",
            db_path=args.db_path,
            storage_compatibility_version=args.storage_version,
        )
    if do_afd:
        results.update(
            import_afd_xlsx(
                afd_dir=args.afd_dir,
                db_path=args.db_path,
                storage_compatibility_version=args.storage_version,
                recreate=args.recreate and not do_censo,
            )
        )
    if do_tdi:
        results.update(
            import_tdi_xlsx(
                tdi_dir=args.tdi_dir,
                db_path=args.db_path,
                storage_compatibility_version=args.storage_version,
                recreate=args.recreate and not do_censo and not do_afd,
            )
        )

    print("\n--- Import Summary ---")
    for tbl, row_cnt in results.items():
        print(f"Table '{tbl}': {row_cnt:,} rows")
    print(f"Total tables imported: {len(results)}")
