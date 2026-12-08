"""
Script to verify if all 'censo_<year>' tables in DuckDB have the exact same columns.
If differences exist, writes detailed column comparison to a log file.
"""
########################################################################################################################
#                                                                  
# LIBRARIES
#
########################################################################################################################
import argparse
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Set, Tuple

import duckdb

from edumetric_kdd.observability.mlflow_sevice import log_active_artifact
from edumetric_kdd.util.util import configure_logging

logger = configure_logging(__name__, log_file="logs/column_differences.log")

########################################################################################################################
#                                                                  
# FUNCTIONS
#
########################################################################################################################
def connect_with_fallback(db_path: str = "data/edumetric.db") -> Tuple[duckdb.DuckDBPyConnection, bool, str]:
    """
    Connect to DuckDB database in read-only mode.
    If the file is locked by an external process (e.g., DBeaver), creates a temporary
    snapshot copy, connects to it, and marks it for cleanup.

    Returns:
        Tuple of (connection, is_temp_copy, active_path)
    """
    try:
        con = duckdb.connect(db_path, read_only=True)
        return con, False, db_path
    except duckdb.IOException as e:
        if "lock" in str(e).lower():
            logger.warning(
                "Database file %s is locked by an external tool (e.g. DBeaver). "
                "Creating temporary read-only snapshot for inspection.",
                db_path,
            )
            temp_dir = tempfile.gettempdir()
            temp_db = os.path.join(temp_dir, f"temp_inspect_{os.getpid()}.db")
            shutil.copy2(db_path, temp_db)
            con = duckdb.connect(temp_db, read_only=True)
            return con, True, temp_db
        raise


def get_yearly_table_columns(
    con: duckdb.DuckDBPyConnection,
    prefix: str = "censo",
) -> Dict[str, List[str]]:
    """
    Retrieve all '<prefix>_<year>' tables and their column lists in order.
    """
    escaped_prefix = prefix.replace("'", "''")
    table_rows = con.execute(f"""
        SELECT table_name 
        FROM information_schema.tables 
        WHERE table_schema = 'main'
          AND LOWER(table_name) LIKE LOWER('{escaped_prefix}_%')
        ORDER BY table_name;
    """).fetchall()

    year_table_pattern = re.compile(rf"^{re.escape(prefix)}_(\d{{4}})$", re.IGNORECASE)
    yearly_tables = [row[0] for row in table_rows if year_table_pattern.match(row[0])]
    yearly_tables.sort(key=lambda name: int(year_table_pattern.match(name).group(1)))

    table_columns: Dict[str, List[str]] = {}
    for table in yearly_tables:
        info_rows = con.execute(f"PRAGMA table_info('{table}')").fetchall()
        # info_rows format: (cid, name, type, notnull, dflt_value, pk)
        col_names = [r[1] for r in info_rows]
        table_columns[table] = col_names

    return table_columns


def get_censo_table_columns(con: duckdb.DuckDBPyConnection) -> Dict[str, List[str]]:
    """
    Retrieve all 'censo_<year>' tables and their column lists in order.
    """
    return get_yearly_table_columns(con, prefix="censo")


def verify_censo_columns(
    db_path: str = "data/edumetric.db",
    log_path: str = "logs/column_differences.log",
) -> bool:
    """
    Verify if all censo_<year> tables have identical columns.
    Writes detailed discrepancies to log_path if differences are found.

    Args:
        db_path: Path to DuckDB database file.
        log_path: Path to log file for writing differences.

    Returns:
        True if all tables have identical column names in identical order, False otherwise.
    """
    log_dir = os.path.dirname(log_path)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)

    con, is_temp, active_path = connect_with_fallback(db_path)
    try:
        table_columns = get_censo_table_columns(con)
    finally:
        con.close()
        if is_temp and os.path.exists(active_path):
            try:
                os.remove(active_path)
            except OSError:
                pass

    if not table_columns:
        msg = f"No 'censo_<year>' tables found in database {db_path}."
        logger.error(msg)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"\n[ERROR] {msg}\n")
        return False

    tables = list(table_columns.keys())
    first_table = tables[0]
    first_cols = table_columns[first_table]

    # Check exact match (both set of columns and order)
    all_exact_match = all(table_columns[t] == first_cols for t in tables)

    if all_exact_match:
        logger.info(
            "VERIFICATION PASSED: All %d 'censo_<year>' tables have the exact same %d columns in the same order.",
            len(tables),
            len(first_cols),
        )
        return True

    # Build comprehensive difference report
    all_columns_union: Set[str] = set()
    for cols in table_columns.values():
        all_columns_union.update(cols)

    common_columns: Set[str] = set.intersection(*[set(cols) for cols in table_columns.values()])

    report_lines: List[str] = []
    report_lines.append("=" * 80)
    report_lines.append(" CENSO ESCOLAR TABLE SCHEMA VERIFICATION REPORT")
    report_lines.append("=" * 80)
    report_lines.append(f"Database: {db_path}")
    report_lines.append(f"Tables analyzed ({len(tables)}): {', '.join(tables)}")
    report_lines.append(f"Total distinct columns across all tables: {len(all_columns_union)}")
    report_lines.append(f"Common columns present in ALL tables: {len(common_columns)}")
    report_lines.append("-" * 80)

    # 1. Common columns present in all tables
    report_lines.append(f"\n1. COMMON COLUMNS IN ALL TABLES ({len(common_columns)} columns):")
    for col in sorted(common_columns):
        report_lines.append(f"  * {col}")

    # 2. Column counts summary
    report_lines.append("\n2. COLUMN COUNTS PER TABLE:")
    for t in tables:
        count = len(table_columns[t])
        report_lines.append(f"  - {t}: {count} columns")

    # 3. Year-over-Year Schema Transitions
    report_lines.append("\n3. YEAR-OVER-YEAR SCHEMA CHANGES (Consecutive Transitions):")
    for i in range(len(tables) - 1):
        t1, t2 = tables[i], tables[i + 1]
        s1, s2 = set(table_columns[t1]), set(table_columns[t2])
        added = sorted(s2 - s1)
        removed = sorted(s1 - s2)

        report_lines.append(f"\n  Transition: {t1} -> {t2}")
        if not added and not removed:
            report_lines.append("    Status: Identical column set (0 added, 0 removed)")
        else:
            report_lines.append(f"    Added in {t2} ({len(added)}):")
            for col in added:
                report_lines.append(f"      + {col}")
            report_lines.append(f"    Removed in {t2} ({len(removed)}):")
            for col in removed:
                report_lines.append(f"      - {col}")

    # 4. Discrepancies vs. Global Column Set
    report_lines.append(f"\n4. DETAILED DIFFERENCES VS GLOBAL COLUMN SET ({len(all_columns_union)} columns):")
    for t in tables:
        cols_set = set(table_columns[t])
        missing = sorted(all_columns_union - cols_set)
        report_lines.append(f"\n  Table: {t} ({len(cols_set)} columns)")
        if missing:
            report_lines.append(f"    Missing columns ({len(missing)}):")
            for col in missing:
                report_lines.append(f"      x {col}")
        else:
            report_lines.append("    Contains all global columns.")

    report_lines.append("\n" + "=" * 80 + "\n")
    report_text = "\n".join(report_lines)

    # Write report directly to the log file
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(report_text)

    log_active_artifact(log_path, artifact_path="etl_reports")
    logger.warning(
        "VERIFICATION FAILED: 'censo_<year>' tables have differing columns. Detailed diff logged to %s",
        log_path,
    )

    return False


########################################################################################################################
#                                                                  
# MAIN EXECUTION
#
########################################################################################################################
def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify whether all censo_<year> tables in DuckDB share identical columns."
    )
    parser.add_argument(
        "--db-path",
        default="data/edumetric.db",
        help="Path to DuckDB database file (default: data/edumetric.db).",
    )
    parser.add_argument(
        "--log-path",
        default="logs/column_differences.log",
        help="Path to write column discrepancy report.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    print(f"Verifying column schemas for censo tables in {args.db_path}...")
    is_identical = verify_censo_columns(db_path=args.db_path, log_path=args.log_path)

    if is_identical:
        print("Success: All censo_<year> tables have identical columns.")
    else:
        print(f"Differences detected! Detailed report written to '{args.log_path}'.")
