"""
Database creation, initialization, and schema bootstrap utilities for DuckDB.
All database creation and population orchestration is centralized in this module.
"""
########################################################################################################################
#
# LIBRARIES
#
########################################################################################################################
import argparse
import os
import sys
from pathlib import Path
from typing import Dict, Optional

import duckdb

from edumetric_kdd.observability.mlflow_sevice import log_active_metrics, log_active_params
from edumetric_kdd.util.util import configure_logging

logger = configure_logging(__name__)

########################################################################################################################
#
# FUNCTIONS
#
########################################################################################################################
def ensure_duckdb_exists(
    path: str = "data/edumetric.db",
    storage_compatibility_version: str = "v1.0.0",
) -> str:
    """
    Ensure the DuckDB database file and a bootstrap metadata table exist.

    Args:
        path: Database file path.
        storage_compatibility_version: Storage layout compatibility version (e.g. 'v1.0.0').

    Returns:
        The path to the initialized DuckDB database file.
    """
    database_directory = os.path.dirname(path)
    if database_directory:
        os.makedirs(database_directory, exist_ok=True)

    config = {}
    if storage_compatibility_version:
        config["storage_compatibility_version"] = storage_compatibility_version

    connection = duckdb.connect(path, config=config)
    try:
        # Internal bootstrap table guarantees first-run DB passes table-existence health checks;
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS __db_bootstrap__ (
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        connection.execute(
            """
            INSERT INTO __db_bootstrap__
            SELECT CURRENT_TIMESTAMP
            WHERE NOT EXISTS (SELECT 1 FROM __db_bootstrap__)
            """
        )
        logger.info("DuckDB ready at %s (storage_compatibility_version=%s)", path, storage_compatibility_version)
    finally:
        connection.close()

    return path


def create_duckdb_database(
    path: str = "data/edumetric.db",
    storage_compatibility_version: str = "v1.0.0",
    recreate: bool = False,
) -> duckdb.DuckDBPyConnection:
    """
    Ensure DuckDB database exists under the target directory and return an open connection.
    Uses storage_compatibility_version='v1.0.0' to ensure compatibility with GUI tools like DBeaver
    (storage format version 64, readable by DuckDB v1.0.0+ / DBeaver DuckDB driver).

    Args:
        path: Database file path.
        storage_compatibility_version: Storage layout compatibility version (e.g. 'v1.0.0').
        recreate: If True, delete existing database file before creating anew.

    Returns:
        duckdb.DuckDBPyConnection: Open connection to the DuckDB database.
    """
    if recreate and os.path.exists(path):
        logger.info("Removing existing database file %s to recreate with compatible storage format", path)
        os.remove(path)

    ensure_duckdb_exists(path, storage_compatibility_version=storage_compatibility_version)

    config = {}
    if storage_compatibility_version:
        config["storage_compatibility_version"] = storage_compatibility_version

    connection = duckdb.connect(path, config=config)
    logger.info(
        "Connected to DuckDB database at %s (storage_compatibility_version=%s)",
        path,
        storage_compatibility_version,
    )
    return connection


def table_exists(
    table_name: str,
    db_path: str = "data/edumetric.db",
    connection: Optional[duckdb.DuckDBPyConnection] = None,
) -> bool:
    """
    Check whether a table exists in the DuckDB 'main' schema.

    Args:
        table_name: Name of the table to check.
        db_path: Path to DuckDB database file (used when connection is None).
        connection: Optional existing DuckDB connection.

    Returns:
        True if the table exists, False otherwise.
    """
    should_close = False
    if connection is None:
        if not os.path.exists(db_path):
            return False
        connection = duckdb.connect(db_path, read_only=True)
        should_close = True

    try:
        res = connection.execute(
            """
            SELECT COUNT(*)
            FROM information_schema.tables
            WHERE table_schema = 'main'
              AND table_name = ?
            """,
            (table_name,),
        ).fetchone()
        return bool(res and res[0] > 0)
    finally:
        if should_close:
            connection.close()


def build_database(
    db_path: str = "data/edumetric.db",
    censo_dir: str = "data/Censo Escolar/",
    saeb_file: str = "data/IDEB/divulgacao_anos_finais_escolas_2025/divulgacao_anos_finais_escolas_2025.xlsx",
    storage_compatibility_version: str = "v1.0.0",
    recreate: bool = False,
    import_censo: bool = True,
    import_saeb: bool = True,
    aggregate_censo: bool = True,
    verify_columns: bool = False,
    afd_dir: str = "data/Docente/",
    tdi_dir: str = "data/Distor/",
    import_afd: bool = True,
    import_tdi: bool = True,
    aggregate_afd: bool = True,
    aggregate_tdi: bool = True,
) -> Dict[str, object]:
    """
    Create/initialize the DuckDB database and run raw ingestion, optional schema verification,
    yearly table consolidation (Censo, AFD, TDI), and SAEB import.

    Args:
        db_path: Path to the DuckDB database file.
        censo_dir: Directory containing Censo_<year>.csv files.
        saeb_file: Path to the IDEB/SAEB school-level .xlsx file.
        storage_compatibility_version: DuckDB storage layout compatibility version.
        recreate: If True, delete and recreate the database file from scratch.
        import_censo: Whether to import Censo Escolar CSV files into censo_<year> tables.
        import_saeb: Whether to import the SAEB/IDEB XLSX file into the 'saeb' table.
        aggregate_censo: Whether to consolidate censo_<year> tables into 'censo_consolidado'.
        verify_columns: Whether to run column schema verification across censo_<year> tables.
        afd_dir: Directory containing AFD_ESCOLAS_<year>.xlsx files.
        tdi_dir: Directory containing TDI_ESCOLAS_<year>.xlsx files.
        import_afd: Whether to import AFD XLSX files into afd_<year> tables.
        import_tdi: Whether to import TDI XLSX files into tdi_<year> tables.
        aggregate_afd: Whether to consolidate afd_<year> tables into 'afd_consolidado'.
        aggregate_tdi: Whether to consolidate tdi_<year> tables into 'tdi_consolidado'.

    Returns:
        Summary dictionary with imported/aggregated counts and metadata.
    """
    from edumetric_kdd.etl.aggregate_censo import aggregate_censo_tables, aggregate_yearly_tables
    from edumetric_kdd.etl.data_io import (
        import_afd_xlsx,
        import_censo_csvs,
        import_saeb_xlsx,
        import_tdi_xlsx,
    )
    from edumetric_kdd.etl.verify_columns import get_yearly_table_columns, verify_censo_columns

    summary: Dict[str, object] = {
        "db_path": db_path,
        "censo_tables": {},
        "saeb_rows": None,
        "censo_consolidado": None,
        "afd_tables": {},
        "afd_consolidado": None,
        "tdi_tables": {},
        "tdi_consolidado": None,
        "columns_identical": None,
    }

    if recreate or not os.path.exists(db_path):
        conn = create_duckdb_database(
            path=db_path,
            storage_compatibility_version=storage_compatibility_version,
            recreate=recreate,
        )
        conn.close()
    else:
        ensure_duckdb_exists(path=db_path, storage_compatibility_version=storage_compatibility_version)

    if import_censo:
        censo_counts = import_censo_csvs(
            csv_dir=censo_dir,
            db_path=db_path,
            storage_compatibility_version=storage_compatibility_version,
            recreate=False,
        )
        summary["censo_tables"] = censo_counts
        log_active_metrics({f"{tbl}_rows": cnt for tbl, cnt in censo_counts.items()})

    if verify_columns:
        cols_ok = verify_censo_columns(db_path=db_path)
        summary["columns_identical"] = cols_ok
        log_active_params({"censo_columns_identical": cols_ok})

    if aggregate_censo:
        agg_metrics = aggregate_censo_tables(
            db_path=db_path,
            target_table="censo_consolidado",
            storage_compatibility_version=storage_compatibility_version,
        )
        summary["censo_consolidado"] = agg_metrics
        log_active_metrics(
            {
                "censo_consolidado_rows": agg_metrics["total_rows"],
                "censo_consolidado_cols": agg_metrics["column_count"],
                "censo_consolidado_years": agg_metrics["years"],
            }
        )

    if import_saeb:
        saeb_count = import_saeb_xlsx(
            xlsx_path=saeb_file,
            table_name="saeb",
            db_path=db_path,
            storage_compatibility_version=storage_compatibility_version,
        )
        summary["saeb_rows"] = saeb_count
        log_active_metrics({"saeb_imported_rows": saeb_count})

    if import_afd:
        afd_counts = import_afd_xlsx(
            afd_dir=afd_dir,
            db_path=db_path,
            storage_compatibility_version=storage_compatibility_version,
            recreate=False,
        )
        summary["afd_tables"] = afd_counts
        log_active_metrics({f"{tbl}_rows": cnt for tbl, cnt in afd_counts.items()})

    if aggregate_afd:
        con_chk = duckdb.connect(db_path, read_only=True)
        try:
            has_afd_yearly = bool(get_yearly_table_columns(con_chk, prefix="afd"))
        finally:
            con_chk.close()
        if has_afd_yearly:
            afd_agg = aggregate_yearly_tables(
                db_path=db_path,
                table_prefix="afd",
                target_table="afd_consolidado",
                storage_compatibility_version=storage_compatibility_version,
            )
            summary["afd_consolidado"] = afd_agg
            log_active_metrics(
                {
                    "afd_consolidado_rows": afd_agg["total_rows"],
                    "afd_consolidado_cols": afd_agg["column_count"],
                    "afd_consolidado_years": afd_agg["years"],
                }
            )

    if import_tdi:
        tdi_counts = import_tdi_xlsx(
            tdi_dir=tdi_dir,
            db_path=db_path,
            storage_compatibility_version=storage_compatibility_version,
            recreate=False,
        )
        summary["tdi_tables"] = tdi_counts
        log_active_metrics({f"{tbl}_rows": cnt for tbl, cnt in tdi_counts.items()})

    if aggregate_tdi:
        con_chk = duckdb.connect(db_path, read_only=True)
        try:
            has_tdi_yearly = bool(get_yearly_table_columns(con_chk, prefix="tdi"))
        finally:
            con_chk.close()
        if has_tdi_yearly:
            tdi_agg = aggregate_yearly_tables(
                db_path=db_path,
                table_prefix="tdi",
                target_table="tdi_consolidado",
                storage_compatibility_version=storage_compatibility_version,
            )
            summary["tdi_consolidado"] = tdi_agg
            log_active_metrics(
                {
                    "tdi_consolidado_rows": tdi_agg["total_rows"],
                    "tdi_consolidado_cols": tdi_agg["column_count"],
                    "tdi_consolidado_years": tdi_agg["years"],
                }
            )

    return summary


########################################################################################################################
#
# CLI / MAIN EXECUTION
#
########################################################################################################################
def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create, initialize, and build the EduMetric-KDD DuckDB database."
    )
    parser.add_argument(
        "--db-path",
        default="data/edumetric.db",
        help="Path to the DuckDB database file (default: data/edumetric.db).",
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
        "--storage-version",
        default="v1.0.0",
        help="DuckDB storage compatibility version (default: v1.0.0).",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Delete and recreate the DuckDB database file from scratch.",
    )
    parser.add_argument(
        "--init-only",
        action="store_true",
        help="Only initialize/bootstrap the DuckDB file without importing or aggregating data.",
    )
    parser.add_argument(
        "--saeb-only",
        action="store_true",
        help="Import only the SAEB/IDEB table (unless combined with other --*-only flags).",
    )
    parser.add_argument(
        "--censo-only",
        action="store_true",
        help="Import and aggregate Censo Escolar tables (unless combined with other --*-only flags).",
    )
    parser.add_argument(
        "--afd-only",
        action="store_true",
        help="Import and aggregate AFD tables (unless combined with other --*-only flags).",
    )
    parser.add_argument(
        "--tdi-only",
        action="store_true",
        help="Import and aggregate TDI tables (unless combined with other --*-only flags).",
    )
    parser.add_argument(
        "--skip-aggregate",
        action="store_true",
        help="Skip creating/updating consolidated tables ('censo_consolidado', 'afd_consolidado', 'tdi_consolidado').",
    )
    parser.add_argument(
        "--verify-columns",
        action="store_true",
        help="Run column verification across censo_<year> tables before aggregation.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    if args.init_only:
        if args.recreate and os.path.exists(args.db_path):
            os.remove(args.db_path)
        db_file = ensure_duckdb_exists(
            path=args.db_path,
            storage_compatibility_version=args.storage_version,
        )
        print(f"Database initialized at: {db_file}")
    else:
        any_only = args.saeb_only or args.censo_only or args.afd_only or args.tdi_only
        do_censo = args.censo_only if any_only else True
        do_saeb = args.saeb_only if any_only else True
        do_afd = args.afd_only if any_only else True
        do_tdi = args.tdi_only if any_only else True

        result = build_database(
            db_path=args.db_path,
            censo_dir=args.censo_dir,
            saeb_file=args.saeb_file,
            storage_compatibility_version=args.storage_version,
            recreate=args.recreate,
            import_censo=do_censo,
            import_saeb=do_saeb,
            aggregate_censo=do_censo and not args.skip_aggregate,
            verify_columns=args.verify_columns,
            afd_dir=args.afd_dir,
            tdi_dir=args.tdi_dir,
            import_afd=do_afd,
            import_tdi=do_tdi,
            aggregate_afd=do_afd and not args.skip_aggregate,
            aggregate_tdi=do_tdi and not args.skip_aggregate,
        )
        print("\n--- Database Build Summary ---")
        print(f"Database: {result['db_path']}")
        for key in ("censo_tables", "afd_tables", "tdi_tables"):
            if result[key]:
                for tbl, cnt in result[key].items():
                    print(f"Table '{tbl}': {cnt:,} rows")
        for key, tbl_label in (
            ("censo_consolidado", "censo_consolidado"),
            ("afd_consolidado", "afd_consolidado"),
            ("tdi_consolidado", "tdi_consolidado"),
        ):
            if result[key]:
                agg = result[key]
                print(
                    f"Table '{tbl_label}': {agg['total_rows']:,} rows, "
                    f"{agg['column_count']} columns across {agg['years']} years"
                )
        if result["saeb_rows"] is not None:
            print(f"Table 'saeb': {result['saeb_rows']:,} rows")