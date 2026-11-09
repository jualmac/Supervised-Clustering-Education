"""
Script to import Censo Escolar CSV files into DuckDB tables.
Uses db_make.py as a base for database initialization with backward-compatible storage.
"""
########################################################################################################################
#                                                                  
# LIBRARIES
#
########################################################################################################################
import os
import re
import glob
import duckdb
from typing import Dict, Optional

from util import configure_logging
from db_make import ensure_duckdb_exists

logger = configure_logging(__name__)

########################################################################################################################
#                                                                  
# FUNCTIONS
#
########################################################################################################################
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
    logger.info("Connected to DuckDB database at %s (storage_compatibility_version=%s)", path, storage_compatibility_version)
    return connection


def import_censo_csvs(
    csv_dir: str = "/home/juju/Documents/EduMetric-KDD/data/Censo Escolar/",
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

            # Load CSV directly into DuckDB table using read_csv
            query = f"""
                CREATE OR REPLACE TABLE {table_name} AS
                SELECT * FROM read_csv(
                    '{file_path}',
                    delim=';',
                    header=True,
                    encoding='latin-1',
                    null_padding=True,
                    ignore_errors=True
                )
            """
            connection.execute(query)

            # Get imported row count
            count_res = connection.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()
            count = count_res[0] if count_res else 0
            imported_counts[table_name] = count
            logger.info("Successfully loaded table '%s' with %d rows.", table_name, count)

        # Force checkpoint so all data is written to disk in the compatible format
        connection.execute("CHECKPOINT;")
        logger.info("Database checkpoint completed.")

        return imported_counts

    finally:
        if should_close:
            connection.close()
            logger.info("DuckDB connection closed.")


########################################################################################################################
#                                                                  
# MAIN EXECUTION
#
########################################################################################################################
if __name__ == "__main__":
    db_file = "data/edumetric.db"
    censo_directory = "/home/juju/Documents/EduMetric-KDD/data/Censo Escolar/"

    logger.info("Starting Censo Escolar CSV import into %s (compatible with DBeaver v1.0.0/storage version 64)", db_file)
    results = import_censo_csvs(
        csv_dir=censo_directory,
        db_path=db_file,
        storage_compatibility_version="v1.0.0",
        recreate=True,
    )

    print("\n--- Import Summary ---")
    for tbl, row_cnt in results.items():
        print(f"Table '{tbl}': {row_cnt:,} rows")
    print(f"Total tables imported: {len(results)}")
