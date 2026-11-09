"""
Make DuckDB database
"""
########################################################################################################################
#                                                                  
# LIBRARIES
#
########################################################################################################################
import os
import duckdb

from util import configure_logging

logger = configure_logging(__name__)

########################################################################################################################
#                                                                  
# FUNCTION
#
########################################################################################################################
def ensure_duckdb_exists(
    path: str = "data/edumetric.db",
    storage_compatibility_version: str = "v1.0.0",
) -> str:
    """
    Ensure DuckDB file and a bootstrap metadata table exist.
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