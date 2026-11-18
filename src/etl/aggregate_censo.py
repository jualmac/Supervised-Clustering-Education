"""
Script to aggregate all 'censo_<year>' tables in DuckDB into a single consolidated table
containing only the common columns across all years, ordered naturally as in censo_2015.
"""
########################################################################################################################
#                                                                  
# LIBRARIES
#
########################################################################################################################
import os
import duckdb
from typing import List, Dict, Set

from util import configure_logging
from verify_columns import get_censo_table_columns

logger = configure_logging(__name__, log_file="logs/aggregation.log")

########################################################################################################################
#                                                                  
# FUNCTIONS
#
########################################################################################################################
def get_common_columns_ordered(
    table_columns: Dict[str, List[str]],
    reference_table: str = "censo_2015",
) -> List[str]:
    """
    Compute intersection of columns across all censo_<year> tables,
    preserving the natural column ordering of the reference table.
    """
    all_common_set: Set[str] = set.intersection(*[set(cols) for cols in table_columns.values()])
    
    if reference_table in table_columns:
        ordered_common = [col for col in table_columns[reference_table] if col in all_common_set]
    else:
        # Fallback to the first table's order
        first_table = list(table_columns.keys())[0]
        ordered_common = [col for col in table_columns[first_table] if col in all_common_set]

    return ordered_common


def aggregate_censo_tables(
    db_path: str = "data/edumetric.db",
    target_table: str = "censo_consolidado",
    storage_compatibility_version: str = "v1.0.0",
) -> Dict[str, int]:
    """
    Aggregate all censo_<year> tables into a single consolidated table with common columns.
    
    Args:
        db_path: Path to DuckDB database file.
        target_table: Target table name for the aggregated data.
        storage_compatibility_version: Storage layout compatibility version.
        
    Returns:
        Dictionary with verification metrics (row count, column count, per-year counts).
    """
    config = {}
    if storage_compatibility_version:
        config["storage_compatibility_version"] = storage_compatibility_version

    logger.info("Connecting to %s (storage_compatibility_version=%s)...", db_path, storage_compatibility_version)
    con = duckdb.connect(db_path, config=config)

    try:
        # 1. Discover tables and common columns
        table_columns = get_censo_table_columns(con)
        if not table_columns:
            raise RuntimeError(f"No 'censo_<year>' tables found in {db_path}.")

        ordered_common_cols = get_common_columns_ordered(table_columns, reference_table="censo_2015")
        logger.info(
            "Found %d censo tables (%s) with %d common columns.",
            len(table_columns),
            ", ".join(table_columns.keys()),
            len(ordered_common_cols),
        )

        # 2. Check column data types for type casting alignment
        types_per_table: Dict[str, Dict[str, str]] = {}
        for table in table_columns.keys():
            info_rows = con.execute(f"PRAGMA table_info('{table}')").fetchall()
            types_per_table[table] = {row[1]: row[2] for row in info_rows}

        # Identify columns with differing types across years (e.g., BIGINT vs VARCHAR)
        columns_to_cast_varchar: Set[str] = set()
        for col in ordered_common_cols:
            distinct_types = {types_per_table[t][col] for t in table_columns.keys()}
            if len(distinct_types) > 1 and "VARCHAR" in distinct_types:
                columns_to_cast_varchar.add(col)
                logger.info("Column '%s' has mixed types %s across tables; will cast to VARCHAR.", col, distinct_types)

        # 3. Build UNION ALL query
        select_queries = []
        for table in table_columns.keys():
            table_select_cols = []
            for col in ordered_common_cols:
                escaped_col = col.replace('"', '""')
                if col in columns_to_cast_varchar:
                    table_select_cols.append(f'CAST("{escaped_col}" AS VARCHAR) AS "{escaped_col}"')
                else:
                    table_select_cols.append(f'"{escaped_col}"')
            select_queries.append(f'SELECT {", ".join(table_select_cols)} FROM "{table}"')

        union_sql = " UNION ALL\n".join(select_queries)
        create_sql = f'CREATE OR REPLACE TABLE "{target_table}" AS\n{union_sql};'

        logger.info("Executing CREATE OR REPLACE TABLE '%s'...", target_table)
        con.execute(create_sql)
        logger.info("Table '%s' created successfully.", target_table)

        # 4. Verification
        total_rows = con.execute(f'SELECT COUNT(*) FROM "{target_table}"').fetchone()[0]
        col_count = len(con.execute(f'PRAGMA table_info("{target_table}")').fetchall())

        # Expected row counts per year
        expected_counts = {}
        for table in table_columns.keys():
            expected_counts[table] = con.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]

        actual_year_counts = con.execute(f"""
            SELECT NU_ANO_CENSO, COUNT(*) 
            FROM "{target_table}" 
            GROUP BY NU_ANO_CENSO 
            ORDER BY NU_ANO_CENSO
        """).fetchall()

        logger.info("Verification: Target table has %d rows and %d columns.", total_rows, col_count)
        expected_total = sum(expected_counts.values())
        if total_rows != expected_total:
            raise ValueError(f"Row count mismatch: expected {expected_total}, got {total_rows}")

        logger.info("All %d rows verified across %d years.", total_rows, len(actual_year_counts))

        return {
            "total_rows": total_rows,
            "column_count": col_count,
            "years": len(actual_year_counts),
        }
    finally:
        con.close()


########################################################################################################################
#                                                                  
# MAIN EXECUTION
#
########################################################################################################################
if __name__ == "__main__":
    db_file = "data/edumetric.db"
    table_name = "censo_consolidado"
    print(f"Aggregating censo_<year> tables into '{table_name}' in {db_file}...")
    metrics = aggregate_censo_tables(db_path=db_file, target_table=table_name)
    print(f"Successfully created '{table_name}': {metrics['total_rows']:,} rows, {metrics['column_count']} columns across {metrics['years']} years.")
