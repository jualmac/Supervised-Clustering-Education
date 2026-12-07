"""
ETL package exports for EduMetric-KDD.
"""
from .aggregate_censo import aggregate_censo_tables, get_common_columns_ordered
from .data_io import (
    import_censo_csvs,
    import_saeb_xlsx,
    load_censo_consolidado,
    load_saeb,
    save_dataframe_to_db,
)
from .db_make import (
    build_database,
    create_duckdb_database,
    ensure_duckdb_exists,
    table_exists,
)
from .preprocess import (
    CENSO_MODELING_YEARS,
    SAEB_MERGE_COLUMNS,
    SELECTED_CENSO_COLUMNS,
    compute_school_days,
    drop_unused_columns,
    engineer_grouped_features,
    filter_and_clean_censo,
    merge_censo_saeb,
    preprocess_modeling_data,
)
from .verify_columns import get_censo_table_columns, verify_censo_columns

__all__ = [
    "ensure_duckdb_exists",
    "create_duckdb_database",
    "table_exists",
    "build_database",
    "import_censo_csvs",
    "import_saeb_xlsx",
    "load_censo_consolidado",
    "load_saeb",
    "save_dataframe_to_db",
    "get_censo_table_columns",
    "verify_censo_columns",
    "get_common_columns_ordered",
    "aggregate_censo_tables",
    "CENSO_MODELING_YEARS",
    "SELECTED_CENSO_COLUMNS",
    "SAEB_MERGE_COLUMNS",
    "filter_and_clean_censo",
    "compute_school_days",
    "engineer_grouped_features",
    "drop_unused_columns",
    "merge_censo_saeb",
    "preprocess_modeling_data",
]
