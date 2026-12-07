"""
Utilities package exports for EduMetric-KDD.
"""
from .db_handler import DBConnection
from .util import (
    BRAZILIAN_STATES,
    COUNTRY_NAMES_PT,
    configure_logging,
    convert_to_float,
    flatten,
    get_device_config,
    is_cpu_mode,
    is_gpu_available,
    is_valid,
)

__all__ = [
    "DBConnection",
    "configure_logging",
    "is_valid",
    "flatten",
    "convert_to_float",
    "get_device_config",
    "is_cpu_mode",
    "is_gpu_available",
    "BRAZILIAN_STATES",
    "COUNTRY_NAMES_PT",
]
