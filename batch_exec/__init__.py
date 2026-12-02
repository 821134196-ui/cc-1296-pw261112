"""Batch query executor with shared scan and per-query filters/aggregates."""

from .engine import (
    BatchResult,
    QueryResult,
    QuerySpec,
    compare_modes,
    execute_batch,
)
from .errors import ExprError, QueryErrorInfo, RowError, SourceFailure
from .expressions import Expression, compile_expression
from .memory import MemoryReport, estimate_row_bytes
from .schema import BadRow, Schema

__all__ = [
    "BadRow",
    "BatchResult",
    "ExprError",
    "Expression",
    "MemoryReport",
    "QueryErrorInfo",
    "QueryResult",
    "QuerySpec",
    "RowError",
    "Schema",
    "SourceFailure",
    "compare_modes",
    "compile_expression",
    "estimate_row_bytes",
    "execute_batch",
]
