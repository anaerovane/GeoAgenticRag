"""Collect DuckDB execution attempts for the current tool call."""
from contextvars import ContextVar

sql_attempts = ContextVar("qtroute_sql_attempts", default=None)
