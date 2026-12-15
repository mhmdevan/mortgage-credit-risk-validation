"""Read the Freddie Mac Standard Dataset annual sample in its published layout."""

from importlib.resources import files
from pathlib import Path
from typing import Any, Literal

import yaml
from duckdb import DuckDBPyConnection, DuckDBPyRelation

SourceTable = Literal["origination", "performance_monthly"]
_SCHEMA = files("credit_risk").joinpath("schemas", "freddie_mac_standard_48.yaml")


def load_freddie_mac_schema() -> dict[str, Any]:
    """Return the versioned schema and its source-format metadata."""
    return yaml.safe_load(_SCHEMA.read_text(encoding="utf-8"))


def read_freddie_mac_file(
    connection: DuckDBPyConnection, path: Path, table: SourceTable
) -> DuckDBPyRelation:
    """Read an extracted sample member with explicit column types and order."""
    schema = load_freddie_mac_schema()
    file_format = schema["file_format"]
    columns = schema["tables"][table]

    # Read months as text first. DuckDB's %Y%m parser also accepts five digits.
    csv_types = {}
    projection = []
    for column in columns:
        name, column_type = column["name"], column["type"]
        if column_type == "DATE":
            csv_types[name] = "VARCHAR"
            projection.append(
                _month_as_date(
                    name, file_format["month_pattern"], file_format["month_format"]
                )
            )
        else:
            csv_types[name] = column_type
            projection.append(f'"{name}"')

    raw = connection.read_csv(
        str(path),
        columns=csv_types,
        delimiter=file_format["delimiter"],
        header=file_format["has_header"],
        na_values=file_format["null_token"],
        auto_detect=False,
        quotechar="",
        escapechar="",
        strict_mode=True,
        ignore_errors=False,
        null_padding=False,
    )
    return raw.project(", ".join(projection))


def _month_as_date(name: str, pattern: str, date_format: str) -> str:
    column = f'"{name}"'
    return (
        f"CASE WHEN {column} IS NULL THEN NULL "
        f"WHEN regexp_full_match({column}, '{pattern}') "
        f"THEN strptime({column}, '{date_format}')::DATE "
        f"ELSE error('Invalid YYYYMM in {name}') END AS {column}"
    )
