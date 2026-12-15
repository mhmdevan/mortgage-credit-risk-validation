"""Validate ingested Freddie Mac rows and publish accepted and quarantined tables."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import duckdb

from credit_risk.freddie_mac import load_freddie_mac_schema
from credit_risk.ingestion import file_sha256, read_ingestion_manifest

_KEYS = {
    "origination": ("loan_id",),
    "performance_monthly": ("loan_id", "reporting_month"),
}
MONTH_COLUMNS = {
    "origination": "first_payment_month",
    "performance_monthly": "reporting_month",
}


def validate_freddie_mac_data(input_dir: Path, output_dir: Path) -> dict[str, Any]:
    """Check a complete P1.2 bundle and publish an auditable P1.3 result."""
    source = read_ingestion_manifest(input_dir)
    schema = load_freddie_mac_schema()
    if source.get("schema_version") != schema["schema_version"]:
        raise ValueError(
            "Ingestion schema does not match the packaged Freddie Mac schema"
        )

    identity = {
        "manifest_version": 1,
        "quality_rules_version": 1,
        "input_manifest_sha256": file_sha256(input_dir / "manifest.json"),
        "schema_version": schema["schema_version"],
        "schema_sha256": source["schema_sha256"],
        "archive_sha256": source["archive_sha256"],
        "parquet_writer": {"duckdb": duckdb.__version__, "compression": "zstd"},
    }
    if output_dir.exists():
        return _read_completed_validation(output_dir, identity)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".validate-", dir=output_dir.parent) as temp:
        work_dir = Path(temp)
        staged = work_dir / "output"
        (staged / "quarantine").mkdir(parents=True)
        with duckdb.connect(
            config={"threads": 1, "temp_directory": str(work_dir / "spill")}
        ) as connection:
            summaries = {}
            for table, key in _KEYS.items():
                columns = schema["tables"][table]
                input_rows = source["tables"][table]["rows"]
                _read_distinct_rows(connection, input_dir, table, columns, input_rows)
                _classify_rows(connection, table, key, columns)
                summaries[table] = _write_results(
                    connection, staged, table, key, input_rows
                )
                connection.execute(f"DROP TABLE {table}_distinct")

        manifest = {**identity, "tables": summaries}
        (staged / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        try:
            staged.rename(output_dir)
        except OSError:
            if output_dir.exists():
                return _read_completed_validation(output_dir, identity)
            raise
    return manifest


def _read_distinct_rows(
    connection: duckdb.DuckDBPyConnection,
    input_dir: Path,
    table: str,
    columns: list[dict[str, Any]],
    expected_count: int,
) -> None:
    parquet = str(input_dir / f"{table}.parquet")
    relation = connection.read_parquet(parquet)
    expected_schema = [
        (column["name"], duckdb.sqltype(column["type"])) for column in columns
    ]
    if list(zip(relation.columns, relation.types, strict=True)) != expected_schema:
        raise ValueError(
            f"Parquet columns or types do not match the schema for {table}"
        )

    count = relation.aggregate("count(*)").fetchone()[0]
    if count != expected_count:
        raise ValueError(f"Expected {expected_count} rows in {table}, found {count}")

    connection.execute(
        f"""
        CREATE TEMP TABLE {table}_distinct AS
        SELECT DISTINCT * FROM read_parquet(?)
        """,
        [parquet],
    )


def _classify_rows(
    connection: duckdb.DuckDBPyConnection,
    table: str,
    key: tuple[str, ...],
    columns: list[dict[str, Any]],
) -> None:
    key_sql = ", ".join(key)
    invalid_month = " OR ".join(
        f"NOT isfinite(record.{column['name']}) OR day(record.{column['name']}) <> 1"
        for column in columns
        if column["type"] == "DATE"
    )
    rules = [
        "WHEN nullif(trim(record.loan_id), '') IS NULL THEN 'invalid_loan_id'",
        "WHEN conflicts.loan_id IS NOT NULL THEN 'conflicting_key'",
        f"WHEN record.{MONTH_COLUMNS[table]} IS NULL OR {invalid_month} "
        "THEN 'invalid_month'",
    ]
    parameters = []
    for column in columns:
        name = column["name"]
        if "code_pattern" in column:
            rules.append(
                f"WHEN NOT regexp_full_match(record.{name}, ?) THEN 'invalid_{name}'"
            )
            parameters.append(column["code_pattern"])
        elif "codes" in column:
            rules.append(
                f"WHEN NOT list_contains(?, record.{name}) THEN 'invalid_{name}'"
            )
            parameters.append(column["codes"])

    parent_join = ""
    if table == "performance_monthly":
        parent_join = """
            LEFT JOIN (
                SELECT loan_id, bool_or(quality_reason IS NULL) AS accepted
                FROM origination_checked
                GROUP BY loan_id
            ) AS parent ON parent.loan_id = record.loan_id
        """
        rules.extend(
            [
                "WHEN parent.loan_id IS NULL THEN 'orphan_performance'",
                "WHEN NOT parent.accepted THEN 'quarantined_origination'",
            ]
        )

    conditions = "\n".join(rules)
    connection.execute(
        f"""
        CREATE TEMP TABLE {table}_checked AS
        WITH conflicts AS (
            SELECT {key_sql}
            FROM {table}_distinct
            GROUP BY {key_sql}
            HAVING count(*) > 1
        )
        SELECT record.*, CASE {conditions} END AS quality_reason
        FROM {table}_distinct AS record
        LEFT JOIN conflicts USING ({key_sql})
        {parent_join}
        """,
        parameters,
    )


def _write_results(
    connection: duckdb.DuckDBPyConnection,
    output_dir: Path,
    table: str,
    key: tuple[str, ...],
    input_rows: int,
) -> dict[str, Any]:
    reason_counts = dict(
        connection.sql(
            f"""
            SELECT quality_reason, count(*)
            FROM {table}_checked
            GROUP BY quality_reason
            """
        ).fetchall()
    )
    accepted_rows = reason_counts.pop(None, 0)
    quarantined_rows = sum(reason_counts.values())
    ordered_keys = ", ".join(key)
    accepted = connection.sql(
        f"""
        SELECT * EXCLUDE (quality_reason)
        FROM {table}_checked
        WHERE quality_reason IS NULL
        ORDER BY {ordered_keys}
        """
    )
    quarantined = connection.sql(
        f"""
        SELECT *
        FROM {table}_checked
        WHERE quality_reason IS NOT NULL
        ORDER BY ALL
        """
    )
    files = {}
    for name, relation in (("accepted", accepted), ("quarantined", quarantined)):
        relative = _output_file(table, name)
        path = output_dir / relative
        relation.write_parquet(str(path), compression="zstd")
        files[name] = {"file": relative.as_posix(), "sha256": file_sha256(path)}
    return {
        "input_rows": input_rows,
        "exact_duplicates_removed": input_rows - accepted_rows - quarantined_rows,
        "accepted_rows": accepted_rows,
        "quarantined_rows": quarantined_rows,
        "quarantine_reasons": reason_counts,
        "files": files,
    }


def _output_file(table: str, kind: str) -> Path:
    name = f"{table}.parquet"
    return Path("quarantine", name) if kind == "quarantined" else Path(name)


def read_validation_manifest(output_dir: Path) -> dict[str, Any]:
    """Load a completed validation manifest and check all Parquet checksums."""
    error_message = f"Validation output is incomplete or invalid in {output_dir}"
    try:
        manifest = json.loads(
            (output_dir / "manifest.json").read_text(encoding="utf-8")
        )
        if manifest["manifest_version"] != 1 or not all(
            isinstance(manifest[key], str)
            for key in (
                "input_manifest_sha256",
                "schema_version",
                "schema_sha256",
                "archive_sha256",
            )
        ):
            raise ValueError(error_message)
        for table in _KEYS:
            files = manifest["tables"][table]["files"]
            for kind in ("accepted", "quarantined"):
                relative = _output_file(table, kind)
                if files[kind]["file"] != relative.as_posix() or files[kind][
                    "sha256"
                ] != file_sha256(output_dir / relative):
                    raise ValueError(error_message)
    except (KeyError, OSError, TypeError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(error_message) from error
    return manifest


def _read_completed_validation(
    output_dir: Path, identity: dict[str, Any]
) -> dict[str, Any]:
    error_message = (
        f"Cannot reuse {output_dir}. Its quality manifest or Parquet files differ "
        "from this run. Choose a new --output-dir."
    )
    try:
        manifest = read_validation_manifest(output_dir)
    except ValueError as error:
        raise ValueError(error_message) from error
    if any(
        key not in manifest or manifest[key] != value for key, value in identity.items()
    ):
        raise ValueError(error_message)
    return manifest
