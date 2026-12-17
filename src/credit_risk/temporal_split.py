"""Assign eligible snapshots to the versioned temporal split protocol."""

import hashlib
import json
import re
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import duckdb
import yaml

from credit_risk.ingestion import file_sha256

_DEVELOPMENT_SPLITS = ("train", "tune", "calibration")
_SPLITS = (*_DEVELOPMENT_SPLITS, "oot")


def _parse_month(value: object, field: str) -> date:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]{4}-[0-9]{2}", value):
        raise ValueError(f"{field} must be a YYYY-MM month")
    try:
        return date.fromisoformat(value + "-01")
    except ValueError as error:
        raise ValueError(f"{field} must be a valid YYYY-MM month") from error


def _read_split_rules(
    protocol: dict[str, Any],
) -> tuple[list[tuple[str, date, date]], int, int]:
    try:
        split_rules = protocol["splits"]
        windows = split_rules["windows"]
        horizon = protocol["target"]["horizon_months"]
        lag = protocol["target"]["reporting_lag_months"]
        buffer = split_rules["label_maturity_buffer_months"]
        version = protocol["protocol_version"]
        schema_version = protocol["schema_version"]
    except (KeyError, TypeError) as error:
        raise ValueError("Invalid experiment protocol split settings") from error

    if (
        type(schema_version) is not int
        or schema_version != 1
        or not isinstance(version, str)
        or not version
        or not isinstance(windows, dict)
        or set(windows) != set(_SPLITS)
        or type(horizon) is not int
        or horizon < 1
        or type(lag) is not int
        or lag < 0
        or type(buffer) is not int
        or buffer != horizon + lag
        or split_rules.get("month_format") != "YYYY-MM"
        or split_rules.get("bounds") != "inclusive"
        or split_rules.get("require_prior_labels_available_before_next_split")
        is not True
        or split_rules.get("reject_cross_split_loan_overlap") is not True
    ):
        raise ValueError("Invalid experiment protocol split settings")

    ordered_windows = []
    for split in _SPLITS:
        window = windows[split]
        if not isinstance(window, dict):
            raise ValueError(f"Invalid {split} window")
        start = _parse_month(window.get("start"), f"{split} start")
        end = _parse_month(window.get("end"), f"{split} end")
        if end < start:
            raise ValueError(f"{split} ends before it starts")
        if ordered_windows:
            prior_split, _, prior_end = ordered_windows[-1]
            month_gap = (
                (start.year - prior_end.year) * 12 + start.month - prior_end.month
            )
            if month_gap <= buffer:
                raise ValueError(
                    f"{prior_split} labels are not available before {split} starts"
                )
        ordered_windows.append((split, start, end))
    return ordered_windows, horizon, lag


def _read_input(
    connection: duckdb.DuckDBPyConnection, path: Path
) -> duckdb.DuckDBPyRelation:
    if path.suffix.lower() == ".parquet":
        return connection.read_parquet(str(path), hive_partitioning=False)
    if path.suffix.lower() == ".csv":
        return connection.read_csv(str(path), header=True, all_varchar=True)
    raise ValueError(f"Expected a CSV or Parquet file: {path}")


def _prepare_assignments(
    connection: duckdb.DuckDBPyConnection,
    snapshots: Path,
    outcomes: Path,
    windows: list[tuple[str, date, date]],
    horizon: int,
    lag: int,
    cutoff: date,
) -> None:
    outcome_metadata = {
        "horizon_end_month": "outcome_end_month",
        "horizon_mature": "is_mature",
    }
    metadata_columns = []
    for name, path in (("snapshots", snapshots), ("outcomes", outcomes)):
        source = _read_input(connection, path)
        required = {"loan_id", "as_of_month"}
        if name == "outcomes":
            required.add("label")
        if not required.issubset(source.columns):
            fields = ", ".join(sorted(required.difference(source.columns)))
            raise ValueError(f"{name} is missing required columns: {fields}")
        if str(source.types[source.columns.index("loan_id")]) != "VARCHAR":
            raise ValueError(f"{name} loan_id must be text")
        columns = ["loan_id", "CAST(as_of_month AS VARCHAR) AS source_month"]
        if name == "outcomes":
            metadata_columns = [
                column for column in outcome_metadata if column in source.columns
            ]
            columns.extend(
                ["CAST(label AS VARCHAR) AS source_label", *metadata_columns]
            )
        source.project(", ".join(columns)).create(name)
        invalid_month = connection.sql(
            f"""
            SELECT 1 FROM {name}
            WHERE loan_id IS NULL OR trim(loan_id) = ''
               OR loan_id <> trim(loan_id)
               OR source_month IS NULL
               OR NOT regexp_full_match(source_month, '[0-9]{{4}}-[0-9]{{2}}-01')
               OR TRY_CAST(source_month AS DATE) IS NULL
            LIMIT 1
            """
        ).fetchone()
        if invalid_month:
            raise ValueError(f"{name} contains an invalid loan ID or month")
        duplicate = connection.sql(
            f"SELECT 1 FROM {name} GROUP BY loan_id HAVING count(*) > 1 LIMIT 1"
        ).fetchone()
        if duplicate:
            raise ValueError(f"{name} must contain at most one row per loan ID")

    if connection.sql(
        """
        SELECT 1 FROM snapshots FULL JOIN outcomes USING (loan_id, source_month)
        WHERE snapshots.loan_id IS NULL OR outcomes.loan_id IS NULL
        LIMIT 1
        """
    ).fetchone():
        raise ValueError(
            "Snapshots and outcomes must have matching loan and month keys"
        )
    if connection.sql(
        "SELECT 1 FROM outcomes WHERE source_label NOT IN ('0', '1', 'unknown') LIMIT 1"
    ).fetchone():
        raise ValueError("Outcome labels must be 0, 1, unknown or null")

    connection.execute(
        "CREATE TEMP TABLE windows (split VARCHAR, start_month DATE, end_month DATE)"
    )
    connection.executemany("INSERT INTO windows VALUES (?, ?, ?)", windows)
    connection.execute(
        """
        CREATE TEMP TABLE assignments AS
        SELECT loan_id, source_month::DATE AS as_of_month, windows.split,
               (source_month::DATE + to_months(?))::DATE AS outcome_end_month,
               (source_month::DATE + to_months(?))::DATE AS label_available_month,
               outcome_end_month <= ? AS is_mature,
               TRY_CAST(source_label AS UTINYINT) AS label
        FROM snapshots
        JOIN outcomes USING (loan_id, source_month)
        LEFT JOIN windows ON source_month::DATE BETWEEN start_month AND end_month
        """,
        [horizon, horizon + lag, cutoff],
    )

    for column in metadata_columns:
        if connection.sql(
            f"""
            SELECT 1 FROM assignments JOIN outcomes USING (loan_id)
            WHERE {outcome_metadata[column]} IS DISTINCT FROM {column}
            LIMIT 1
            """
        ).fetchone():
            raise ValueError(
                f"Outcome {column} disagrees with the split protocol or cutoff"
            )


def _assignment_sha256(connection: duckdb.DuckDBPyConnection) -> str:
    rows = connection.execute(
        """
        SELECT loan_id, CAST(as_of_month AS VARCHAR), split
        FROM assignments WHERE split IS NOT NULL ORDER BY loan_id
        """
    )
    digest = hashlib.sha256()
    while batch := rows.fetchmany(2048):
        for row in batch:
            digest.update((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
    return digest.hexdigest()


def _write_split_files(
    connection: duckdb.DuckDBPyConnection, output: Path
) -> dict[str, Any]:
    assignment_sha256 = _assignment_sha256(connection)
    connection.sql(
        """
        SELECT loan_id, as_of_month, split, outcome_end_month,
               label_available_month, is_mature
        FROM assignments WHERE split IS NOT NULL
        ORDER BY as_of_month, loan_id
        """
    ).write_parquet(str(output / "splits.parquet"), compression="zstd")
    connection.sql(
        """
        SELECT loan_id, as_of_month, split, label
        FROM assignments
        WHERE split IN ('train', 'tune', 'calibration') AND is_mature AND label IS NOT NULL
        ORDER BY as_of_month, loan_id
        """
    ).write_parquet(str(output / "development.parquet"), compression="zstd")
    connection.sql(
        """
        SELECT split, as_of_month, count(*) AS assigned_rows,
               count(*) FILTER (WHERE is_mature) AS mature_rows,
               CASE WHEN split <> 'oot' THEN count(*) FILTER (
                   WHERE is_mature AND label IS NOT NULL) END AS known_outcomes,
               CASE WHEN split <> 'oot' THEN count(*) FILTER (
                   WHERE is_mature AND label IS NULL) END AS unknown_outcomes
        FROM assignments WHERE split IS NOT NULL
        GROUP BY split, as_of_month ORDER BY as_of_month, split
        """
    ).write_csv(str(output / "cohort_coverage.csv"), header=True)
    return {
        "assignment_sha256": assignment_sha256,
        "outside_windows_rows": connection.sql(
            "SELECT count(*) FROM assignments WHERE split IS NULL"
        ).fetchone()[0],
        "split_counts": {
            split: {"assigned_rows": assigned, "mature_rows": mature}
            for split, assigned, mature in connection.sql(
                """
                SELECT windows.split, count(assignments.loan_id),
                       count(assignments.loan_id) FILTER (WHERE is_mature)
                FROM windows LEFT JOIN assignments USING (split) GROUP BY windows.split
                """
            ).fetchall()
        },
        "files": {
            name: file_sha256(output / name)
            for name in ("splits.parquet", "development.parquet", "cohort_coverage.csv")
        },
    }


def build_temporal_split(
    snapshots: Path,
    outcomes: Path,
    protocol_path: Path,
    performance_cutoff: str,
    output_dir: Path,
) -> dict[str, Any]:
    """Publish a temporal assignment bundle with a development-only label table."""
    cutoff = _parse_month(performance_cutoff, "Performance cutoff")
    protocol_bytes = protocol_path.read_bytes()
    protocol = yaml.safe_load(protocol_bytes)
    windows, horizon, lag = _read_split_rules(protocol)
    if output_dir.exists():
        raise FileExistsError(f"Choose a new split output directory: {output_dir}")
    input_hashes = {
        "snapshots_sha256": file_sha256(snapshots),
        "outcomes_sha256": file_sha256(outcomes),
    }

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".split-", dir=output_dir.parent) as temp:
        staged = Path(temp) / "output"
        staged.mkdir()
        with duckdb.connect() as connection:
            _prepare_assignments(
                connection, snapshots, outcomes, windows, horizon, lag, cutoff
            )
            manifest = {
                "manifest_version": 1,
                "protocol_version": protocol["protocol_version"],
                "protocol_sha256": hashlib.sha256(protocol_bytes).hexdigest(),
                "performance_cutoff": performance_cutoff,
                "horizon_months": horizon,
                "reporting_lag_months": lag,
                "windows": {
                    split: {"start": start.isoformat()[:7], "end": end.isoformat()[:7]}
                    for split, start, end in windows
                },
                **input_hashes,
                **_write_split_files(connection, staged),
            }
        if input_hashes != {
            "snapshots_sha256": file_sha256(snapshots),
            "outcomes_sha256": file_sha256(outcomes),
        }:
            raise ValueError("Snapshots or outcomes changed during split construction")
        (staged / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        staged.rename(output_dir)
    return manifest


def read_development_split(
    connection: duckdb.DuckDBPyConnection, output_dir: Path, split: str
) -> duckdb.DuckDBPyRelation:
    """Load known outcomes for a development role."""
    if split not in _DEVELOPMENT_SPLITS:
        raise ValueError("Development split must be train, tune, or calibration")
    path = output_dir / "development.parquet"
    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    if file_sha256(path) != manifest.get("files", {}).get(path.name):
        raise ValueError("Development table does not match the split manifest")
    return connection.read_parquet(str(path)).filter(f"split = '{split}'")
