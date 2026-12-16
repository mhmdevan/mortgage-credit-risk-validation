"""Select one early-life decision snapshot per eligible Freddie Mac loan."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import duckdb

from credit_risk.data_quality import read_validation_manifest
from credit_risk.freddie_mac import load_freddie_mac_schema
from credit_risk.ingestion import file_sha256

_ELIGIBILITY_FILE = "eligibility.parquet"
SNAPSHOTS_FILE = "snapshots.parquet"


def build_freddie_mac_snapshots(input_dir: Path, output_dir: Path) -> dict[str, Any]:
    """Publish the eligible cohort and an audit row for every accepted loan."""
    validation = read_validation_manifest(input_dir)
    if validation["schema_version"] != load_freddie_mac_schema()["schema_version"]:
        raise ValueError(
            "Validation schema does not match the packaged Freddie Mac schema"
        )

    tables = validation["tables"]
    origination = tables["origination"]
    expected_loans = origination.get("accepted_rows")
    if type(expected_loans) is not int or expected_loans < 0:
        raise ValueError("Invalid accepted origination count in validation manifest")

    identity = {
        "manifest_version": 1,
        "eligibility_rules_version": 1,
        "validation_manifest_sha256": file_sha256(input_dir / "manifest.json"),
        "archive_sha256": validation["archive_sha256"],
        "schema_version": validation["schema_version"],
        "input_loans": expected_loans,
        "parquet_writer": {"duckdb": duckdb.__version__, "compression": "zstd"},
    }
    if output_dir.exists():
        return _read_completed_snapshots(output_dir, identity)

    performance = tables["performance_monthly"]["files"]
    paths = [
        input_dir / origination["files"]["accepted"]["file"],
        input_dir / performance["accepted"]["file"],
        input_dir / performance["quarantined"]["file"],
    ]
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".snapshots-", dir=output_dir.parent) as temp:
        work_dir = Path(temp)
        staged = work_dir / "output"
        staged.mkdir()
        with duckdb.connect(
            config={"threads": 1, "temp_directory": str(work_dir / "spill")}
        ) as connection:
            _classify_loans(connection, paths)
            manifest = {
                **identity,
                **_write_snapshots(connection, staged, expected_loans),
            }
        (staged / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        try:
            staged.rename(output_dir)
        except OSError:
            if output_dir.exists():
                return _read_completed_snapshots(output_dir, identity)
            raise
    return manifest


def _classify_loans(connection: duckdb.DuckDBPyConnection, paths: list[Path]) -> None:
    connection.execute(
        """
        CREATE TEMP TABLE snapshot_eligibility AS
        WITH origination AS (
            SELECT loan_id, first_payment_month FROM read_parquet(?)
        ), performance AS (
            SELECT loan_id, reporting_month, delinquency_status,
                   zero_balance_code, zero_balance_month
            FROM read_parquet(?)
        ), reports AS (
            SELECT loan_id, reporting_month, delinquency_status,
                   false AS quarantined
            FROM performance
            UNION ALL
            -- An identifiable quarantine record still establishes a report month.
            SELECT DISTINCT loan_id, reporting_month, NULL AS delinquency_status,
                   true AS quarantined
            FROM read_parquet(?)
            WHERE isfinite(reporting_month) AND day(reporting_month) = 1
        ), first_report AS (
            SELECT reports.*
            FROM reports
            JOIN origination USING (loan_id)
            WHERE reporting_month BETWEEN first_payment_month
                AND first_payment_month + INTERVAL '2 months'
            QUALIFY row_number() OVER (
                PARTITION BY loan_id ORDER BY reporting_month, quarantined DESC
            ) = 1
        ), first_termination AS (
            SELECT loan_id,
                   min(greatest(
                       reporting_month, coalesce(zero_balance_month, reporting_month)
                   )) AS termination_known_month
            FROM performance
            WHERE zero_balance_code IS NOT NULL OR zero_balance_month IS NOT NULL
            GROUP BY loan_id
        )
        SELECT origination.loan_id, first_payment_month,
               first_report.reporting_month AS candidate_month,
               first_report.delinquency_status AS candidate_status,
               first_termination.termination_known_month,
               CASE
                   WHEN candidate_month IS NULL THEN 'no_report_in_window'
                   WHEN first_report.quarantined THEN 'quarantined_first_report'
                   WHEN termination_known_month IS NOT NULL THEN 'terminated_by_snapshot'
                   WHEN candidate_status IS NULL OR candidate_status = 'XX'
                       THEN 'unknown_delinquency'
                   WHEN candidate_status <> '00' THEN 'not_current'
               END AS exclusion_reason
        FROM origination
        LEFT JOIN first_report USING (loan_id)
        LEFT JOIN first_termination
            ON origination.loan_id = first_termination.loan_id
            AND first_termination.termination_known_month <= first_report.reporting_month
        """,
        [str(path) for path in paths],
    )


def _write_snapshots(
    connection: duckdb.DuckDBPyConnection, staged: Path, expected_loans: int
) -> dict[str, Any]:
    count, distinct_loans = connection.sql(
        "SELECT count(*), count(DISTINCT loan_id) FROM snapshot_eligibility"
    ).fetchone()
    if count != expected_loans or distinct_loans != count:
        raise ValueError(
            "Snapshot eligibility must account for each accepted loan once"
        )

    counts = dict(
        connection.sql(
            "SELECT exclusion_reason, count(*) FROM snapshot_eligibility GROUP BY 1"
        ).fetchall()
    )
    eligible = counts.pop(None, 0)
    eligibility = connection.sql("SELECT * FROM snapshot_eligibility ORDER BY loan_id")
    snapshots = connection.sql(
        """
        SELECT loan_id, candidate_month AS as_of_month, first_payment_month
        FROM snapshot_eligibility
        WHERE exclusion_reason IS NULL
        ORDER BY loan_id
        """
    )
    files = {}
    for name, relation in (
        (_ELIGIBILITY_FILE, eligibility),
        (SNAPSHOTS_FILE, snapshots),
    ):
        path = staged / name
        relation.write_parquet(str(path), compression="zstd")
        files[name] = file_sha256(path)

    return {
        "eligible_loans": eligible,
        "excluded_loans": count - eligible,
        "exclusion_reasons": counts,
        "files": files,
    }


def read_snapshot_manifest(output_dir: Path) -> dict[str, Any]:
    """Load a completed snapshot manifest and verify the Parquet checksums."""
    error_message = f"Snapshot output is incomplete or invalid in {output_dir}"
    try:
        manifest = json.loads(
            (output_dir / "manifest.json").read_text(encoding="utf-8")
        )
        reasons = manifest["exclusion_reasons"]
        excluded = manifest["excluded_loans"]
        if (
            manifest["manifest_version"] != 1
            or manifest["eligibility_rules_version"] != 1
            or manifest["eligible_loans"] + excluded != manifest["input_loans"]
            or not isinstance(reasons, dict)
            or sum(reasons.values()) != excluded
            or any(
                manifest["files"][name] != file_sha256(output_dir / name)
                for name in (_ELIGIBILITY_FILE, SNAPSHOTS_FILE)
            )
        ):
            raise ValueError(error_message)
    except (KeyError, OSError, TypeError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(error_message) from error
    return manifest


def _read_completed_snapshots(
    output_dir: Path, identity: dict[str, Any]
) -> dict[str, Any]:
    error_message = (
        f"Cannot reuse {output_dir}. Its snapshot manifest or Parquet files differ "
        "from this run. Choose a new --output-dir."
    )
    try:
        manifest = read_snapshot_manifest(output_dir)
    except ValueError as error:
        raise ValueError(error_message) from error
    if any(manifest.get(key) != value for key, value in identity.items()):
        raise ValueError(error_message)
    return manifest
