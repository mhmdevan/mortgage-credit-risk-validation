"""Label Freddie Mac decision snapshots from calendar-month follow-up."""

import json
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import duckdb

from credit_risk.data_quality import read_validation_manifest
from credit_risk.ingestion import file_sha256
from credit_risk.snapshots import SNAPSHOTS_FILE, read_snapshot_manifest

_HORIZON_MONTHS = 12
_OUTCOMES_FILE = "outcomes.parquet"


def build_freddie_mac_outcomes(
    validated_dir: Path,
    snapshots_dir: Path,
    output_dir: Path,
    *,
    performance_cutoff: date | None = None,
) -> dict[str, Any]:
    """Publish one three-state label per snapshot from the same validation run."""
    validation = read_validation_manifest(validated_dir)
    snapshots = read_snapshot_manifest(snapshots_dir)
    source_identity = {
        "validation_manifest_sha256": file_sha256(validated_dir / "manifest.json"),
        "archive_sha256": validation["archive_sha256"],
        "schema_version": validation["schema_version"],
    }
    if any(snapshots.get(key) != value for key, value in source_identity.items()):
        raise ValueError("Snapshots and validated performance refer to different runs")

    expected_snapshots = snapshots["eligible_loans"]
    cutoff_override = performance_cutoff.replace(day=1) if performance_cutoff else None
    identity = {
        **source_identity,
        "manifest_version": 1,
        "outcome_rules_version": 1,
        "snapshot_manifest_sha256": file_sha256(snapshots_dir / "manifest.json"),
        "horizon_months": _HORIZON_MONTHS,
        "requested_cutoff_month": cutoff_override.isoformat()
        if cutoff_override
        else None,
        "input_snapshots": expected_snapshots,
        "parquet_writer": {"duckdb": duckdb.__version__, "compression": "zstd"},
    }
    if output_dir.exists():
        return _read_completed_outcomes(output_dir, identity)

    performance = validation["tables"]["performance_monthly"]["files"]["accepted"]
    performance_path = validated_dir / performance["file"]
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".outcomes-", dir=output_dir.parent) as temp:
        work_dir = Path(temp)
        staged = work_dir / "output"
        staged.mkdir()
        with duckdb.connect(
            config={"threads": 1, "temp_directory": str(work_dir / "spill")}
        ) as connection:
            last_report = connection.execute(
                "SELECT max(reporting_month) FROM read_parquet(?)",
                [str(performance_path)],
            ).fetchone()[0]
            cutoff = cutoff_override or last_report
            if cutoff is None and expected_snapshots:
                raise ValueError("Cannot label snapshots without a performance cutoff")
            _classify_outcomes(
                connection, snapshots_dir / SNAPSHOTS_FILE, performance_path, cutoff
            )
            manifest = {
                **identity,
                "performance_cutoff_month": cutoff.isoformat() if cutoff else None,
                "last_accepted_report_month": last_report.isoformat()
                if last_report
                else None,
                "cutoff_source": "provided"
                if cutoff_override
                else "last_accepted_report",
                **_write_outcomes(connection, staged, expected_snapshots),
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
                return _read_completed_outcomes(output_dir, identity)
            raise
    return manifest


def _classify_outcomes(
    connection: duckdb.DuckDBPyConnection,
    snapshots: Path,
    performance: Path,
    cutoff: date | None,
) -> None:
    connection.execute(
        """
        CREATE TEMP TABLE loan_outcomes AS
        WITH windows AS (
            SELECT loan_id, as_of_month,
                   (as_of_month + ? * INTERVAL '1 month')::DATE AS horizon_end_month,
                   coalesce(horizon_end_month <= cutoff, false) AS horizon_mature,
                   CASE WHEN cutoff IS NOT NULL THEN least(horizon_end_month, cutoff)
                       END AS observed_through_month
            FROM read_parquet(?)
            CROSS JOIN (SELECT ?::DATE AS cutoff)
        ), performance AS (
            SELECT loan_id, reporting_month, delinquency_status, zero_balance_code,
                   coalesce(zero_balance_month, reporting_month) AS effective_month,
                   CASE WHEN regexp_full_match(delinquency_status, '[0-9]{2}')
                       THEN delinquency_status::UTINYINT END AS numeric_status,
                   zero_balance_month IS NOT NULL OR zero_balance_code IS NOT NULL
                       AS has_termination
            FROM read_parquet(?)
        ), first_exit_evidence AS (
            SELECT w.loan_id, p.effective_month AS termination_month, p.zero_balance_code
            FROM windows AS w
            JOIN performance AS p USING (loan_id)
            WHERE p.has_termination AND p.reporting_month <= w.observed_through_month
                AND p.effective_month <= w.observed_through_month
            QUALIFY dense_rank() OVER (PARTITION BY w.loan_id ORDER BY p.effective_month) = 1
        ), first_exit AS (
            SELECT loan_id, termination_month,
                   CASE WHEN count(DISTINCT zero_balance_code) = 1 THEN min(zero_balance_code)
                       END AS termination_code
            FROM first_exit_evidence
            GROUP BY loan_id, termination_month
        ), at_risk AS (
            SELECT w.*, termination_month, termination_code,
                   least(observed_through_month, coalesce(termination_month, observed_through_month))
                       AS followup_end_month
            FROM windows AS w
            LEFT JOIN first_exit USING (loan_id)
        ), observed AS (
            SELECT risk.*, greatest(
                       0, coalesce(date_diff('month', risk.as_of_month, risk.followup_end_month), 0)
                   )::UTINYINT AS at_risk_months,
                   count(p.reporting_month)::UTINYINT AS followup_months,
                   count(p.numeric_status)::UTINYINT AS known_status_months,
                   min(p.reporting_month) FILTER (WHERE p.numeric_status >= 3) AS event_month,
                   min(p.reporting_month) FILTER (WHERE p.delinquency_status = 'RA') AS reo_month
            FROM at_risk AS risk
            LEFT JOIN performance AS p
                ON p.loan_id = risk.loan_id AND p.reporting_month > risk.as_of_month
                AND p.reporting_month <= risk.followup_end_month
            GROUP BY ALL
        ), classified AS (
            SELECT *, CASE
                WHEN event_month IS NOT NULL THEN 'observed_90_plus'
                WHEN termination_month <= as_of_month THEN 'termination_at_or_before_snapshot'
                WHEN horizon_mature AND known_status_months = ? THEN 'complete_followup'
                WHEN termination_code = '01' AND known_status_months = at_risk_months
                    THEN 'voluntary_payoff'
                WHEN termination_month IS NOT NULL AND termination_code IS NULL
                    THEN 'unconfirmed_termination'
                WHEN termination_code <> '01' THEN 'other_termination'
                WHEN reo_month IS NOT NULL THEN 'reo_status'
                WHEN followup_months < at_risk_months THEN 'missing_month'
                WHEN known_status_months < followup_months THEN 'unknown_delinquency'
                ELSE 'immature_horizon'
            END AS outcome_reason
            FROM observed
        )
        SELECT loan_id, as_of_month,
               (CASE WHEN event_month IS NOT NULL THEN 1
                     WHEN outcome_reason IN ('complete_followup', 'voluntary_payoff') THEN 0
                 END)::TINYINT AS label,
               outcome_reason, event_month, followup_months, known_status_months, at_risk_months,
               horizon_end_month, horizon_mature, termination_month, termination_code,
               coalesce(event_month = termination_month, false) AS event_in_termination_month,
               reo_month
        FROM classified
        """,
        [_HORIZON_MONTHS, str(snapshots), cutoff, str(performance), _HORIZON_MONTHS],
    )


def _write_outcomes(
    connection: duckdb.DuckDBPyConnection, staged: Path, expected_snapshots: int
) -> dict[str, Any]:
    count, distinct_loans, mature, same_month, reo = connection.sql(
        """
        SELECT count(*), count(DISTINCT loan_id), count(*) FILTER (WHERE horizon_mature),
               count(*) FILTER (WHERE event_in_termination_month), count(reo_month)
        FROM loan_outcomes
        """
    ).fetchone()
    if count != expected_snapshots or count != distinct_loans:
        raise ValueError("Outcomes must account for each eligible snapshot once")

    label_counts = dict.fromkeys(("positive", "negative", "unknown"), 0)
    reasons: dict[str, int] = {}
    months: dict[str, dict[str, Any]] = {}
    rows = connection.sql(
        """
        SELECT strftime(as_of_month, '%Y-%m'), horizon_mature, label, outcome_reason, count(*)
        FROM loan_outcomes
        GROUP BY ALL
        ORDER BY 1
        """
    ).fetchall()
    for month, horizon_mature, label, reason, loans in rows:
        label_name = {1: "positive", 0: "negative", None: "unknown"}[label]
        counts = months.setdefault(
            month,
            {
                "as_of_month": month,
                "horizon_mature": horizon_mature,
                "label_counts": dict.fromkeys(label_counts, 0),
                "unknown_reasons": {},
            },
        )
        counts["label_counts"][label_name] += loans
        if label is None:
            counts["unknown_reasons"][reason] = loans
        label_counts[label_name] += loans
        reasons[reason] = reasons.get(reason, 0) + loans

    path = staged / _OUTCOMES_FILE
    connection.sql(
        "SELECT * FROM loan_outcomes ORDER BY loan_id, as_of_month"
    ).write_parquet(str(path), compression="zstd")
    return {
        "label_counts": label_counts,
        "outcome_reasons": reasons,
        "mature_snapshots": mature,
        "events_in_termination_month": same_month,
        "reo_snapshots": reo,
        "monthly_coverage": list(months.values()),
        "files": {_OUTCOMES_FILE: file_sha256(path)},
    }


def read_outcome_manifest(output_dir: Path) -> dict[str, Any]:
    """Load a completed outcome bundle and check the Parquet checksum."""
    error_message = f"Outcome output is incomplete or invalid in {output_dir}"
    try:
        manifest = json.loads(
            (output_dir / "manifest.json").read_text(encoding="utf-8")
        )
        if (
            manifest["manifest_version"] != 1
            or manifest["outcome_rules_version"] != 1
            or sum(manifest["label_counts"].values()) != manifest["input_snapshots"]
            or sum(manifest["outcome_reasons"].values()) != manifest["input_snapshots"]
            or manifest["files"][_OUTCOMES_FILE]
            != file_sha256(output_dir / _OUTCOMES_FILE)
        ):
            raise ValueError(error_message)
    except (
        AttributeError,
        KeyError,
        OSError,
        TypeError,
        UnicodeError,
        json.JSONDecodeError,
    ) as error:
        raise ValueError(error_message) from error
    return manifest


def _read_completed_outcomes(
    output_dir: Path, identity: dict[str, Any]
) -> dict[str, Any]:
    error_message = (
        f"Cannot reuse {output_dir}. Its outcome manifest or Parquet file differs "
        "from this run. Choose a new --output-dir."
    )
    try:
        manifest = read_outcome_manifest(output_dir)
    except ValueError as error:
        raise ValueError(error_message) from error
    if any(
        key not in manifest or manifest[key] != value for key, value in identity.items()
    ):
        raise ValueError(error_message)
    return manifest
