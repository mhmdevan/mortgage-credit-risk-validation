"""Prepare manual outcome review cases and compare the REO sensitivity rule."""

import csv
import json
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import duckdb

from credit_risk.data_quality import read_validation_manifest
from credit_risk.ingestion import file_sha256
from credit_risk.outcomes import read_outcome_manifest

_REVIEW_TEMPLATE = "review_template.csv"
_REVIEW_KEY = "review_key.csv"
_PATHS = "monthly_paths.csv"
_SENSITIVITY = "outcome_sensitivity.csv"
_AUDIT_FILES = (_REVIEW_TEMPLATE, _REVIEW_KEY, _PATHS, _SENSITIVITY)
_PER_LABEL = 10
_LABEL_NAMES = {"1": "positive", "0": "negative", "unknown": "unknown"}


def prepare_outcome_audit(
    validated_dir: Path, outcomes_dir: Path, output_dir: Path
) -> dict[str, Any]:
    """Publish a repeatable case sample, independent review inputs and summary."""
    validation = read_validation_manifest(validated_dir)
    outcomes = read_outcome_manifest(outcomes_dir)
    validation_hash = file_sha256(validated_dir / "manifest.json")
    if outcomes.get("validation_manifest_sha256") != validation_hash:
        raise ValueError("Outcomes and validated performance refer to different runs")

    cutoff = outcomes["performance_cutoff_month"]
    identity = {
        "audit_version": 1,
        "outcome_manifest_sha256": file_sha256(outcomes_dir / "manifest.json"),
        "validation_manifest_sha256": validation_hash,
        "cases_per_label": _PER_LABEL,
        "performance_cutoff_month": cutoff,
    }
    if output_dir.exists():
        return _read_audit(output_dir, identity)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    performance = validation["tables"]["performance_monthly"]["files"]
    with TemporaryDirectory(prefix=".outcome-audit-", dir=output_dir.parent) as temp:
        staged = Path(temp) / "output"
        staged.mkdir()
        with duckdb.connect(config={"threads": 1}) as connection:
            connection.read_parquet(str(outcomes_dir / "outcomes.parquet")).create_view(
                "outcomes"
            )
            _select_cases(connection, identity["outcome_manifest_sha256"])
            _write_review_files(
                connection,
                staged,
                validated_dir / performance["accepted"]["file"],
                validated_dir / performance["quarantined"]["file"],
                cutoff,
            )
            summary = _write_sensitivity(connection, staged)
            if summary["primary_labels"] != outcomes["label_counts"]:
                raise ValueError("Audit counts do not match the outcome manifest")

        manifest = {
            **identity,
            **summary,
            "files": {name: file_sha256(staged / name) for name in _AUDIT_FILES},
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
                return _read_audit(output_dir, identity)
            raise
    return manifest


def _select_cases(connection: duckdb.DuckDBPyConnection, outcome_hash: str) -> None:
    connection.execute(
        """
        CREATE TEMP TABLE review_cases AS
        WITH ranked AS (
            SELECT *, sha256('outcome-audit-v1|' || loan_id || '|' || as_of_month) AS draw_order,
                   row_number() OVER (
                       PARTITION BY label, outcome_reason ORDER BY draw_order, loan_id
                   ) AS reason_rank
            FROM outcomes
        ), sampled AS (
            SELECT * FROM ranked
            QUALIFY row_number() OVER (
                PARTITION BY label
                ORDER BY event_in_termination_month DESC, (reo_month IS NOT NULL) DESC,
                         reason_rank, draw_order, loan_id
            ) <= ?
        )
        SELECT 'case_' || substr(sha256(? || '|' || draw_order), 1, 16) AS case_id,
               loan_id, as_of_month, horizon_end_month, label, event_month, outcome_reason
        FROM sampled
        """,
        [_PER_LABEL, outcome_hash],
    )


def _write_review_files(
    connection: duckdb.DuckDBPyConnection,
    staged: Path,
    accepted: Path,
    quarantined: Path,
    cutoff: str | None,
) -> None:
    connection.sql(
        """
        SELECT case_id, as_of_month, horizon_end_month, ?::DATE AS performance_cutoff_month,
               NULL::VARCHAR AS reviewed_label, NULL::DATE AS reviewed_event_month
        FROM review_cases ORDER BY case_id
        """,
        params=[cutoff],
    ).write_csv(str(staged / _REVIEW_TEMPLATE), header=True)
    connection.sql(
        """
        SELECT case_id, loan_id, coalesce(label::VARCHAR, 'unknown') AS expected_label,
               event_month AS expected_event_month, outcome_reason
        FROM review_cases ORDER BY case_id
        """
    ).write_csv(str(staged / _REVIEW_KEY), header=True)
    connection.sql(
        """
        WITH evidence AS (
            SELECT loan_id, reporting_month, delinquency_status, zero_balance_code,
                   zero_balance_month, 'accepted' AS record_state, NULL::VARCHAR AS quality_reason
            FROM read_parquet(?)
            UNION ALL
            SELECT loan_id, reporting_month, delinquency_status, zero_balance_code,
                   zero_balance_month, 'quarantined', quality_reason
            FROM read_parquet(?)
        ), records AS (
            SELECT DISTINCT s.case_id, p.reporting_month, p.record_state, p.delinquency_status,
                   p.zero_balance_code, p.zero_balance_month, p.quality_reason
            FROM review_cases AS s JOIN evidence AS p USING (loan_id)
            WHERE isfinite(p.reporting_month) AND day(p.reporting_month) = 1
                AND p.reporting_month <= least(s.horizon_end_month, ?::DATE)
                AND (p.reporting_month >= s.as_of_month
                    OR p.zero_balance_code IS NOT NULL OR p.zero_balance_month IS NOT NULL)
        ), calendar AS (
            SELECT case_id, month::DATE AS reporting_month
            FROM review_cases
            CROSS JOIN LATERAL generate_series(
                as_of_month, least(horizon_end_month, ?::DATE), INTERVAL '1 month'
            ) AS series(month)
        )
        SELECT case_id, reporting_month, coalesce(record_state, 'missing') AS record_state,
               delinquency_status, zero_balance_code, zero_balance_month, quality_reason
        FROM calendar FULL JOIN records USING (case_id, reporting_month)
        ORDER BY ALL
        """,
        params=[str(accepted), str(quarantined), cutoff, cutoff],
    ).write_csv(str(staged / _PATHS), header=True)


def _write_sensitivity(
    connection: duckdb.DuckDBPyConnection, staged: Path
) -> dict[str, Any]:
    connection.sql(
        """
        SELECT as_of_month, horizon_mature, outcome_reason,
               coalesce(label::VARCHAR, 'unknown') AS primary_label,
               CASE WHEN reo_month IS NOT NULL THEN '1' ELSE primary_label END AS ra_label,
               coalesce(reo_month < event_month, false) AS earlier_event
        FROM outcomes
        """
    ).create_view("sensitivity")
    connection.sql(
        """
        SELECT coalesce(strftime(as_of_month, '%Y-%m'), 'all') AS cohort,
               horizon_mature, primary_label, ra_label, outcome_reason,
               count(*) AS loans, count(*) FILTER (WHERE earlier_event) AS earlier_events
        FROM sensitivity
        GROUP BY GROUPING SETS (
            (as_of_month, horizon_mature, primary_label, ra_label, outcome_reason),
            (horizon_mature, primary_label, ra_label, outcome_reason)
        )
        ORDER BY ALL
        """
    ).write_csv(str(staged / _SENSITIVITY), header=True)
    sample = dict.fromkeys(_LABEL_NAMES.values(), 0)
    primary = sample.copy()
    alternate = sample.copy()
    changed = 0
    earlier = 0
    for label, ra_label, count, dates in connection.sql(
        """
        SELECT primary_label, ra_label, count(*), count(*) FILTER (WHERE earlier_event)
        FROM sensitivity GROUP BY 1, 2
        """
    ).fetchall():
        primary[_LABEL_NAMES[label]] += count
        alternate[_LABEL_NAMES[ra_label]] += count
        changed += count if label != ra_label else 0
        earlier += dates
    for label, count in connection.sql(
        "SELECT coalesce(label::VARCHAR, 'unknown'), count(*) FROM review_cases GROUP BY 1"
    ).fetchall():
        sample[_LABEL_NAMES[label]] = count
    return {
        "sample_labels": sample,
        "primary_labels": primary,
        "ra_labels": alternate,
        "labels_changed": changed,
        "earlier_event_months": earlier,
    }


def compare_outcome_review(output_dir: Path, reviewed_csv: Path) -> dict[str, Any]:
    """Compare a filled review template by case ID and summarize disagreements."""
    _read_audit(output_dir, {"audit_version": 1})
    with (output_dir / _REVIEW_KEY).open(encoding="utf-8", newline="") as stream:
        expected = {row["case_id"]: row for row in csv.DictReader(stream)}

    comparisons: dict[str, bool] = {}
    seen: set[str] = set()
    with reviewed_csv.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if not {"case_id", "reviewed_label", "reviewed_event_month"}.issubset(
            reader.fieldnames or []
        ):
            raise ValueError(
                "Use the case ID, reviewed label and event month columns from the template"
            )
        for row in reader:
            case_id = (row["case_id"] or "").strip()
            if case_id not in expected or case_id in seen:
                raise ValueError(f"Invalid or repeated review case ID {case_id!r}")
            seen.add(case_id)
            label = (row["reviewed_label"] or "").strip().lower()
            event = (row["reviewed_event_month"] or "").strip()
            if not label and not event:
                continue
            if label not in _LABEL_NAMES or bool(event) != (label == "1"):
                raise ValueError(
                    f"Enter a label and any positive event month for case {case_id}"
                )
            if event:
                month = date.fromisoformat(event)
                if month.day != 1:
                    raise ValueError(
                        f"Use the first day of the event month for case {case_id}"
                    )
                event = month.isoformat()
            target = expected[case_id]
            comparisons[case_id] = (
                label == target["expected_label"]
                and event == target["expected_event_month"]
            )
    differences = [case_id for case_id, agrees in comparisons.items() if not agrees]
    return {
        "selected_cases": len(expected),
        "reviewed_cases": len(comparisons),
        "pending_cases": len(expected) - len(comparisons),
        "agreements": sum(comparisons.values()),
        "disagreements": len(differences),
        "disagreeing_case_ids": sorted(differences),
    }


def _read_audit(output_dir: Path, identity: dict[str, Any]) -> dict[str, Any]:
    error_message = (
        f"Cannot reuse outcome audit in {output_dir}. Choose a new --output-dir."
    )
    try:
        manifest = json.loads(
            (output_dir / "manifest.json").read_text(encoding="utf-8")
        )
        if any(manifest[key] != value for key, value in identity.items()) or any(
            manifest["files"][name] != file_sha256(output_dir / name)
            for name in _AUDIT_FILES
        ):
            raise ValueError(error_message)
    except (KeyError, OSError, TypeError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(error_message) from error
    return manifest
