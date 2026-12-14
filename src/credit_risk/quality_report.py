"""Summarize Freddie Mac data quality by source file and month."""

import csv
import json
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import duckdb

from credit_risk.data_quality import MONTH_COLUMNS, read_validation_manifest
from credit_risk.freddie_mac import load_freddie_mac_schema
from credit_risk.ingestion import file_sha256, read_ingestion_manifest

type MonthGroup = tuple[int, str | None]
_TOTAL: MonthGroup = (1, None)
_CODE_COLUMNS = {
    "origination": (
        "first_time_homebuyer",
        "occupancy_status",
        "channel",
        "loan_purpose",
        "property_valuation_method",
    ),
    "performance_monthly": (
        "delinquency_status",
        "zero_balance_code",
        "modification_flag",
        "borrower_assistance_plan",
    ),
}
_JSON_NAME = "data_quality.json"
_CSV_NAME = "data_quality.csv"


def write_quality_report(
    input_dir: Path, validated_dir: Path, output_dir: Path
) -> dict[str, Any]:
    """Write a report for one verified ingestion and validation pair."""
    input_manifest = read_ingestion_manifest(input_dir)
    validation = read_validation_manifest(validated_dir)
    schema = load_freddie_mac_schema()
    input_hash = file_sha256(input_dir / "manifest.json")
    if validation["input_manifest_sha256"] != input_hash or any(
        validation[key] != input_manifest[key]
        for key in ("archive_sha256", "schema_version", "schema_sha256")
    ):
        raise ValueError("Ingestion and validation manifests refer to different runs")
    if validation["schema_version"] != schema["schema_version"]:
        raise ValueError(
            "Validation schema does not match the packaged Freddie Mac schema"
        )

    identity = {
        "report_version": 1,
        "input_manifest_sha256": input_hash,
        "validation_manifest_sha256": file_sha256(validated_dir / "manifest.json"),
    }
    if output_dir.exists():
        return _read_completed_report(output_dir, identity)

    with duckdb.connect(config={"threads": 2}) as connection:
        tables = {}
        for table, month_column in MONTH_COLUMNS.items():
            saved = validation["tables"][table]
            input_record = input_manifest["tables"][table]
            paths = (
                input_dir / input_record["file"],
                validated_dir / saved["files"]["accepted"]["file"],
                validated_dir / saved["files"]["quarantined"]["file"],
            )
            month_sql = (
                f"CASE WHEN isfinite({month_column}) AND day({month_column}) = 1 "
                f"THEN strftime({month_column}, '%Y-%m') END"
            )
            flow = _row_flow(connection, paths, month_sql)
            if any(saved[metric] != value for metric, value in flow[_TOTAL].items()):
                raise ValueError(f"Report counts do not match validation for {table}")

            columns = schema["tables"][table]
            profiles = _profiles(connection, paths[1], month_sql, columns)
            codes = _code_counts(connection, paths[1], month_sql, _CODE_COLUMNS[table])
            empty = _profile(0, 0, None, None, (0,) * (2 * len(columns)), columns)
            groups = {
                scope: {
                    **counts,
                    **profiles.get(scope, empty),
                    "code_counts": codes.get(scope, {}),
                }
                for scope, counts in flow.items()
            }
            months = sorted(
                (month for is_total, month in groups if not is_total),
                key=lambda month: (month is None, month or ""),
            )
            tables[table] = {
                "source_member": input_record["source_member"],
                "month_column": month_column,
                "total": groups[_TOTAL],
                "partitions": [
                    {"month": month, **groups[(0, month)]} for month in months
                ],
            }

    report = {
        **identity,
        "archive_name": input_manifest["archive_name"],
        "archive_sha256": input_manifest["archive_sha256"],
        "origination_vintage": input_manifest["origination_vintage"],
        "schema_version": validation["schema_version"],
        "quality_rules_version": validation["quality_rules_version"],
        "tables": tables,
    }
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".quality-report-", dir=output_dir.parent) as temp:
        staged = Path(temp) / "output"
        staged.mkdir()
        _write_csv(staged / _CSV_NAME, tables)
        report["csv_sha256"] = file_sha256(staged / _CSV_NAME)
        (staged / _JSON_NAME).write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        try:
            staged.rename(output_dir)
        except OSError:
            if output_dir.exists():
                return _read_completed_report(output_dir, identity)
            raise
    return report


def _row_flow(
    connection: duckdb.DuckDBPyConnection,
    paths: tuple[Path, Path, Path],
    month_sql: str,
) -> dict[MonthGroup, dict[str, Any]]:
    rows = connection.execute(
        f"""
        WITH row_states AS (
            SELECT {month_sql} AS month, 'input' AS state, NULL::VARCHAR AS reason
            FROM read_parquet(?)
            UNION ALL
            SELECT {month_sql}, 'accepted', NULL::VARCHAR FROM read_parquet(?)
            UNION ALL
            SELECT {month_sql}, 'quarantined', quality_reason FROM read_parquet(?)
        )
        SELECT grouping(month), month, state, reason, count(*)
        FROM row_states
        GROUP BY GROUPING SETS ((state, reason), (month, state, reason))
        """,
        [str(path) for path in paths],
    ).fetchall()
    result = {}
    for is_total, month, state, reason, count in rows:
        bucket = result.setdefault(
            (is_total, month),
            {
                "input_rows": 0,
                "accepted_rows": 0,
                "quarantined_rows": 0,
                "quarantine_reasons": {},
            },
        )
        bucket[f"{state}_rows"] += count
        if state == "quarantined":
            bucket["quarantine_reasons"][reason] = count
    for bucket in result.values():
        removed = (
            bucket["input_rows"] - bucket["accepted_rows"] - bucket["quarantined_rows"]
        )
        if removed < 0:
            raise ValueError("Partition output counts exceed the ingested row count")
        bucket["exact_duplicates_removed"] = removed
    return result


def _profiles(
    connection: duckdb.DuckDBPyConnection,
    accepted: Path,
    month_sql: str,
    columns: list[dict[str, Any]],
) -> dict[MonthGroup, dict[str, Any]]:
    aggregates = []
    parameters: list[Any] = [str(accepted)]
    for column in columns:
        name = f'"{column["name"]}"'
        aggregates.append(f"count(*) FILTER (WHERE {name} IS NULL)")
        if missing_codes := column.get("missing_codes"):
            aggregates.append(
                f"count(*) FILTER (WHERE list_contains(CAST(? AS {column['type']}[]), {name}))"
            )
            parameters.append(missing_codes)
        else:
            aggregates.append("0")
    rows = connection.execute(
        f"""
        WITH accepted AS (
            SELECT *, {month_sql} AS month FROM read_parquet(?)
        )
        SELECT grouping(month), month, count(*), count(DISTINCT loan_id),
               min(month), max(month), {", ".join(aggregates)}
        FROM accepted
        GROUP BY GROUPING SETS ((), (month))
        """,
        parameters,
    ).fetchall()
    return {
        (is_total, month): _profile(count, loans, first, last, values, columns)
        for is_total, month, count, loans, first, last, *values in rows
    }


def _profile(
    accepted_rows: int,
    distinct_loans: int,
    first_month: str | None,
    last_month: str | None,
    counts: list[int] | tuple[int, ...],
    columns: list[dict[str, Any]],
) -> dict[str, Any]:
    missingness = {}
    for column, (nulls, sentinels) in zip(columns, batched(counts, 2), strict=True):
        missing = nulls + sentinels
        missingness[column["name"]] = {
            "null_rows": nulls,
            "sentinel_rows": sentinels,
            "missing_rows": missing,
            "missing_rate": missing / accepted_rows if accepted_rows else None,
        }
    return {
        "distinct_loans": distinct_loans,
        "first_month": first_month,
        "last_month": last_month,
        "missingness": missingness,
    }


def _code_counts(
    connection: duckdb.DuckDBPyConnection,
    accepted: Path,
    month_sql: str,
    fields: tuple[str, ...],
) -> dict[MonthGroup, dict[str, list[dict[str, Any]]]]:
    buckets = {}
    for field in fields:
        rows = connection.execute(
            f"""
            WITH accepted AS (
                SELECT {month_sql} AS month, {field} AS code FROM read_parquet(?)
            )
            SELECT grouping(month), month, code, count(*) FROM accepted
            GROUP BY GROUPING SETS ((code), (month, code))
            ORDER BY grouping(month), month, code
            """,
            [str(accepted)],
        ).fetchall()
        for is_total, month, code, count in rows:
            by_field = buckets.setdefault((is_total, month), {})
            by_field.setdefault(field, []).append({"code": code, "rows": count})
    return buckets


def _write_csv(path: Path, tables: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "table",
                "source_member",
                "scope",
                "month",
                "metric",
                "field",
                "category",
                "value",
            ]
        )
        for table, info in tables.items():
            groups = [("file", info["total"])]
            groups.extend(("month", partition) for partition in info["partitions"])
            for scope, values in groups:
                context = (table, info["source_member"], scope, values.get("month"))
                for metric in (
                    "input_rows",
                    "accepted_rows",
                    "quarantined_rows",
                    "exact_duplicates_removed",
                    "distinct_loans",
                    "first_month",
                    "last_month",
                ):
                    writer.writerow((*context, metric, "", "", values[metric]))
                for reason, count in sorted(values["quarantine_reasons"].items()):
                    writer.writerow((*context, "quarantine_reason", "", reason, count))
                for field, metrics in values["missingness"].items():
                    for metric, value in metrics.items():
                        writer.writerow((*context, metric, field, "", value))
                for field, codes in values["code_counts"].items():
                    for code in codes:
                        writer.writerow(
                            (*context, "code_rows", field, code["code"], code["rows"])
                        )


def _read_completed_report(
    output_dir: Path, identity: dict[str, Any]
) -> dict[str, Any]:
    message = (
        f"Cannot reuse {output_dir}. Its report files differ from this run. "
        "Choose a new --output-dir."
    )
    try:
        report = json.loads((output_dir / _JSON_NAME).read_text(encoding="utf-8"))
        if any(report[key] != value for key, value in identity.items()) or (
            report["csv_sha256"] != file_sha256(output_dir / _CSV_NAME)
        ):
            raise ValueError(message)
    except (OSError, KeyError, TypeError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(message) from error
    return report
