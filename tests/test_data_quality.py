import csv
import json
import subprocess
from pathlib import Path
from zipfile import ZipFile

import duckdb
import pytest
import yaml

from credit_risk.ingestion import file_sha256, ingest_freddie_mac_archive


def _origination(loan_id: str, month: str = "201803", score: int = 740) -> str:
    return (
        f"{score}|{month}|N|204802|01234|0|1|P|91|40|225000|90|4.125|"
        f"R|N|FRM|MA|SF|021|{loan_id}|P|360|2|SYNTHETIC SELLER|N|||N|2|N|740"
    )


def _performance(loan_id: str, month: str, status: str, exit_code: str = "") -> str:
    fields = [""] * 35
    fields[:6] = [loan_id, month, "224997.53", status, "1", "359"]
    fields[8:10] = [exit_code, month if exit_code else ""]
    return "|".join(fields)


@pytest.fixture
def ingested_project(tmp_path: Path) -> Path:
    one, two, three, four, missing_parent = (
        f"{index:012d}" for index in (1, 2, 3, 4, 99)
    )
    origination = [
        _origination(one),
        _origination(one),
        _origination(two, score=710),
        _origination(two, score=780),
        _origination(three, month=""),
        _origination(four, score=9999),
        _origination(""),
    ]
    performance = [
        _performance(one, "201803", "00"),
        _performance(one, "201803", "00"),
        _performance(one, "201804", "RA"),
        _performance(one, "201805", "XX"),
        _performance(one, "201806", "99"),
        _performance(one, "201807", ""),
        _performance(one, "201808", "03"),
        _performance(one, "201808", "04"),
        _performance(one, "201809", "ZZ"),
        _performance(one, "201810", "03", "77"),
        _performance(one, "201811", "00", "01"),
        _performance(one, "", "00"),
        _performance(two, "201803", "00"),
        _performance(missing_parent, "201803", "00"),
        _performance("", "201803", "00"),
    ]
    config = Path(__file__).resolve().parents[1] / "source.yaml"
    contract = yaml.safe_load(config.read_text(encoding="utf-8"))
    contract["pilot"]["expected_origination_rows"] = len(origination)
    config_path = tmp_path / "source.yaml"
    config_path.write_text(yaml.safe_dump(contract), encoding="utf-8")

    sample_path = tmp_path / "sample_2018.zip"
    with ZipFile(sample_path, "w") as sample:
        sample.writestr("sample_orig_2018.txt", "\n".join(origination) + "\n")
        sample.writestr("sample_perf_2018.txt", "\n".join(performance) + "\n")
    ingest_freddie_mac_archive(
        sample_path, tmp_path / "data" / "processed", config_path
    )
    return tmp_path


def _run_cli(project: Path, command: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["credit-risk", command],
        cwd=project,
        capture_output=True,
        text=True,
        check=False,
    )


def test_quality_accounts_for_duplicates_and_quarantines_each_invalid_key(
    ingested_project: Path,
) -> None:
    result = _run_cli(ingested_project, "validate-data")
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["tables"] == {
        "origination": {
            "input_rows": 7,
            "exact_duplicates_removed": 1,
            "accepted_rows": 2,
            "quarantined_rows": 4,
            "quarantine_reasons": {
                "conflicting_key": 2,
                "invalid_loan_id": 1,
                "invalid_month": 1,
            },
        },
        "performance_monthly": {
            "input_rows": 15,
            "exact_duplicates_removed": 1,
            "accepted_rows": 6,
            "quarantined_rows": 8,
            "quarantine_reasons": {
                "conflicting_key": 2,
                "invalid_delinquency_status": 1,
                "invalid_loan_id": 1,
                "invalid_month": 1,
                "invalid_zero_balance_code": 1,
                "orphan_performance": 1,
                "quarantined_origination": 1,
            },
        },
    }

    output = ingested_project / "data" / "validated"
    with duckdb.connect() as connection:
        accepted = (
            connection.read_parquet(str(output / "performance_monthly.parquet"))
            .order("reporting_month")
            .project("delinquency_status, zero_balance_code")
            .fetchall()
        )
        conflicting_scores = (
            connection.read_parquet(str(output / "quarantine" / "origination.parquet"))
            .filter("quality_reason = 'conflicting_key'")
            .order("credit_score")
            .project("loan_id, credit_score")
            .fetchall()
        )
    assert accepted == [
        ("00", None),
        ("RA", None),
        ("XX", None),
        ("99", None),
        (None, None),
        ("00", "01"),
    ]
    assert conflicting_scores == [("000000000002", 710), ("000000000002", 780)]
    manifest_path = output / "manifest.json"
    before = manifest_path.read_bytes()
    manifest = json.loads(before)
    assert manifest["input_manifest_sha256"] == file_sha256(
        ingested_project / "data" / "processed" / "manifest.json"
    )
    for stats in manifest["tables"].values():
        for artifact in stats["files"].values():
            assert file_sha256(output / artifact["file"]) == artifact["sha256"]
    rerun = _run_cli(ingested_project, "validate-data")
    assert rerun.returncode == 0, rerun.stderr
    assert rerun.stdout == result.stdout
    assert manifest_path.read_bytes() == before


@pytest.mark.parametrize(
    ("issue", "error"),
    [
        ("missing_manifest", "Ingestion output is incomplete"),
        ("missing_table", "Ingestion output is incomplete"),
        ("wrong_count", "Expected 16 rows in performance_monthly, found 15"),
    ],
)
def test_incomplete_ingestion_never_publishes_validation(
    ingested_project: Path, issue: str, error: str
) -> None:
    source = ingested_project / "data" / "processed"
    manifest = source / "manifest.json"
    if issue == "missing_manifest":
        manifest.unlink()
    elif issue == "missing_table":
        (source / "performance_monthly.parquet").unlink()
    else:
        record = json.loads(manifest.read_text(encoding="utf-8"))
        record["tables"]["performance_monthly"]["rows"] += 1
        manifest.write_text(json.dumps(record), encoding="utf-8")

    result = _run_cli(ingested_project, "validate-data")
    assert result.returncode == 1
    assert error in result.stderr
    assert not (ingested_project / "data" / "validated").exists()
    assert not list((ingested_project / "data").glob(".validate-*"))


def test_quality_quarantines_date_with_a_non_monthly_day(
    ingested_project: Path,
) -> None:
    source = ingested_project / "data" / "processed"
    parquet = source / "performance_monthly.parquet"
    replacement = source / "replacement.parquet"
    with duckdb.connect() as connection:
        connection.sql(
            """
            SELECT * REPLACE (
                CASE WHEN reporting_month = DATE '2018-06-01' THEN DATE '2018-06-02'
                ELSE reporting_month END AS reporting_month
            )
            FROM read_parquet(?)
            """,
            params=[str(parquet)],
        ).write_parquet(str(replacement))
    replacement.replace(parquet)
    manifest_path = source / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["tables"]["performance_monthly"]["sha256"] = file_sha256(parquet)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    result = _run_cli(ingested_project, "validate-data")
    assert result.returncode == 0, result.stderr
    performance = json.loads(result.stdout)["tables"]["performance_monthly"]
    assert performance["accepted_rows"] == 5
    assert performance["quarantine_reasons"]["invalid_month"] == 2


def test_quality_report_summarizes_files_and_months(ingested_project: Path) -> None:
    validation = _run_cli(ingested_project, "validate-data")
    assert validation.returncode == 0, validation.stderr
    result = _run_cli(ingested_project, "report-data-quality")
    assert result.returncode == 0, result.stderr

    output = ingested_project / "reports" / "local" / "data_quality"
    json_path = output / "data_quality.json"
    csv_path = output / "data_quality.csv"
    contents = json_path.read_bytes()
    report = json.loads(contents)
    assert report["csv_sha256"] == file_sha256(csv_path)
    assert report["origination_vintage"] == 2018
    origination = report["tables"]["origination"]
    assert origination["source_member"] == "sample_orig_2018.txt"
    assert origination["total"]["distinct_loans"] == 2
    assert origination["total"]["missingness"]["credit_score"] == {
        "null_rows": 0,
        "sentinel_rows": 1,
        "missing_rows": 1,
        "missing_rate": 0.5,
    }

    performance = report["tables"]["performance_monthly"]
    total = performance["total"]
    assert total["first_month"] == "2018-03"
    assert total["last_month"] == "2018-11"
    assert total["distinct_loans"] == 1
    assert total["missingness"]["delinquency_status"] == {
        "null_rows": 1,
        "sentinel_rows": 1,
        "missing_rows": 2,
        "missing_rate": 2 / 6,
    }
    codes = {
        entry["code"]: entry["rows"]
        for entry in total["code_counts"]["delinquency_status"]
    }
    assert codes == {"00": 2, "RA": 1, "XX": 1, "99": 1, None: 1}
    for metric in (
        "input_rows",
        "accepted_rows",
        "quarantined_rows",
        "exact_duplicates_removed",
    ):
        assert sum(part[metric] for part in performance["partitions"]) == total[metric]
    month = {part["month"]: part for part in performance["partitions"]}
    assert month["2018-03"]["quarantined_rows"] == 3
    assert month["2018-03"]["exact_duplicates_removed"] == 1
    assert month[None]["quarantine_reasons"] == {"invalid_month": 1}
    assert month[None]["missingness"]["delinquency_status"]["missing_rate"] is None

    with csv_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert {
        "table": "performance_monthly",
        "source_member": "sample_perf_2018.txt",
        "scope": "month",
        "month": "2018-03",
        "metric": "quarantined_rows",
        "field": "",
        "category": "",
        "value": "3",
    } in rows
    assert any(row["metric"] == "code_rows" and row["category"] == "00" for row in rows)
    rerun = _run_cli(ingested_project, "report-data-quality")
    assert rerun.returncode == 0, rerun.stderr
    assert rerun.stdout == result.stdout
    assert json_path.read_bytes() == contents


def test_quality_report_rejects_mismatched_runs(ingested_project: Path) -> None:
    validation = _run_cli(ingested_project, "validate-data")
    assert validation.returncode == 0, validation.stderr
    manifest_path = ingested_project / "data" / "validated" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["input_manifest_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    result = _run_cli(ingested_project, "report-data-quality")
    assert result.returncode == 1
    assert "manifests refer to different runs" in result.stderr
    assert not (ingested_project / "reports" / "local" / "data_quality").exists()
