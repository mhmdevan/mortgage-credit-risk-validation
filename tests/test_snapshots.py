import json
from datetime import date
from pathlib import Path
from zipfile import ZipFile

import duckdb
import pytest
import yaml

from credit_risk.cli import main
from credit_risk.data_quality import validate_freddie_mac_data
from credit_risk.freddie_mac import load_freddie_mac_schema
from credit_risk.ingestion import file_sha256, ingest_freddie_mac_archive
from credit_risk.snapshots import build_freddie_mac_snapshots


@pytest.fixture
def validated_project(tmp_path: Path) -> Path:
    schema = load_freddie_mac_schema()["tables"]
    origination_columns = [column["name"] for column in schema["origination"]]
    performance_columns = [column["name"] for column in schema["performance_monthly"]]

    def report(
        loan_id: str, month: str, status: str, code: str = "", effective_month: str = ""
    ) -> str:
        values = {
            "loan_id": loan_id,
            "reporting_month": month,
            "delinquency_status": status,
            "zero_balance_code": code,
            "zero_balance_month": effective_month,
        }
        return "|".join(values.get(name, "") for name in performance_columns)

    loan_ids = (
        "start",
        "plus_two",
        "outside",
        "no_history",
        "delinquent",
        "unknown",
        "missing",
        "reo",
        "early_exit",
        "same_exit",
        "late_exit",
        "future_exit",
        "conflict",
    )
    originations = []
    for loan_id in loan_ids:
        values = {"loan_id": loan_id, "first_payment_month": "201811"}
        originations.append(
            "|".join(values.get(name, "") for name in origination_columns)
        )

    reports = [
        report("start", "201810", "00"),
        report("start", "201811", "00"),
        report("start", "201812", "03"),
        report("plus_two", "201901", "00"),
        report("outside", "201810", "00"),
        report("outside", "201902", "00"),
        report("delinquent", "201811", "01"),
        report("delinquent", "201812", "00"),
        report("unknown", "201811", "XX"),
        report("unknown", "201812", "00"),
        report("missing", "201811", ""),
        report("reo", "201811", "RA"),
        report("early_exit", "201810", "00", "01"),
        report("early_exit", "201811", "00"),
        report("same_exit", "201811", "00", effective_month="201811"),
        report("late_exit", "201811", "00"),
        report("late_exit", "201812", "00", "01", "201811"),
        report("future_exit", "201811", "00", "01", "201812"),
        report("conflict", "201811", "00"),
        report("conflict", "201811", "01"),
        report("conflict", "201812", "00"),
    ]
    config = Path(__file__).resolve().parents[1] / "source.yaml"
    contract = yaml.safe_load(config.read_text(encoding="utf-8"))
    contract["pilot"]["expected_origination_rows"] = len(originations)
    config_path = tmp_path / "source.yaml"
    config_path.write_text(yaml.safe_dump(contract), encoding="utf-8")
    archive_path = tmp_path / "sample_2018.zip"
    with ZipFile(archive_path, "w") as archive:
        archive.writestr("sample_orig_2018.txt", "\n".join(originations) + "\n")
        archive.writestr("sample_perf_2018.txt", "\n".join(reports) + "\n")

    processed = tmp_path / "data" / "processed"
    ingest_freddie_mac_archive(archive_path, processed, config_path)
    validate_freddie_mac_data(processed, tmp_path / "data" / "validated")
    return tmp_path


def test_snapshot_cli_selects_first_observed_report_and_accounts_for_every_loan(
    validated_project: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(validated_project)
    assert main(["build-snapshots"]) == 0
    output = Path("data/snapshots")
    assert json.loads(capsys.readouterr().out) == {
        "manifest": str(output / "manifest.json"),
        "input_loans": 13,
        "eligible_loans": 4,
        "excluded_loans": 9,
        "exclusion_reasons": {
            "no_report_in_window": 2,
            "not_current": 2,
            "quarantined_first_report": 1,
            "terminated_by_snapshot": 2,
            "unknown_delinquency": 2,
        },
    }
    with duckdb.connect() as connection:
        snapshots = connection.read_parquet(str(output / "snapshots.parquet"))
        assert snapshots.columns == ["loan_id", "as_of_month", "first_payment_month"]
        assert snapshots.order("loan_id").fetchall() == [
            ("future_exit", date(2018, 11, 1), date(2018, 11, 1)),
            ("late_exit", date(2018, 11, 1), date(2018, 11, 1)),
            ("plus_two", date(2019, 1, 1), date(2018, 11, 1)),
            ("start", date(2018, 11, 1), date(2018, 11, 1)),
        ]
        audit = connection.execute(
            """
            SELECT loan_id, strftime(candidate_month, '%Y%m'), candidate_status,
                   strftime(termination_known_month, '%Y%m'), exclusion_reason
            FROM read_parquet(?)
            ORDER BY loan_id
            """,
            [str(output / "eligibility.parquet")],
        ).fetchall()
    assert audit == [
        ("conflict", "201811", None, None, "quarantined_first_report"),
        ("delinquent", "201811", "01", None, "not_current"),
        ("early_exit", "201811", "00", "201810", "terminated_by_snapshot"),
        ("future_exit", "201811", "00", None, None),
        ("late_exit", "201811", "00", None, None),
        ("missing", "201811", None, None, "unknown_delinquency"),
        ("no_history", None, None, None, "no_report_in_window"),
        ("outside", None, None, None, "no_report_in_window"),
        ("plus_two", "201901", "00", None, None),
        ("reo", "201811", "RA", None, "not_current"),
        ("same_exit", "201811", "00", "201811", "terminated_by_snapshot"),
        ("start", "201811", "00", None, None),
        ("unknown", "201811", "XX", None, "unknown_delinquency"),
    ]


def test_snapshot_bundle_reuses_verified_output_and_rejects_modified_file(
    validated_project: Path,
) -> None:
    source = validated_project / "data" / "validated"
    output = validated_project / "data" / "snapshots"
    manifest = build_freddie_mac_snapshots(source, output)
    assert manifest["validation_manifest_sha256"] == file_sha256(
        source / "manifest.json"
    )
    assert manifest == build_freddie_mac_snapshots(source, output)
    assert manifest["files"] == {
        name: file_sha256(output / name)
        for name in ("eligibility.parquet", "snapshots.parquet")
    }

    (output / "snapshots.parquet").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Cannot reuse"):
        build_freddie_mac_snapshots(source, output)


def test_snapshot_build_requires_verified_validation_bundle(
    validated_project: Path,
) -> None:
    source = validated_project / "data" / "validated"
    output = validated_project / "data" / "snapshots"
    (source / "quarantine" / "performance_monthly.parquet").unlink()
    with pytest.raises(ValueError, match="Validation output is incomplete"):
        build_freddie_mac_snapshots(source, output)
    assert not output.exists()
