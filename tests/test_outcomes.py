import csv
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
from credit_risk.outcomes import build_freddie_mac_outcomes
from credit_risk.snapshots import build_freddie_mac_snapshots


def _month(offset: int) -> str:
    year, month = divmod(2018 * 12 + 10 + offset, 12)
    return f"{year:04d}{month + 1:02d}"


@pytest.fixture(scope="module")
def cohort_project(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("outcome-cohort")
    schema = load_freddie_mac_schema()["tables"]

    def row(table: str, **fields: str) -> str:
        return "|".join(fields.get(column["name"], "") for column in schema[table])

    def report(
        offset: int, status: str, code: str = "", effective_offset: int | None = None
    ) -> dict[str, str]:
        return {
            "reporting_month": _month(offset),
            "delinquency_status": status,
            "zero_balance_code": code,
            "zero_balance_month": _month(effective_offset)
            if effective_offset is not None
            else "",
            "current_interest_rate": "9.875" if offset > 0 else "4.25",
            "actual_loss": "995.00" if offset > 0 else "",
        }

    through_month_11 = [report(offset, "02") for offset in range(1, 12)]
    through_month_12 = [*through_month_11, report(12, "00")]
    after_month_1 = [report(offset, "00") for offset in range(2, 13)]
    histories = {
        "event_first": [report(1, "04"), report(2, "XX")],
        "event_last": [*through_month_11, report(12, "99")],
        "event_out": [*through_month_12, report(13, "03")],
        "early_payoff": [report(1, "00", "01")],
        "payoff_xx": [report(1, "00"), report(2, "XX", "01", 2)],
        "payoff_gap": [report(2, "00", "01", 2)],
        "sale": [report(1, "00"), report(2, "01", "15", 2), report(3, "05")],
        "sale_last": [*through_month_11, report(12, "01", "15", 12)],
        "event_exit": [report(1, "00"), report(2, "03", "03", 2)],
        "exit_backdate": [report(1, "00"), report(2, "03"), report(3, "00", "01", 1)],
        "pre_exit": [report(1, "03", "01", 0)],
        "late_exit": [*through_month_12, report(13, "00", "01", 1)],
        "gap_event": [report(2, "XX"), report(3, "03"), report(5, "04")],
        "conflict": [report(1, "03"), report(1, "00"), *after_month_1],
        "exit_tie": [report(1, "00", "01", 1), report(2, "00", "02", 1)],
        "date_only": [report(1, "00", effective_offset=1)],
        "reo": [report(1, "RA"), *after_month_1],
        "no_followup": [],
    }
    originations = [
        row(
            "origination",
            loan_id=loan_id,
            first_payment_month=_month(0),
            maturity_month=_month(360),
            credit_score="9999" if loan_id == "event_first" else "720",
            original_dti="999" if loan_id == "event_first" else "38",
            original_ltv="80",
            original_interest_rate="4.25",
            mortgage_insurance_pct="0",
            occupancy_status="9" if loan_id == "event_first" else "P",
        )
        for loan_id in histories
    ]
    monthly = [
        row("performance_monthly", loan_id=loan_id, **fields)
        for loan_id, history in histories.items()
        for fields in [report(0, "00"), *history]
    ]

    source = Path(__file__).resolve().parents[1] / "source.yaml"
    contract = yaml.safe_load(source.read_text(encoding="utf-8"))
    contract["pilot"]["expected_origination_rows"] = len(originations)
    config = root / "source.yaml"
    config.write_text(yaml.safe_dump(contract), encoding="utf-8")
    archive_path = root / "sample_2018.zip"
    with ZipFile(archive_path, "w") as archive:
        archive.writestr("sample_orig_2018.txt", "\n".join(originations) + "\n")
        archive.writestr("sample_perf_2018.txt", "\n".join(monthly) + "\n")
    data = root / "data"
    ingest_freddie_mac_archive(archive_path, data / "processed", config)
    validation = validate_freddie_mac_data(data / "processed", data / "validated")
    assert validation["tables"]["performance_monthly"]["quarantine_reasons"] == {
        "conflicting_key": 2
    }
    snapshots = build_freddie_mac_snapshots(data / "validated", data / "snapshots")
    assert snapshots["eligible_loans"] == len(histories)
    return root


def test_outcome_cli_uses_calendar_months_and_preserves_known_events(
    cohort_project: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(cohort_project)
    output = Path("data/outcomes")
    assert main(["build-outcomes"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["input_snapshots"] == 18
    assert summary["mature_snapshots"] == 18
    assert summary["performance_cutoff_month"] == "2019-12-01"
    assert summary["label_counts"] == {"positive": 4, "negative": 5, "unknown": 9}
    assert summary["events_in_termination_month"] == 1
    assert summary["reo_snapshots"] == 1

    with duckdb.connect() as connection:
        outcomes = connection.read_parquet(str(output / "outcomes.parquet"))
        decisions = (
            outcomes.project("loan_id, label, outcome_reason")
            .order("loan_id")
            .fetchall()
        )
        assert decisions == [
            ("conflict", None, "missing_month"),
            ("date_only", None, "unconfirmed_termination"),
            ("early_payoff", 0, "voluntary_payoff"),
            ("event_exit", 1, "observed_90_plus"),
            ("event_first", 1, "observed_90_plus"),
            ("event_last", 1, "observed_90_plus"),
            ("event_out", 0, "complete_followup"),
            ("exit_backdate", 0, "voluntary_payoff"),
            ("exit_tie", None, "unconfirmed_termination"),
            ("gap_event", 1, "observed_90_plus"),
            ("late_exit", 0, "complete_followup"),
            ("no_followup", None, "missing_month"),
            ("payoff_gap", None, "missing_month"),
            ("payoff_xx", None, "unknown_delinquency"),
            ("pre_exit", None, "termination_at_or_before_snapshot"),
            ("reo", None, "reo_status"),
            ("sale", None, "other_termination"),
            ("sale_last", 0, "complete_followup"),
        ]
        event_details = outcomes.filter("label = 1").project(
            "loan_id, event_month, event_in_termination_month"
        )
        assert event_details.order("loan_id").fetchall() == [
            ("event_exit", date(2019, 1, 1), True),
            ("event_first", date(2018, 12, 1), False),
            ("event_last", date(2019, 11, 1), False),
            ("gap_event", date(2019, 2, 1), False),
        ]
        assert outcomes.filter("loan_id = 'payoff_gap'").project(
            "at_risk_months, followup_months, known_status_months"
        ).fetchone() == (2, 1, 1)
        assert outcomes.filter("loan_id = 'payoff_xx'").project(
            "at_risk_months, followup_months, known_status_months"
        ).fetchone() == (2, 2, 1)
        assert outcomes.filter("loan_id = 'reo'").project("reo_month").fetchone() == (
            date(2018, 12, 1),
        )

    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    monthly = manifest["monthly_coverage"][0]
    assert monthly["as_of_month"] == "2018-11"
    assert monthly["horizon_mature"]
    assert monthly["label_counts"] == summary["label_counts"]
    assert sum(monthly["unknown_reasons"].values()) == 9
    assert manifest["files"]["outcomes.parquet"] == file_sha256(
        output / "outcomes.parquet"
    )


def test_cutoff_keeps_resolved_labels_and_marks_immature_horizons(
    cohort_project: Path, tmp_path: Path
) -> None:
    data = cohort_project / "data"
    output = tmp_path / "outcomes"
    params = (data / "validated", data / "snapshots", output)
    manifest = build_freddie_mac_outcomes(
        *params, performance_cutoff=date(2018, 12, 31)
    )
    assert manifest["performance_cutoff_month"] == "2018-12-01"
    assert manifest["cutoff_source"] == "provided"
    assert manifest["mature_snapshots"] == 0
    assert manifest["label_counts"] == {"positive": 1, "negative": 2, "unknown": 15}
    with duckdb.connect() as connection:
        assert connection.read_parquet(str(output / "outcomes.parquet")).filter(
            "loan_id IN ('event_first', 'event_last', 'early_payoff')"
        ).project("loan_id, label, outcome_reason, horizon_mature").order(
            "loan_id"
        ).fetchall() == [
            ("early_payoff", 0, "voluntary_payoff", False),
            ("event_first", 1, "observed_90_plus", False),
            ("event_last", None, "immature_horizon", False),
        ]

    assert (
        build_freddie_mac_outcomes(*params, performance_cutoff=date(2018, 12, 31))
        == manifest
    )
    with pytest.raises(ValueError, match="Cannot reuse"):
        build_freddie_mac_outcomes(*params, performance_cutoff=date(2019, 1, 31))
    (output / "outcomes.parquet").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Cannot reuse"):
        build_freddie_mac_outcomes(*params, performance_cutoff=date(2018, 12, 31))


def test_outcomes_reject_snapshots_from_a_different_validation_run(
    cohort_project: Path, tmp_path: Path
) -> None:
    data = cohort_project / "data"
    snapshots = tmp_path / "snapshots"
    snapshots.mkdir()
    for path in (data / "snapshots").iterdir():
        (snapshots / path.name).write_bytes(path.read_bytes())
    manifest_path = snapshots / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["validation_manifest_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    output = tmp_path / "outcomes"
    with pytest.raises(ValueError, match="refer to different runs"):
        build_freddie_mac_outcomes(data / "validated", snapshots, output)
    assert not output.exists()


def test_outcome_audit_exports_blind_cases_and_compares_manual_review(
    cohort_project: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = cohort_project / "data"
    outcomes = data / "outcomes"
    build_freddie_mac_outcomes(data / "validated", data / "snapshots", outcomes)
    output = tmp_path / "audit"
    command = [
        "audit-outcomes",
        "--input-dir",
        str(data / "validated"),
        "--outcomes-dir",
        str(outcomes),
        "--output-dir",
        str(output),
    ]
    assert main(command) == 0
    prepared = json.loads(capsys.readouterr().out)
    assert prepared["sample_labels"] == {"positive": 4, "negative": 5, "unknown": 9}
    assert prepared["ra_labels"] == {"positive": 5, "negative": 5, "unknown": 8}
    assert prepared["labels_changed"] == 1
    assert prepared["earlier_event_months"] == 0
    assert main(command) == 0
    assert json.loads(capsys.readouterr().out) == prepared

    def rows(name: str) -> list[dict[str, str]]:
        with (output / name).open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    cases = rows("review_template.csv")
    key = {row["case_id"]: row for row in rows("review_key.csv")}
    assert all(not case["reviewed_label"] and "loan_id" not in case for case in cases)
    assert {row["record_state"] for row in rows("monthly_paths.csv")} == {
        "accepted",
        "missing",
        "quarantined",
    }
    assert all(
        row["reporting_month"] <= "2019-11-01" for row in rows("monthly_paths.csv")
    )
    changes = [
        row
        for row in rows("outcome_sensitivity.csv")
        if row["cohort"] == "all" and row["primary_label"] != row["ra_label"]
    ]
    assert [
        (row["primary_label"], row["ra_label"], row["loans"]) for row in changes
    ] == [("unknown", "1", "1")]

    correct, incorrect = cases[:2]
    correct["reviewed_label"] = key[correct["case_id"]]["expected_label"]
    correct["reviewed_event_month"] = key[correct["case_id"]]["expected_event_month"]
    incorrect["reviewed_label"] = (
        "0" if key[incorrect["case_id"]]["expected_label"] == "unknown" else "unknown"
    )
    reviewed = output / "reviewed.csv"
    with reviewed.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(cases[0]))
        writer.writeheader()
        writer.writerows(cases)
    assert main([*command, "--reviewed-csv", str(reviewed)]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "selected_cases": 18,
        "reviewed_cases": 2,
        "pending_cases": 16,
        "agreements": 1,
        "disagreements": 1,
        "disagreeing_case_ids": [incorrect["case_id"]],
    }


def test_split_cli_reads_cutoff_from_outcome_bundle(
    cohort_project: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = cohort_project / "data"
    outcomes = tmp_path / "outcomes"
    build_freddie_mac_outcomes(data / "validated", data / "snapshots", outcomes)
    output = tmp_path / "splits"
    arguments = [
        "split",
        "--snapshots",
        str(data / "snapshots" / "snapshots.parquet"),
        "--outcomes",
        str(outcomes / "outcomes.parquet"),
    ]

    assert main([*arguments, "--output-dir", str(output)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["performance_cutoff"] == "2019-12"
    assert summary["split_counts"]["train"] == {"assigned_rows": 18, "mature_rows": 18}
    assert summary["split_counts"]["oot"] == {"assigned_rows": 0, "mature_rows": 0}
    with duckdb.connect() as connection:
        assert connection.read_parquet(str(output / "development.parquet")).count(
            "*"
        ).fetchone() == (9,)

    with pytest.raises(SystemExit) as error:
        main(
            [
                *arguments,
                "--performance-cutoff",
                "2019-10",
                "--output-dir",
                str(tmp_path / "bad-cutoff"),
            ]
        )
    assert error.value.code == 1
    assert "Outcome horizon_mature disagrees" in capsys.readouterr().err
    assert not (tmp_path / "bad-cutoff").exists()


def test_feature_cli_keeps_only_allowlisted_origination_predictors(
    cohort_project: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = cohort_project / "data"
    outcomes = tmp_path / "outcomes"
    split_dir = tmp_path / "splits"
    features = tmp_path / "features"
    build_freddie_mac_outcomes(data / "validated", data / "snapshots", outcomes)
    assert (
        main(
            [
                "split",
                "--snapshots",
                str(data / "snapshots" / "snapshots.parquet"),
                "--outcomes",
                str(outcomes / "outcomes.parquet"),
                "--output-dir",
                str(split_dir),
            ]
        )
        == 0
    )
    capsys.readouterr()
    args = [
        "build-features",
        "--validated-dir",
        str(data / "validated"),
        "--snapshots-dir",
        str(data / "snapshots"),
        "--split-dir",
        str(split_dir),
    ]
    assert main([*args, "--output-dir", str(features)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["rows"] == 9
    assert summary["split"] == "train"

    with duckdb.connect() as connection:
        x = connection.read_parquet(str(features / "predictors.parquet"))
        y = connection.read_parquet(str(features / "targets.parquet"))
        assert x.columns == [
            "credit_score",
            "original_dti",
            "original_ltv",
            "original_upb",
            "original_interest_rate",
            "original_loan_term",
            "mortgage_insurance_pct",
            "number_of_units",
            "occupancy_status",
            "property_type",
            "loan_purpose",
        ]
        assert y.columns == ["loan_id", "as_of_month", "label"]
        assert y.count("*").fetchone() == x.count("*").fetchone() == (9,)

        targets = y.project("loan_id, label").fetchall()
        assert targets == sorted(targets)
        assert targets[2] == ("event_first", 1)
        assert x.project(
            "credit_score, original_dti, occupancy_status, "
            "mortgage_insurance_pct, original_interest_rate"
        ).fetchall()[2] == (None, None, None, 0.0, 4.25)
        assert x.project("original_interest_rate").distinct().fetchall() == [(4.25,)]

        origin = connection.read_parquet(
            str(data / "validated" / "origination.parquet")
        )
        performance = connection.read_parquet(
            str(data / "validated" / "performance_monthly.parquet")
        )
        assert (
            origin.filter("maturity_month > first_payment_month")
            .count("*")
            .fetchone()[0]
            > 0
        )
        assert (
            performance.filter(
                "reporting_month > DATE '2018-11-01' AND actual_loss > 0"
            )
            .count("*")
            .fetchone()[0]
            > 0
        )
        assert (
            "event_month"
            in connection.read_parquet(str(outcomes / "outcomes.parquet")).columns
        )

    manifest = json.loads((features / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["feature_profile"]["credit_score"] == {
        "null_rows": 1,
        "distinct_non_null": 1,
    }
    assert manifest["files"]["predictors.parquet"] == file_sha256(
        features / "predictors.parquet"
    )

    with pytest.raises(SystemExit) as error:
        main([*args, "--split", "oot", "--output-dir", str(tmp_path / "oot")])
    assert error.value.code == 2
    assert not (tmp_path / "oot").exists()

    split_manifest_path = split_dir / "manifest.json"
    split_manifest = json.loads(split_manifest_path.read_text(encoding="utf-8"))
    split_manifest["snapshots_sha256"] = "0" * 64
    split_manifest_path.write_text(json.dumps(split_manifest), encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        main([*args, "--output-dir", str(tmp_path / "different-run")])
    assert error.value.code == 1
    assert "must share one run" in capsys.readouterr().err
    assert not (tmp_path / "different-run").exists()
