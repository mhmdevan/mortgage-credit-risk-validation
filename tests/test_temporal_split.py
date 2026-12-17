import csv
import json
from datetime import date
from pathlib import Path

import duckdb
import pytest
import yaml

from credit_risk.cli import main
from credit_risk.temporal_split import build_temporal_split, read_development_split

FIXTURES = Path(__file__).parent / "fixtures"
SNAPSHOTS = FIXTURES / "split_snapshots.csv"
OUTCOMES = FIXTURES / "split_outcomes.csv"
PROTOCOL = FIXTURES.parents[1] / "config" / "experiment_protocol.yaml"


def test_split_cli_builds_reproducible_assignments_without_oot_labels(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "splits"
    assert (
        main(
            [
                "split",
                "--snapshots",
                str(SNAPSHOTS),
                "--outcomes",
                str(OUTCOMES),
                "--protocol",
                str(PROTOCOL),
                "--performance-cutoff",
                "2025-12",
                "--output-dir",
                str(output),
            ]
        )
        == 0
    )
    summary = json.loads(capsys.readouterr().out)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert summary["assignment_sha256"] == manifest["assignment_sha256"]
    assert summary["performance_cutoff"] == "2025-12"
    assert summary["outside_windows_rows"] == 1
    assert summary["split_counts"] == {
        "train": {"assigned_rows": 2, "mature_rows": 2},
        "tune": {"assigned_rows": 3, "mature_rows": 3},
        "calibration": {"assigned_rows": 2, "mature_rows": 2},
        "oot": {"assigned_rows": 2, "mature_rows": 2},
    }

    with duckdb.connect() as connection:
        assignments = connection.read_parquet(str(output / "splits.parquet"))
        assert "label" not in assignments.columns
        assert assignments.project("loan_id, split").order("loan_id").fetchall() == [
            ("0001", "train"),
            ("0002", "train"),
            ("0004", "tune"),
            ("0005", "tune"),
            ("0006", "calibration"),
            ("0007", "calibration"),
            ("0008", "oot"),
            ("0009", "oot"),
            ("0010", "tune"),
        ]
        assert (
            assignments.filter("loan_id = '0007'")
            .project("outcome_end_month, label_available_month")
            .fetchone()
        ) == (date(2023, 11, 1), date(2023, 12, 1))
        development = connection.read_parquet(str(output / "development.parquet"))
        assert development.columns == ["loan_id", "as_of_month", "split", "label"]
        assert development.count("*").fetchone() == (6,)
        assert read_development_split(connection, output, "tune").project(
            "loan_id, label"
        ).order("loan_id").fetchall() == [("0004", 1), ("0005", 0)]
        with pytest.raises(ValueError, match="Development split must be"):
            read_development_split(connection, output, "oot")

    with (output / "cohort_coverage.csv").open(newline="", encoding="utf-8") as stream:
        coverage = list(csv.DictReader(stream))
    assert {row["unknown_outcomes"] for row in coverage if row["split"] == "oot"} == {
        ""
    }
    assert {row["known_outcomes"] for row in coverage if row["split"] == "oot"} == {""}
    assert next(row for row in coverage if row["as_of_month"] == "2020-01-01") == {
        "split": "tune",
        "as_of_month": "2020-01-01",
        "assigned_rows": "2",
        "mature_rows": "2",
        "known_outcomes": "1",
        "unknown_outcomes": "1",
    }

    reversed_snapshots = tmp_path / "reversed.csv"
    header, *rows = SNAPSHOTS.read_text(encoding="utf-8").splitlines()
    reversed_snapshots.write_text(
        "\n".join([header, *reversed(rows)]) + "\n", encoding="utf-8"
    )
    reordered = build_temporal_split(
        reversed_snapshots, OUTCOMES, PROTOCOL, "2025-12", tmp_path / "reordered"
    )
    assert reordered["assignment_sha256"] == manifest["assignment_sha256"]
    assert reordered["snapshots_sha256"] != manifest["snapshots_sha256"]


def test_cutoff_blocks_known_labels_from_immature_cohorts(tmp_path: Path) -> None:
    output = tmp_path / "splits"
    manifest = build_temporal_split(SNAPSHOTS, OUTCOMES, PROTOCOL, "2021-01", output)
    assert manifest["split_counts"]["tune"] == {"assigned_rows": 3, "mature_rows": 2}
    assert manifest["split_counts"]["oot"]["mature_rows"] == 0
    with duckdb.connect() as connection:
        assert read_development_split(connection, output, "tune").project(
            "loan_id, label"
        ).fetchall() == [("0004", 1)]


@pytest.mark.parametrize(
    ("replacement", "message"),
    [
        ("0001,2024-12-01,0", "at most one row per loan ID"),
        ("0009,2024-12-02,0", "invalid loan ID or month"),
        ("0009,2024-11-01,0", "matching loan and month keys"),
        ("0009,2024-12-01,2", "Outcome labels must be"),
    ],
)
def test_invalid_outcomes_do_not_publish_a_bundle(
    tmp_path: Path, replacement: str, message: str
) -> None:
    outcomes = tmp_path / "outcomes.csv"
    outcomes.write_text(
        OUTCOMES.read_text(encoding="utf-8").replace("0009,2024-12-01,0", replacement),
        encoding="utf-8",
    )
    output = tmp_path / "splits"
    with pytest.raises(ValueError, match=message):
        build_temporal_split(SNAPSHOTS, outcomes, PROTOCOL, "2025-12", output)
    assert not output.exists()


@pytest.mark.parametrize("tune_start", ["2018-11", "2019-12"])
def test_split_requires_prior_labels_before_next_window(
    tmp_path: Path, tune_start: str
) -> None:
    config = yaml.safe_load(PROTOCOL.read_text(encoding="utf-8"))
    config["splits"]["windows"]["tune"]["start"] = tune_start
    protocol = tmp_path / "protocol.yaml"
    protocol.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="train labels are not available before tune"):
        build_temporal_split(SNAPSHOTS, OUTCOMES, protocol, "2025-12", tmp_path / "out")
