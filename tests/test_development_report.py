import csv
import json
from pathlib import Path

import duckdb
import pytest

from credit_risk.cli import main
from credit_risk.ingestion import file_sha256
from credit_risk.temporal_split import build_temporal_split, read_development_split

PROTOCOL = Path(__file__).resolve().parents[1] / "config" / "experiment_protocol.yaml"


def test_development_report_keeps_oot_sealed_and_uses_monthly_capacity(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cohorts = (
        [(f"train_a_{i}", "2018-10-01", int(i == 0)) for i in range(19)]
        + [(f"train_b_{i}", "2018-11-01", 0) for i in range(19)]
        + [(f"tune_{i}", "2020-01-01", 0) for i in range(8)]
        + [
            ("unknown", "2018-11-01", "unknown"),
            ("oot", "2024-01-01", 1),
            ("outside", "2018-12-01", 1),
        ]
    )
    snapshots = tmp_path / "snapshots.csv"
    snapshots.write_text(
        "loan_id,as_of_month\n"
        + "".join(f"{loan},{month}\n" for loan, month, _ in cohorts),
        encoding="utf-8",
    )
    outcomes = tmp_path / "outcomes.csv"
    outcomes.write_text(
        "loan_id,as_of_month,label\n"
        + "".join(f"{loan},{month},{label}\n" for loan, month, label in cohorts),
        encoding="utf-8",
    )
    splits = tmp_path / "splits"
    build_temporal_split(snapshots, outcomes, PROTOCOL, "2025-12", splits)

    features = tmp_path / "features"
    features.mkdir()
    with duckdb.connect() as connection:
        read_development_split(connection, splits, "train").project(
            "loan_id, as_of_month, label"
        ).write_parquet(str(features / "targets.parquet"))
        connection.sql(
            """
            SELECT CASE WHEN i = 0 THEN NULL ELSE 700.0::DOUBLE END AS credit_score,
                   CASE WHEN i < 10 THEN 'P' ELSE 'I' END AS occupancy_status
            FROM range(38) AS rows(i)
            """
        ).write_parquet(str(features / "predictors.parquet"))
    (features / "manifest.json").write_text(
        json.dumps(
            {
                "manifest_version": 1,
                "split": "train",
                "rows": 38,
                "features": ["credit_score", "occupancy_status"],
                "split_manifest_sha256": file_sha256(splits / "manifest.json"),
                "files": {
                    name: file_sha256(features / name)
                    for name in ("predictors.parquet", "targets.parquet")
                },
            }
        ),
        encoding="utf-8",
    )

    output = tmp_path / "report"
    command = [
        "report-development",
        "--split-dir",
        str(splits),
        "--features-dir",
        str(features),
        "--protocol",
        str(PROTOCOL),
        "--output-dir",
        str(output),
    ]
    assert main(command) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["outside_windows_rows"] == 1
    assert summary["feature_rows"] == 38
    assert summary["feature_count"] == 2
    assert set(summary["splits"]) == {"train", "tune", "calibration"}
    train = summary["splits"]["train"]
    assert train["positives"] == 1
    assert train["known_outcomes"] == 38
    assert train["unknown_outcomes"] == 1
    assert train["review_slots"] == 0
    assert summary["splits"]["tune"]["positives"] == 0
    assert summary["splits"]["tune"]["known_outcomes"] == 8
    assert summary["splits"]["calibration"]["prevalence_pct"] is None

    with (output / "monthly_development.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        months = list(csv.DictReader(stream))
    assert {row["split"] for row in months} == {"train", "tune"}
    assert all("loan_id" not in row for row in months)
    with (output / "feature_summary.csv").open(newline="", encoding="utf-8") as stream:
        numeric, categorical = list(csv.DictReader(stream))
    assert numeric["feature"] == "credit_score"
    assert numeric["missing_rows"] == "1"
    assert numeric["median"] == "700.0"
    assert categorical["distinct_non_null"] == "2"

    (features / "predictors.parquet").write_bytes(b"corrupt")
    second = tmp_path / "invalid-report"
    with pytest.raises(SystemExit) as invalid:
        main([*command[:-1], str(second)])
    assert invalid.value.code == 1
    assert "does not match its manifest" in capsys.readouterr().err
    assert not second.exists()
