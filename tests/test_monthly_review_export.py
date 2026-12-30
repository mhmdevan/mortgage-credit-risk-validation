import csv
import json
from datetime import date
from pathlib import Path

import duckdb
import pytest
from test_monthly_review import prepared_project as prepared_project

from credit_risk.ingestion import file_sha256
from credit_risk.monthly_review import score_monthly
from credit_risk.monthly_review_export import _spreadsheet_id, export_review_queue, main


def test_export_cli_preserves_the_score_and_rank_of_the_selected_loan(
    prepared_project, capsys
):
    prepared, freeze, _ = prepared_project
    month = date(2024, 12, 1)
    source = Path("reports/local/monthly_review/2024-12")
    scored = score_monthly(prepared, freeze, month, source)

    assert main(["--month", "2024-12"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["scored_rows"] == 21
    assert result["exported_rows"] == 1
    assert result["model_version"] == scored["model_version"]
    queue_path = Path(result["queue"])
    with queue_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == [
            "loan_id",
            "as_of_month",
            "review_rank",
            "event_probability_12m",
            "model_version",
        ]
        (row,) = list(reader)
    with duckdb.connect() as connection:
        expected = connection.execute(
            """
            SELECT loan_id, review_rank, event_probability_12m
            FROM read_parquet(?) WHERE selected_for_review
            """,
            [scored["scores"]],
        ).fetchone()
    assert row["loan_id"] == expected[0]
    assert row["as_of_month"] == "2024-12-01"
    assert int(row["review_rank"]) == expected[1] == 1
    assert float(row["event_probability_12m"]) == expected[2]
    assert row["model_version"] == scored["model_version"]

    stored = json.loads(Path(result["manifest"]).read_bytes())
    assert stored["source_manifest_sha256"] == file_sha256(source / "manifest.json")
    assert stored["source_scores_sha256"] == file_sha256(Path(scored["scores"]))
    assert stored["files"][queue_path.name] == file_sha256(queue_path)
    assert main(["--month", "2024-12"]) == 0
    assert json.loads(capsys.readouterr().out) == result


def test_export_writes_a_header_when_the_month_has_no_review_slots(prepared_project):
    prepared, freeze, _ = prepared_project
    month = date(2024, 11, 1)
    source = Path("scored")
    score_monthly(prepared, freeze, month, source)
    report = export_review_queue(source, month, Path("queue"))
    assert report["scored_rows"] == 19
    assert report["exported_rows"] == 0
    with Path(report["queue"]).open(encoding="utf-8-sig", newline="") as stream:
        (header,) = list(csv.reader(stream))
    assert header[:3] == ["loan_id", "as_of_month", "review_rank"]


def test_export_rejects_a_selection_that_does_not_match_the_ranking(prepared_project):
    prepared, freeze, _ = prepared_project
    month = date(2024, 12, 1)
    source = Path("scored")
    scored = score_monthly(prepared, freeze, month, source)
    input_path = Path(scored["scores"])
    modified = source / "modified.parquet"
    with duckdb.connect() as connection:
        connection.sql(
            "SELECT * REPLACE (review_rank = 2 AS selected_for_review) FROM read_parquet(?)",
            params=[str(input_path)],
        ).write_parquet(str(modified))
    modified.replace(input_path)
    manifest_path = source / "manifest.json"
    saved = json.loads(manifest_path.read_bytes())
    saved["files"][input_path.name] = file_sha256(input_path)
    manifest_path.write_text(json.dumps(saved), encoding="utf-8")

    out = Path("queue")
    with pytest.raises(ValueError, match="selection differ"):
        export_review_queue(source, month, out)
    assert not out.exists()


def test_spreadsheet_identifier_retains_text_representation():
    assert _spreadsheet_id("F24000001234") == "F24000001234"
    assert _spreadsheet_id("000120") == "'000120"
    assert _spreadsheet_id(" +reference") == "' +reference"
