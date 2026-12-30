import csv
import json
from datetime import date
from pathlib import Path

import pytest
from test_monthly_review import prepared_project as prepared_project

from credit_risk import monthly_review
from credit_risk.ingestion import file_sha256
from credit_risk.monthly_replay import main, replay_monthly


def test_replay_reuses_verified_queue_and_sums_monthly_capacities(
    prepared_project, capsys, monkeypatch
):
    prepared, freeze, _ = prepared_project
    output = Path("reports/local/monthly_review")
    december = monthly_review.score_monthly(
        prepared, freeze, date(2024, 12, 1), output / "2024-12"
    )
    december_scores = Path(december["scores"])
    december_checksum = file_sha256(december_scores)

    observed_predictions = []
    predict = monthly_review._predict

    def observe_prediction(directory, matrix):
        observed_predictions.append(len(matrix))
        return predict(directory, matrix)

    monkeypatch.setattr(monthly_review, "_predict", observe_prediction)
    assert main([]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["months_completed"] == 2
    assert result["first_month"] == "2024-11"
    assert result["last_month"] == "2024-12"
    assert result["rows"] == 40
    assert result["review_slots"] == 1
    assert observed_predictions == [19]
    manifest_path = Path(result["manifest"])
    manifest = json.loads(manifest_path.read_bytes())
    assert manifest["monthly_series"][1]["monthly_manifest_sha256"] == file_sha256(
        Path(december["manifest"])
    )

    summary = Path(result["summary"])
    with summary.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        assert "loan_id" not in reader.fieldnames
        november_row, december_row = list(reader)
    assert [november_row["review_slots"], december_row["review_slots"]] == ["0", "1"]
    assert november_row["review_cutoff_probability_12m"] == ""
    assert november_row["mean_selected_event_probability_12m"] == ""
    assert 0 < float(december_row["review_cutoff_probability_12m"]) <= 1
    assert main([]) == 0
    assert json.loads(capsys.readouterr().out) == result
    assert observed_predictions == [19]
    assert file_sha256(december_scores) == december_checksum
    assert file_sha256(summary) == manifest["files"][summary.name]

    summary.write_text("damaged summary", encoding="utf-8")
    with pytest.raises(ValueError, match="saved checksum"):
        replay_monthly(prepared, freeze, output)
    assert summary.read_text(encoding="utf-8") == "damaged summary"


def test_replay_can_resume_after_a_month_fails(prepared_project):
    prepared, freeze, _ = prepared_project
    output = Path("reports/local/monthly_review")
    blocked = output / "2024-12"
    blocked.mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        replay_monthly(prepared, freeze, output)
    assert not (output / "replay").exists()
    november_scores = output / "2024-11" / "monthly_scores.parquet"
    checksum = file_sha256(november_scores)

    blocked.rmdir()
    result = replay_monthly(prepared, freeze, output)
    assert result["months_completed"] == 2
    assert Path(result["summary"]).is_file()
    assert file_sha256(november_scores) == checksum
