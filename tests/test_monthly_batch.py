import csv
import json
from datetime import date
from pathlib import Path

import pytest
from test_monthly_review import prepared_project as prepared_project

from credit_risk.ingestion import file_sha256
from credit_risk.monthly_batch import main, run_monthly_batch


def test_monthly_batch_cli_links_scores_and_selected_queue(prepared_project, capsys):
    assert main(["--month", "2024-12"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["as_of_month"] == "2024-12"
    assert result["scored_rows"] == 21
    assert result["review_slots"] == result["exported_rows"] == 1

    scores = Path(result["scores"])
    score_manifest = Path(result["score_manifest"])
    queue = Path(result["queue"])
    queue_manifest = json.loads(Path(result["queue_manifest"]).read_bytes())
    assert score_manifest.parent == scores.parent
    assert queue_manifest["source_manifest_sha256"] == file_sha256(score_manifest)
    assert queue_manifest["source_scores_sha256"] == file_sha256(scores)
    assert queue_manifest["files"][queue.name] == file_sha256(queue)
    with queue.open(encoding="utf-8-sig", newline="") as stream:
        (selected,) = list(csv.DictReader(stream))
    assert selected["review_rank"] == "1"
    assert selected["model_version"] == result["model_version"]

    assert main(["--month", "2024-12"]) == 0
    assert json.loads(capsys.readouterr().out) == result
    assert queue_manifest["files"][queue.name] == file_sha256(queue)


def test_monthly_batch_reuses_scores_after_an_export_failure(prepared_project):
    prepared, freeze, _ = prepared_project
    month = date(2024, 12, 1)
    scored_root = Path("scored")
    queue_root = Path("queues")
    incomplete_queue = queue_root / "2024-12"
    incomplete_queue.mkdir(parents=True)

    with pytest.raises(FileNotFoundError):
        run_monthly_batch(prepared, freeze, month, scored_root, queue_root)
    scores = scored_root / "2024-12" / "monthly_scores.parquet"
    score_hash = file_sha256(scores)
    assert not (incomplete_queue / "review_queue.csv").exists()

    incomplete_queue.rmdir()
    result = run_monthly_batch(prepared, freeze, month, scored_root, queue_root)
    assert result["exported_rows"] == 1
    assert file_sha256(scores) == score_hash


def test_monthly_batch_rejects_colliding_output_roots_before_scoring(prepared_project):
    prepared, freeze, _ = prepared_project
    destination = Path("combined")
    with pytest.raises(ValueError, match="distinct roots"):
        run_monthly_batch(prepared, freeze, date(2024, 12, 1), destination, destination)
    assert not destination.exists()
