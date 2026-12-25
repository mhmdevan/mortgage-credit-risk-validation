import hashlib
import json
import subprocess
from datetime import date
from decimal import Decimal
from pathlib import Path

import duckdb
import numpy as np
import pytest
import yaml
from sklearn.metrics import average_precision_score
from test_logistic_baseline import _synthetic_inputs
from test_oot_preparation import _write_json, _write_sample
from test_oot_preparation import project as project

from credit_risk.cli import main
from credit_risk.ingestion import file_sha256
from credit_risk.model_development import Cohort
from credit_risk.oot_metrics import (
    CHALLENGER,
    REFERENCE,
    _paired_intervals,
    summarize_oot,
)
from credit_risk.outcomes import build_freddie_mac_outcomes


def _git(root, *args):
    return subprocess.run(
        ["git", *args], cwd=root, check=True, capture_output=True, text=True
    ).stdout.strip()


def _test_protocol():
    path = Path(__file__).resolve().parents[1] / "config" / "experiment_protocol.yaml"
    protocol = yaml.safe_load(path.read_bytes())
    protocol["uncertainty"].update(replicates=39, min_valid_replicates=35)
    return protocol


def test_paired_bootstrap_matches_expanding_draws_with_score_ties():
    rng = np.random.default_rng(16)
    sizes = [19, 21, 28]
    months = np.repeat(["2024-01", "2024-02", "2024-03"], sizes)
    ids = np.asarray([f"loan-{i}" for i in range(len(months))])
    hashes = np.asarray([hashlib.sha256(loan.encode()).hexdigest() for loan in ids])
    labels = rng.integers(0, 2, size=len(ids))
    scores = {
        name: rng.integers(1, 5, size=len(ids)) / 5 for name in (REFERENCE, CHALLENGER)
    }
    protocol = _test_protocol()
    fraction = Decimal("0.05")
    actual = _paired_intervals(labels, scores, ids, hashes, months, fraction, protocol)

    draw_rng = np.random.default_rng(42)
    deltas = []
    averages = {REFERENCE: [], CHALLENGER: []}
    groups = [np.flatnonzero(months == month) for month in np.unique(months)]
    for _ in range(protocol["uncertainty"]["replicates"]):
        draws = [
            group[draw_rng.integers(len(group), size=len(group))] for group in groups
        ]
        all_draws = np.concatenate(draws)
        found = {}
        for name, probabilities in scores.items():
            hits = 0
            for draw in draws:
                ranked = sorted(
                    draw, key=lambda i: (-probabilities[i], hashes[i], ids[i])
                )
                hits += int(labels[ranked[: int(fraction * len(draw))]].sum())
            found[name] = hits
            averages[name].append(
                average_precision_score(labels[all_draws], probabilities[all_draws])
            )
        deltas.append((found[CHALLENGER] - found[REFERENCE]) / labels[all_draws].sum())
    assert actual["valid_replicates"] == protocol["uncertainty"]["replicates"]
    assert actual["recall_delta_interval"] == pytest.approx(
        np.quantile(deltas, [0.025, 0.975])
    )
    for name in scores:
        assert actual["average_precision_intervals"][name] == pytest.approx(
            np.quantile(averages[name], [0.025, 0.975])
        )


def test_unknown_rank_sensitivity_and_zero_positive_bootstraps():
    labels = np.zeros(20, dtype=np.int8)
    labels[0] = 1
    labels[-1] = -1
    cohort = Cohort(
        np.full((20, 1), 80, dtype=object),
        labels,
        np.asarray([f"loan-{i}" for i in range(20)]),
        np.full(20, "2024-12"),
    )
    probabilities = np.r_[0.8, np.full(18, 0.02), 0.9]
    scores = {name: (probabilities, probabilities) for name in (REFERENCE, CHALLENGER)}
    flags = np.zeros(20, dtype=bool)
    protocol = _test_protocol()
    report, ranks = summarize_oot(
        cohort, ["original_ltv"], scores, flags, flags, Decimal("0.05"), protocol
    )
    assert report["primary"]["models"][REFERENCE]["review_slots"] == 0
    assert ranks[REFERENCE][0][-1] == 0
    alternative = report["sensitivity"]["rank_all_eligible"]["models"][REFERENCE]
    assert alternative["review_slots"] == alternative["unknown_selected"] == 1
    assert alternative["precision_at_5pct"] is None
    assert [alternative["precision_lower"], alternative["precision_upper"]] == [0, 1]
    assert report["uncertainty"]["undefined_replicates"] > 0
    assert report["decision"]["status"] == "retain_logistic"


def test_locked_cli_evaluates_frozen_artifacts(project, capsys):
    root = project
    data = root / "data"
    freeze_path = root / "artifacts" / "experiment_freeze" / "manifest.json"
    freeze = json.loads(freeze_path.read_bytes())
    protocol_path = root / freeze["protocol"]["path"]
    protocol = _test_protocol()
    protocol["models"]["logistic_regression"]["grid"]["C"] = [1.0]
    protocol["models"]["catboost"]["grid"] = {
        "depth": [3],
        "learning_rate": [0.1],
        "iterations": [5],
    }
    protocol_path.write_text(yaml.safe_dump(protocol), encoding="utf-8")
    freeze["protocol"]["sha256"] = file_sha256(protocol_path)
    freeze["random_seed"] = protocol["models"]["random_seed"]
    freeze["review_by"] = protocol["freeze"]["review_by"]

    input_dir = data / "p3_development"
    input_path = input_dir / "manifest.json"
    sources = json.loads(input_path.read_bytes())["sources"]
    input_path.unlink()
    input_dir.rmdir()
    synthetic = _synthetic_inputs(input_dir, protocol_path)
    _write_json(input_path, {**synthetic, "sources": sources})
    freeze["development"].update(
        manifest_sha256=file_sha256(input_path), splits=synthetic["splits"]
    )

    outcome_dir = data / "outcomes"
    build_freddie_mac_outcomes(
        data / "validated",
        data / "snapshots",
        outcome_dir,
        performance_cutoff=date(2025, 1, 1),
    )
    frozen_source = freeze["dataset_runs"][0]
    frozen_source.update(
        outcome_rules_version=1,
        outcome_manifest_sha256=file_sha256(outcome_dir / "manifest.json"),
        ingestion_manifest_sha256=file_sha256(data / "processed" / "manifest.json"),
        dataset_release=None,
    )

    freeze["models"] = {}
    for name, command, folder in (
        (REFERENCE, "fit-logistic", "logistic_reference"),
        (CHALLENGER, "fit-catboost", "catboost_challenger"),
    ):
        directory = root / "artifacts" / folder
        assert main([command, "--output-dir", str(directory)]) == 0
        path = directory / "manifest.json"
        manifest = json.loads(path.read_bytes())
        freeze["models"][name] = {
            "manifest": path.relative_to(root).as_posix(),
            "manifest_sha256": file_sha256(path),
            **{
                key: manifest[key]
                for key in ("files", "dependencies", "python_version")
            },
            "missing_category": manifest.get("missing_category"),
        }

    _git(root, "init", "-q")
    _git(root, "config", "user.name", "Fixture")
    _git(root, "config", "user.email", "fixture@example.invalid")
    _git(root, "add", "--", "config", "src", "uv.lock")
    _git(root, "commit", "-qm", "Frozen synthetic experiment")
    freeze["code_commit"] = _git(root, "rev-parse", "HEAD")
    _write_json(freeze_path, freeze)
    _write_sample(
        root, 2023, [(20 + m, f"2023{m:02d}") for m in range(1, 13)], "202501"
    )
    _write_sample(
        root, 2024, [(40 + m, f"2024{m:02d}") for m in range(1, 13)], "202512"
    )
    assert main(["prepare-oot"]) == 0
    capsys.readouterr()
    _git(root, "commit", "--allow-empty", "-qm", "Prepared evaluation code")
    assert main(["freeze-oot"]) == 0
    review = json.loads(capsys.readouterr().out)
    assert review["rows"] == 13
    assert review["evaluation_code_commit"] == _git(root, "rev-parse", "HEAD")
    assert review["review_by"] == ["Kamran", "Mohammad"]
    assert not list((data / "oot_sources").rglob("outcomes.parquet"))

    command = ["evaluate-oot", "--reviewed", review["manifest"]]
    assert main(command) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["outcome_coverage"]["unknown_outcomes"] == 11
    assert summary["outcome_coverage"]["positives"] == 2
    assert summary["decision"]["status"] == "retain_logistic"
    report_dir = root / "reports" / "local" / "oot_2024"
    assert (report_dir / "reliability.png").read_bytes().startswith(b"\x89PNG")
    with duckdb.connect() as connection:
        row = connection.execute(
            "SELECT count(*), count(label), count(logistic_regression_rank), count(catboost_rank) FROM read_parquet(?)",
            [str(report_dir / "predictions.parquet")],
        ).fetchone()
    assert row == (13, 2, 2, 2)
    assert main(command) == 0
    assert json.loads(capsys.readouterr().out) == summary

    _git(root, "commit", "--allow-empty", "-qm", "Different evaluation revision")
    with pytest.raises(SystemExit) as failure:
        main(command)
    assert failure.value.code == 1
    assert "differ from the reviewed freeze" in capsys.readouterr().err
