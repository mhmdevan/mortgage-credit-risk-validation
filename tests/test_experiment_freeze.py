import json
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from credit_risk.cli import main
from credit_risk.ingestion import file_sha256

_REPO = Path(__file__).resolve().parents[1]
_ALLOWLIST = "src/credit_risk/schemas/freddie_mac_origination_features_v1.yaml"
_PROTOCOL = "config/experiment_protocol.yaml"
_AMENDMENT = "config/experiment_amendment.yaml"
_CHALLENGER = Path("artifacts/catboost_challenger_gpu")
_OUTPUT = Path("artifacts/experiment_freeze/manifest.json")


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    return file_sha256(path)


def _write_manifest(directory, body):
    return _write_json(directory / "manifest.json", {"manifest_version": 1, **body})


def _files(directory, names):
    hashes = {}
    for name in names:
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"Synthetic fixture for {name}".encode())
        hashes[name] = file_sha256(path)
    return hashes


def _vintage(vintage, protocol_sha, allowlist_sha, features, role_rows):
    run = Path("data") / f"p3_{vintage}"
    source = run.parent if vintage == 2018 else run
    origin = {
        "archive_sha256": str(vintage) * 16,
        "schema_version": "freddie_mac_standard_48_v1",
    }
    ingest_sha = _write_manifest(
        source / "processed",
        {
            **origin,
            "origination_vintage": vintage,
            "dataset_release": None if vintage == 2018 else 48,
            "guide_release": 48,
            "downloaded_at_utc": None,
            "archive_name": f"sample_{vintage}.zip",
            "member_sha256": {"fixture": "1" * 64},
        },
    )
    validation_sha = _write_manifest(
        source / "validated", {**origin, "input_manifest_sha256": ingest_sha}
    )
    snapshot_sha = "2" * 64
    outcome_sha = "3" * 64
    eligible = {**origin, "validation_manifest_sha256": validation_sha}
    snapshots = _write_manifest(
        source / "snapshots", {**eligible, "files": {"snapshots.parquet": snapshot_sha}}
    )
    _write_manifest(
        source / "outcomes",
        {
            **eligible,
            "snapshot_manifest_sha256": snapshots,
            "outcome_rules_version": 1,
            "horizon_months": 12,
            "performance_cutoff_month": "2026-06-01",
            "files": {"outcomes.parquet": outcome_sha},
        },
    )
    split_files = _files(
        run / "splits", ("splits.parquet", "development.parquet", "cohort_coverage.csv")
    )
    split_sha = _write_manifest(
        run / "splits",
        {
            "protocol_sha256": protocol_sha,
            "snapshots_sha256": snapshot_sha,
            "outcomes_sha256": outcome_sha,
            "performance_cutoff": "2026-06",
            "horizon_months": 12,
            "assignment_sha256": "4" * 64,
            "files": split_files,
        },
    )
    sources = {}
    for role, rows in role_rows.items():
        path = run / "features" / role
        digest = _write_manifest(
            path,
            {
                "split": role,
                "allowlist_sha256": allowlist_sha,
                "features": features,
                "rows": rows,
                "validation_manifest_sha256": validation_sha,
                "split_manifest_sha256": split_sha,
            },
        )
        sources[role] = {
            "directory": path.as_posix(),
            "vintage": vintage,
            "manifest_sha256": digest,
        }
    return sources


@pytest.fixture
def prepared_freeze(tmp_path, monkeypatch):
    if not shutil.which("git"):
        pytest.skip("Experiment freeze requires Git")
    monkeypatch.chdir(tmp_path)
    files = (
        _PROTOCOL,
        _AMENDMENT,
        _ALLOWLIST,
        "uv.lock",
        "src/credit_risk/logistic_baseline.py",
        "src/credit_risk/catboost_challenger.py",
        "src/credit_risk/model_development.py",
    )
    for name in files:
        destination = Path(name)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(_REPO / name, destination)
    # A Windows checkout may use CRLF while the amendment pins the canonical LF hash.
    policy_path = Path(_PROTOCOL)
    policy_path.write_bytes(
        policy_path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    )
    protocol_sha = file_sha256(policy_path)
    allowlist_sha = file_sha256(Path(_ALLOWLIST))
    allowlist = yaml.safe_load(Path(_ALLOWLIST).read_text(encoding="utf-8"))
    features = list(allowlist["features"])

    older = _vintage(
        2018, protocol_sha, allowlist_sha, features, {"train": 40, "tune": 20}
    )
    newer = _vintage(
        2020, protocol_sha, allowlist_sha, features, {"tune": 20, "calibration": 40}
    )
    roles = {
        "train": [older["train"]],
        "tune": [older["tune"], newer["tune"]],
        "calibration": [newer["calibration"]],
    }
    inputs = Path("data/p3_development")
    counts = {
        "train": {"rows": 40, "positives": 2},
        "tune": {"rows": 40, "positives": 3},
        "calibration": {"rows": 40, "positives": 4},
    }
    input_sha = _write_manifest(
        inputs,
        {
            "protocol_sha256": protocol_sha,
            "allowlist_sha256": allowlist_sha,
            "feature_schema_version": allowlist["feature_schema_version"],
            "features": features,
            "row_order": ["as_of_month", "loan_id"],
            "sources": roles,
            "splits": counts,
            "files": _files(
                inputs,
                [
                    f"{role}/{name}"
                    for role in roles
                    for name in ("predictors.parquet", "targets.parquet")
                ],
            ),
        },
    )
    identity = {
        "protocol_version": "1.0.0",
        "protocol_sha256": protocol_sha,
        "allowlist_sha256": allowlist_sha,
        "input_manifest_sha256": input_sha,
        "shared_implementation_sha256": file_sha256(Path(files[-1])),
        "uv_lock_sha256": file_sha256(Path("uv.lock")),
        "random_seed": 42,
        "dependencies": {"scikit-learn": "1.7.2"},
        "python_version": "3.12.6",
    }
    metrics = {
        "recall_at_5pct": 1 / 3,
        "average_precision": 0.1,
        "brier_score": 0.07,
        "review_slots": 2,
        "months": [
            {"as_of_month": "2020-01", "rows": 20, "positives": 1, "review_slots": 1},
            {"as_of_month": "2020-02", "rows": 20, "positives": 2, "review_slots": 1},
        ],
    }
    reference = Path("artifacts/logistic_reference")
    ref_tune = {"C": 1.0, **metrics}
    ref_files = _files(
        reference, ("logistic_pipeline.joblib", "sigmoid_calibrator.joblib")
    )
    ref_files["metrics.json"] = _write_json(
        reference / "metrics.json",
        {
            "selected_C": 1.0,
            "tune": {"logistic_regression": ref_tune},
            "tune_grid": [ref_tune],
            "calibration_fit": counts["calibration"],
        },
    )
    _write_manifest(
        reference,
        {
            **identity,
            "implementation_sha256": file_sha256(Path(files[-3])),
            "files": ref_files,
        },
    )
    selected = {"depth": 4, "iterations": 300, "learning_rate": 0.03}
    challenger_tune = {"params": selected, **metrics}
    cat_files = _files(_CHALLENGER, ("catboost_model.cbm", "sigmoid_calibrator.joblib"))
    cat_files["metrics.json"] = _write_json(
        _CHALLENGER / "metrics.json",
        {
            "selected_params": selected,
            "tune": challenger_tune,
            "tune_grid": [challenger_tune],
            "calibration_fit": counts["calibration"],
        },
    )
    _write_manifest(
        _CHALLENGER,
        {
            **identity,
            "model_id": "catboost",
            "protocol_device": "CPU",
            "training": {"task_type": "GPU", "devices": "0"},
            "missing_category": "__missing__",
            "implementation_sha256": file_sha256(Path(files[-2])),
            "files": cat_files,
        },
    )

    subprocess.run(["git", "init", "-q"], check=True)
    subprocess.run(["git", "add", "--", *files], check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Freeze fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "commit",
            "-qm",
            "Prepare fixture code",
        ],
        check=True,
    )


def test_freeze_cli_records_gpu_choice_and_lineage(prepared_freeze, capsys):
    assert main(["freeze-experiment"]) == 0
    summary = json.loads(capsys.readouterr().out)
    record = json.loads(_OUTPUT.read_text(encoding="utf-8"))
    assert summary["challenger"]["device"] == "GPU"
    assert summary["development_vintages"] == [2018, 2020]
    assert summary["unrecorded_dataset_release_vintages"] == [2018]
    assert record["dataset_runs"][0]["outcome_rules_version"] == 1
    assert record["dataset_runs"][0]["split_manifest_sha256"] == file_sha256(
        Path("data/p3_2018/splits/manifest.json")
    )
    assert summary["freeze_sha256"] == file_sha256(_OUTPUT)
    assert main(["freeze-experiment"]) == 0
    assert json.loads(capsys.readouterr().out) == summary


def test_freeze_rejects_changed_model_bytes(prepared_freeze, capsys):
    (_CHALLENGER / "catboost_model.cbm").write_bytes(b"Changed model")
    with pytest.raises(SystemExit, match="1"):
        main(["freeze-experiment"])
    assert "saved checksum" in capsys.readouterr().err
    assert not _OUTPUT.exists()


def test_freeze_rejects_device_outside_amendment(prepared_freeze, capsys):
    manifest_path = _CHALLENGER / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["training"]["task_type"] = "CPU"
    _write_json(manifest_path, manifest)
    with pytest.raises(SystemExit, match="1"):
        main(["freeze-experiment"])
    assert "device disagrees" in capsys.readouterr().err
    assert not _OUTPUT.exists()
