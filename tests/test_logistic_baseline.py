import hashlib
import json
from datetime import date
from decimal import Decimal
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pytest
import yaml
from catboost import CatBoostClassifier

from credit_risk import catboost_challenger
from credit_risk.cli import main
from credit_risk.ingestion import file_sha256
from credit_risk.logistic_baseline import Cohort, review_metrics

_REPO = Path(__file__).resolve().parents[1]
_PROTOCOL = _REPO / "config" / "experiment_protocol.yaml"
_ALLOWLIST = (
    _REPO
    / "src"
    / "credit_risk"
    / "schemas"
    / "freddie_mac_origination_features_v1.yaml"
)


def test_review_metrics_use_monthly_floor_and_stable_tie_break():
    loan_ids = [f"first-{index:02d}" for index in range(20)]
    best = min(loan_ids, key=lambda loan: hashlib.sha256(loan.encode()).hexdigest())
    loan_ids += [f"second-{index:02d}" for index in range(19)]
    labels = np.asarray([int(loan in {best, "second-00"}) for loan in loan_ids])
    cohort = Cohort(
        np.empty((len(labels), 0)),
        labels,
        np.asarray(loan_ids),
        np.asarray(["2020-01"] * 20 + ["2020-02"] * 19),
    )
    equal_scores = np.full(len(labels), 0.1)
    metrics = review_metrics(cohort, equal_scores, equal_scores, Decimal("0.05"))
    assert metrics["review_slots"] == 1
    assert metrics["selected_positives"] == 1
    assert metrics["recall_at_5pct"] == 0.5
    assert metrics["precision_at_5pct"] == 1.0
    assert [row["review_slots"] for row in metrics["months"]] == [1, 0]


def _synthetic_inputs(directory, protocol=_PROTOCOL):
    directory.mkdir()
    allowlist = yaml.safe_load(_ALLOWLIST.read_text(encoding="utf-8"))
    features = allowlist["features"]
    manifest = {
        "manifest_version": 1,
        "protocol_sha256": file_sha256(protocol),
        "allowlist_sha256": file_sha256(_ALLOWLIST),
        "feature_schema_version": allowlist["feature_schema_version"],
        "features": list(features),
        "row_order": ["as_of_month", "loan_id"],
        "splits": {},
        "files": {},
    }
    definitions = ", ".join(
        f"{name} " + ("DOUBLE" if kind == "numeric" else "VARCHAR")
        for name, kind in features.items()
    )
    rng = np.random.default_rng(42)
    with duckdb.connect() as connection:
        for role, year, n in (
            ("train", 2018, 160),
            ("tune", 2020, 60),
            ("calibration", 2022, 60),
        ):
            folder = directory / role
            folder.mkdir()
            connection.execute(
                f"CREATE OR REPLACE TEMP TABLE predictors ({definitions})"
            )
            connection.execute(
                "CREATE OR REPLACE TEMP TABLE targets "
                "(loan_id VARCHAR, as_of_month DATE, label INTEGER)"
            )
            labels = []
            predictor_rows, target_rows = [], []
            for index in range(n):
                fico = int(rng.integers(580, 820))
                label = int(rng.random() < (0.25 if fico < 680 else 0.1))
                labels.append(label)
                predictor_rows.append(
                    (
                        fico,
                        None if index % 8 == 0 else index % 40,
                        60 + index % 30,
                        120_000 + index * 1000,
                        4.0,
                        360,
                        0,
                        1,
                        None if index % 17 == 0 else ("P" if role == "train" else "S"),
                        "SF",
                        "P",
                    )
                )
                month = 1 if index < n // 2 else 2
                target_rows.append((f"{role}-{index:03d}", date(year, month, 1), label))
            connection.executemany(
                f"INSERT INTO predictors VALUES ({', '.join('?' for _ in features)})",
                predictor_rows,
            )
            connection.executemany("INSERT INTO targets VALUES (?, ?, ?)", target_rows)
            for table in ("predictors", "targets"):
                path = folder / f"{table}.parquet"
                connection.table(table).write_parquet(str(path))
                manifest["files"][f"{role}/{path.name}"] = file_sha256(path)
            manifest["splits"][role] = {"rows": n, "positives": sum(labels)}
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


def test_logistic_cli_fits_train_and_verifies_run_artifacts(tmp_path, capsys):
    inputs = tmp_path / "development"
    output = tmp_path / "reference"
    expected = _synthetic_inputs(inputs)
    command = [
        "fit-logistic",
        "--input-dir",
        str(inputs),
        "--protocol",
        str(_PROTOCOL),
        "--output-dir",
        str(output),
    ]

    assert main(command) == 0
    summary = json.loads(capsys.readouterr().out)
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert summary["train_prevalence"] == expected["splits"]["train"]["positives"] / 160
    assert summary["tune"]["logistic_regression"]["review_slots"] == 2
    assert summary["calibration_fit"]["rows"] == 60
    assert [candidate["C"] for candidate in metrics["tune_grid"]] == [0.1, 1.0, 10.0]
    chosen = max(
        metrics["tune_grid"],
        key=lambda item: (
            item["recall_at_5pct"],
            item["average_precision"],
            -item["brier_score"],
        ),
    )
    assert summary["selected_C"] == chosen["C"]

    reference = joblib.load(output / "logistic_pipeline.joblib")
    calibrator = joblib.load(output / "sigmoid_calibrator.joblib")
    encoder = reference.named_steps["preprocess"].named_transformers_["categorical"]
    assert encoder.named_steps["encode"].categories_[0].tolist() == ["P", "__missing__"]
    assert calibrator.n_features_in_ == 1

    manifest = output / "manifest.json"
    before = manifest.stat().st_mtime_ns
    assert main(command) == 0
    assert json.loads(capsys.readouterr().out) == summary
    assert manifest.stat().st_mtime_ns == before

    (output / "sigmoid_calibrator.joblib").write_bytes(b"corrupted test artifact")
    with pytest.raises(SystemExit, match="1"):
        main(command)
    assert "does not match the run manifest" in capsys.readouterr().err


def test_catboost_cli_runs_grid_and_saves_the_selected_model(tmp_path, capsys):
    protocol = yaml.safe_load(_PROTOCOL.read_text(encoding="utf-8"))
    protocol["models"]["catboost"]["grid"]["iterations"] = [8, 14]
    protocol_path = tmp_path / "protocol.yaml"
    protocol_path.write_text(yaml.safe_dump(protocol), encoding="utf-8")
    inputs = tmp_path / "development"
    output = tmp_path / "challenger"
    expected = _synthetic_inputs(inputs, protocol_path)
    command = [
        "fit-catboost",
        "--input-dir",
        str(inputs),
        "--protocol",
        str(protocol_path),
        "--output-dir",
        str(output),
    ]

    assert main(command) == 0
    result = capsys.readouterr()
    summary = json.loads(result.out)
    assert summary["device"] == "CPU"
    assert summary["protocol_device"] == "CPU"
    assert summary["grid_seconds"] > 0
    assert result.err.count("CatBoost ") == 8
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert len(metrics["tune_grid"]) == 8
    assert summary["tune"]["review_slots"] == 2
    assert summary["tune"]["positives"] == expected["splits"]["tune"]["positives"]
    assert summary["calibration_fit"]["rows"] == 60
    chosen = max(
        metrics["tune_grid"],
        key=lambda item: (
            item["recall_at_5pct"],
            item["average_precision"],
            -item["brier_score"],
        ),
    )
    assert summary["selected_params"] == chosen["params"]
    model = CatBoostClassifier().load_model(str(output / "catboost_model.cbm"))
    assert model.tree_count_ == chosen["params"]["iterations"]
    assert model.get_cat_feature_indices() == [8, 9, 10]
    assert joblib.load(output / "sigmoid_calibrator.joblib").n_features_in_ == 1


def test_catboost_gpu_probe_requests_the_selected_device(monkeypatch, capsys):
    class ProbeModel:
        def __init__(self, **options):
            assert options["task_type"] == "GPU"
            assert options["devices"] == "1"
            self.tree_count_ = options["iterations"]

        def fit(self, pool):
            assert pool.get_cat_feature_indices() == [1]
            assert pool.num_row() == 64
            return self

    monkeypatch.setattr(catboost_challenger, "get_gpu_device_count", lambda: 2)
    monkeypatch.setattr(catboost_challenger, "CatBoostClassifier", ProbeModel)
    assert main(["check-catboost-gpu", "--gpu-device", "1"]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "device": "GPU",
        "gpu_index": 1,
        "trained_trees": 4,
        "visible_cuda_devices": 2,
    }


def test_catboost_gpu_fit_requires_a_visible_device(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(catboost_challenger, "get_gpu_device_count", lambda: 0)
    inputs = tmp_path / "development"
    output = tmp_path / "challenger"
    _synthetic_inputs(inputs)

    with pytest.raises(SystemExit, match="1"):
        main(
            [
                "fit-catboost",
                "--device",
                "gpu",
                "--input-dir",
                str(inputs),
                "--protocol",
                str(_PROTOCOL),
                "--output-dir",
                str(output),
            ]
        )
    assert "GPU 0 is unavailable" in capsys.readouterr().err
    assert not output.exists()
