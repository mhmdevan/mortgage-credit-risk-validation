import hashlib
import json
import platform
from datetime import date
from importlib.metadata import version
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pytest
import yaml
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from credit_risk.ingestion import file_sha256
from credit_risk.monthly_review import main, score_monthly


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    return file_sha256(path)


@pytest.fixture
def prepared_project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    protocol = {
        "models": {
            "fit_split": "train",
            "tune_split": "tune",
            "refit_after_tuning": False,
            "tune_selection": [
                {"metric": name, "direction": order}
                for name, order in (
                    ("recall_at_5pct", "max"),
                    ("average_precision", "max"),
                    ("brier_score", "min"),
                    ("grid_order", "first"),
                )
            ],
        },
        "review_policy": {
            "fraction": 0.05,
            "group_by": "as_of_month",
            "capacity_rounding": "floor",
            "score_direction": "descending",
            "tie_break": "sha256_of_utf8_loan_id_ascending",
            "hash_collision_fallback": "loan_id_ascending",
        },
        "calibration": {
            "fit_split": "calibration",
            "method": "sigmoid",
            "input_score": "raw_margin_for_positive_class",
            "promotion_score": "calibrated_probability",
            "model_ids": ["logistic_regression", "catboost"],
        },
    }
    allowlist = {
        "feature_schema_version": "test_v1",
        "features": {"credit_score": "numeric"},
    }
    Path("config").mkdir()
    protocol_path = Path("config/experiment_protocol.yaml")
    allowlist_path = Path("config/allowlist.yaml")
    protocol_path.write_text(yaml.safe_dump(protocol), encoding="utf-8")
    allowlist_path.write_text(yaml.safe_dump(allowlist), encoding="utf-8")
    Path("uv.lock").write_text("version = 1\n", encoding="utf-8")

    values = np.asarray([[10.0], [30.0], [40.0], [59.0], [73.0], [90.0]])
    labels = [0, 0, 0, 1, 1, 1]
    reference = make_pipeline(SimpleImputer(), LogisticRegression(random_state=42))
    reference.fit(values, labels)
    calibration_values = reference.decision_function(values).reshape(-1, 1)
    calibrator = LogisticRegression(random_state=42).fit(calibration_values, labels)
    model_dir = Path("artifacts/logistic_reference")
    model_dir.mkdir(parents=True)
    files = {}
    for name, model in (
        ("logistic_pipeline.joblib", reference),
        ("sigmoid_calibrator.joblib", calibrator),
    ):
        joblib.dump(model, model_dir / name)
        files[name] = file_sha256(model_dir / name)
    model_manifest = model_dir / "manifest.json"
    model_digest = _write_json(model_manifest, {"manifest_version": 1, "files": files})
    freeze_path = Path("artifacts/experiment_freeze/manifest.json")
    freeze_digest = _write_json(
        freeze_path,
        {
            "freeze_version": 1,
            "protocol": {
                "path": protocol_path.as_posix(),
                "sha256": file_sha256(protocol_path),
            },
            "allowlist": {
                "path": allowlist_path.as_posix(),
                "sha256": file_sha256(allowlist_path),
                "features": list(allowlist["features"]),
            },
            "uv_lock_sha256": file_sha256(Path("uv.lock")),
            "models": {
                "logistic_regression": {
                    "manifest": model_manifest.as_posix(),
                    "manifest_sha256": model_digest,
                    "files": files,
                    "python_version": platform.python_version(),
                    "dependencies": {"scikit-learn": version("scikit-learn")},
                }
            },
        },
    )

    prepared = Path("data/oot_2024")
    prepared.mkdir(parents=True)
    with duckdb.connect() as connection:
        connection.sql(
            """
            SELECT printf('loan-%02d', i) AS loan_id,
                   (CASE WHEN i < 19 THEN '2024-11-01' ELSE '2024-12-01' END)::DATE AS as_of_month,
                   2024::SMALLINT AS origination_vintage
            FROM range(40) AS ids(i) ORDER BY i
            """
        ).write_parquet(str(prepared / "cohort.parquet"))
        connection.sql(
            """
            SELECT CASE WHEN i IN (22, 32) THEN 90.0 WHEN i = 23 THEN NULL
                        ELSE 20.0 END::DOUBLE AS credit_score
            FROM range(40) AS ids(i) ORDER BY i
            """
        ).write_parquet(str(prepared / "predictors.parquet"))
    _write_json(
        prepared / "manifest.json",
        {
            "manifest_version": 1,
            "freeze_sha256": freeze_digest,
            "allowlist_sha256": file_sha256(allowlist_path),
            "feature_schema_version": allowlist["feature_schema_version"],
            "features": list(allowlist["features"]),
            "row_order": ["as_of_month", "loan_id"],
            "rows": 40,
            "monthly_rows": {"2024-11": 19, "2024-12": 21},
            "files": {
                name: file_sha256(prepared / name)
                for name in ("cohort.parquet", "predictors.parquet")
            },
        },
    )
    return prepared, freeze_path, model_dir


def test_monthly_cli_scores_and_ranks_one_month(prepared_project, capsys):
    _, _, model_dir = prepared_project
    assert main(["--month", "2024-12"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["rows"] == 21
    assert report["review_slots"] == 1
    with duckdb.connect() as connection:
        result = connection.read_parquet(report["scores"])
        assert result.columns == [
            "loan_id",
            "as_of_month",
            "event_probability_12m",
            "review_rank",
            "selected_for_review",
            "model_version",
        ]
        records = result.fetchall()
    assert {row[1] for row in records} == {date(2024, 12, 1)}
    assert [row[3] for row in records] == list(range(1, 22))
    assert [row[0] for row in records if row[4]] == [
        min(
            ("loan-22", "loan-32"),
            key=lambda loan: hashlib.sha256(loan.encode()).hexdigest(),
        )
    ]
    reference, calibrator = (
        joblib.load(model_dir / name)
        for name in ("logistic_pipeline.joblib", "sigmoid_calibrator.joblib")
    )
    comparison = np.array([[90.0], [90.0]])
    assert [row[2] for row in records[:2]] == pytest.approx(
        calibrator.predict_proba(
            reference.decision_function(comparison).reshape(-1, 1)
        )[:, 1]
    )
    digest = file_sha256(Path(report["scores"]))
    assert main(["--month", "2024-12"]) == 0
    assert json.loads(capsys.readouterr().out) == report
    assert file_sha256(Path(report["scores"])) == digest


def test_monthly_scoring_rounds_budget_down_for_small_cohorts(prepared_project):
    prepared, freeze, _ = prepared_project
    report = score_monthly(prepared, freeze, date(2024, 11, 1), Path("scored"))
    assert report["rows"] == 19
    assert report["review_slots"] == 0
    with duckdb.connect() as connection:
        assert (
            connection.read_parquet(report["scores"])
            .filter("selected_for_review")
            .count("*")
            .fetchone()[0]
            == 0
        )


def test_monthly_scoring_rejects_modified_frozen_model(prepared_project):
    prepared, freeze, model = prepared_project
    path = model / "sigmoid_calibrator.joblib"
    path.write_bytes(b"corrupt artifact")
    with pytest.raises(ValueError, match="saved checksum"):
        score_monthly(prepared, freeze, date(2024, 12, 1), Path("scored"))
    assert not Path("scored").exists()


def test_monthly_scoring_rejects_misaligned_bundle(prepared_project):
    prepared, freeze, _ = prepared_project
    short = prepared / "short.parquet"
    predictors = prepared / "predictors.parquet"
    with duckdb.connect() as connection:
        connection.read_parquet(str(predictors)).limit(39).write_parquet(str(short))
    short.replace(predictors)
    path = prepared / "manifest.json"
    manifest = json.loads(path.read_bytes())
    manifest["files"][predictors.name] = file_sha256(predictors)
    _write_json(path, manifest)
    with pytest.raises(ValueError, match="Prepared row counts differ"):
        score_monthly(prepared, freeze, date(2024, 12, 1), Path("scored"))
    assert not Path("scored").exists()
