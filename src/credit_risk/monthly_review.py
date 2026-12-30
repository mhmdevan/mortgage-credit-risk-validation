"""Score one month of prepared snapshots with the frozen Logistic model."""

import argparse
import hashlib
import json
import platform
from datetime import date
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import joblib
import numpy as np
import pandas as pd
import yaml
from threadpoolctl import threadpool_limits

from credit_risk.experiment_freeze import _manifest, _matches, _verify_files
from credit_risk.ingestion import file_sha256
from credit_risk.model_development import _review_fraction
from credit_risk.oot_metrics import REFERENCE, _ranking

_MODEL_FILES = ("logistic_pipeline.joblib", "sigmoid_calibrator.joblib")
_PREPARED_FILES = ("cohort.parquet", "predictors.parquet")
_SCORES = "monthly_scores.parquet"


def _read_model_contract(root, freeze_path):
    contents = freeze_path.read_bytes()
    freeze = json.loads(contents)
    _matches(freeze, {"freeze_version": 1}, freeze_path)
    configs = {}
    for name in ("protocol", "allowlist"):
        entry = freeze[name]
        path = root / entry["path"]
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != entry["sha256"]:
            raise ValueError(f"{path} differs from the frozen {name}")
        configs[name] = yaml.safe_load(payload)
    if file_sha256(root / "uv.lock") != freeze["uv_lock_sha256"]:
        raise ValueError("uv.lock differs from the model environment lock")

    protocol = configs["protocol"]
    _matches(
        protocol["calibration"],
        {"promotion_score": "calibrated_probability"},
        "Review score",
    )
    fraction = _review_fraction(protocol, REFERENCE)
    frozen_model = freeze["models"][REFERENCE]
    directory = (root / frozen_model["manifest"]).parent
    _, model_digest = _manifest(directory)
    if model_digest != frozen_model["manifest_sha256"]:
        raise ValueError(
            f"{directory / 'manifest.json'} differs from the frozen reference"
        )
    _verify_files(directory, frozen_model, _MODEL_FILES)
    if platform.python_version() != frozen_model["python_version"] or any(
        version(name) != expected
        for name, expected in frozen_model["dependencies"].items()
    ):
        raise ValueError(
            "Run monthly scoring in the frozen Logistic Python environment"
        )

    allowlist = configs["allowlist"]
    digest = hashlib.sha256(contents).hexdigest()
    return freeze, digest, allowlist, directory, model_digest, fraction


def _read_month(directory, manifest, features, month):
    expected = manifest["monthly_rows"].get(month.isoformat()[:7], 0)
    if expected <= 0:
        raise ValueError(f"The prepared bundle has no eligible rows for {month:%Y-%m}")
    with duckdb.connect(config={"threads": 1}) as connection:
        keys = connection.read_parquet(
            str(directory / "cohort.parquet"),
            file_row_number=True,
            hive_partitioning=False,
        )
        predictors = connection.read_parquet(
            str(directory / "predictors.parquet"),
            file_row_number=True,
            hive_partitioning=False,
        )
        if keys.columns != [
            "loan_id",
            "as_of_month",
            "origination_vintage",
            "file_row_number",
        ] or predictors.columns != [*features, "file_row_number"]:
            raise ValueError(
                "Prepared cohort or predictor columns differ from the frozen schema"
            )
        if (
            keys.count("*").fetchone()[0] != manifest["rows"]
            or predictors.count("*").fetchone()[0] != manifest["rows"]
        ):
            raise ValueError("Prepared row counts differ from the manifest")
        keys.create_view("snapshot_keys")
        predictors.create_view("snapshot_predictors")
        records = connection.execute(
            """
            SELECT k.loan_id, p.* EXCLUDE (file_row_number)
            FROM snapshot_keys AS k JOIN snapshot_predictors AS p USING (file_row_number)
            WHERE k.as_of_month = ? ORDER BY k.file_row_number
            """,
            [month],
        ).fetchall()
    if len(records) != expected:
        raise ValueError("Prepared month row count differs from the manifest")
    ids = [row[0] for row in records]
    if len(set(ids)) != len(ids) or any(
        not isinstance(loan, str) or not loan.strip() for loan in ids
    ):
        raise ValueError("Prepared month contains invalid or duplicate loan IDs")
    matrix = np.asarray([row[1:] for row in records], dtype=object)
    matrix[np.equal(matrix, None)] = np.nan
    return np.asarray(ids), matrix


def _predict(directory, matrix):
    with threadpool_limits(limits=1):
        reference = joblib.load(directory / _MODEL_FILES[0])
        calibrator = joblib.load(directory / _MODEL_FILES[1])
        margin = reference.decision_function(matrix)
        if margin.shape != (len(matrix),) or not np.isfinite(margin).all():
            raise ValueError("The frozen Logistic model returned invalid margins")
        if not np.array_equal(calibrator.classes_, [0, 1]):
            raise ValueError(
                "The frozen calibrator requires binary classes ordered as 0 and 1"
            )
        probabilities = calibrator.predict_proba(margin.reshape(-1, 1))[:, 1]
    if (
        probabilities.shape != (len(matrix),)
        or not np.isfinite(probabilities).all()
        or np.any((probabilities < 0) | (probabilities > 1))
    ):
        raise ValueError("The frozen calibrator returned invalid probabilities")
    return probabilities


def _write_scores(path, ids, probabilities, count, slots, month, model_version):
    hashes = np.asarray(
        [hashlib.sha256(loan.encode("utf-8")).hexdigest() for loan in ids]
    )
    order = _ranking(np.arange(count), probabilities, ids, hashes)
    ranks = np.arange(1, count + 1)
    data = pd.DataFrame(
        {
            "loan_id": ids[order],
            "event_probability_12m": probabilities[order],
            "review_rank": ranks,
            "selected_for_review": ranks <= slots,
        }
    )
    with duckdb.connect(config={"threads": 1}) as connection:
        connection.register("monthly_predictions", data)
        connection.sql(
            """
            SELECT loan_id, ?::DATE AS as_of_month, event_probability_12m,
                   review_rank, selected_for_review, ?::VARCHAR AS model_version
            FROM monthly_predictions ORDER BY review_rank
            """,
            params=[month, model_version],
        ).write_parquet(str(path), compression="zstd")


def score_monthly(prepared_dir: Path, freeze_path: Path, month: date, output_dir: Path):
    """Score one eligible cohort and preserve its ranked local review queue."""
    root = Path.cwd().resolve()
    freeze, freeze_digest, allowlist, model_dir, model_digest, fraction = (
        _read_model_contract(root, freeze_path)
    )
    features = list(allowlist["features"])
    _matches(freeze["allowlist"], {"features": features}, freeze_path)
    prepared, prepared_digest = _manifest(prepared_dir)
    _matches(
        prepared,
        {
            "freeze_sha256": freeze_digest,
            "allowlist_sha256": freeze["allowlist"]["sha256"],
            "feature_schema_version": allowlist["feature_schema_version"],
            "features": features,
            "row_order": ["as_of_month", "loan_id"],
        },
        prepared_dir,
    )
    _verify_files(prepared_dir, prepared, _PREPARED_FILES)

    ids, matrix = _read_month(prepared_dir, prepared, features, month)
    slots = int(fraction * len(ids))
    identity = {
        "manifest_version": 1,
        "as_of_month": month.isoformat()[:7],
        "rows": len(ids),
        "review_slots": slots,
        "review_fraction": str(fraction),
        "model_version": f"{REFERENCE}@{model_digest}",
        "model_manifest_sha256": model_digest,
        "freeze_sha256": freeze_digest,
        "prepared_manifest_sha256": prepared_digest,
        "scoring_implementation_sha256": file_sha256(Path(__file__)),
    }
    if not output_dir.exists():
        probabilities = _predict(model_dir, matrix)
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(
            prefix=".monthly-review-", dir=output_dir.parent
        ) as temp:
            staged = Path(temp) / "output"
            staged.mkdir()
            scores = staged / _SCORES
            _write_scores(
                scores,
                ids,
                probabilities,
                len(ids),
                slots,
                month,
                identity["model_version"],
            )
            result = {**identity, "files": {_SCORES: file_sha256(scores)}}
            (staged / "manifest.json").write_text(
                json.dumps(result, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
                newline="\n",
            )
            try:
                staged.rename(output_dir)
            except OSError:
                if not output_dir.exists():
                    raise

    stored, _ = _manifest(output_dir)
    _matches(stored, identity, output_dir)
    _verify_files(output_dir, stored, (_SCORES,))
    return {
        "as_of_month": identity["as_of_month"],
        "rows": len(ids),
        "review_slots": slots,
        "scores": str(output_dir / _SCORES),
        "manifest": str(output_dir / "manifest.json"),
        "model_version": identity["model_version"],
    }


def _parse_month(value):
    try:
        month = date.fromisoformat(value + "-01")
        if month.isoformat()[:7] == value:
            return month
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("Provide a month in YYYY-MM format")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--month", type=_parse_month, required=True)
    parser.add_argument("--prepared-dir", type=Path, default=Path("data/oot_2024"))
    parser.add_argument(
        "--freeze", type=Path, default=Path("artifacts/experiment_freeze/manifest.json")
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    output = (
        args.output_dir or Path("reports/local/monthly_review") / f"{args.month:%Y-%m}"
    )
    try:
        result = score_monthly(args.prepared_dir, args.freeze, args.month, output)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        duckdb.Error,
        yaml.YAMLError,
    ) as error:
        parser.exit(1, f"monthly-review: {error}\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
