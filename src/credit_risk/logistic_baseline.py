"""Fit the prevalence diagnostic and the L2 logistic reference model."""

import hashlib
import json
import platform
import warnings
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from importlib.metadata import version
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import joblib
import numpy as np
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from credit_risk.ingestion import file_sha256
from credit_risk.temporal_split import DEVELOPMENT_SPLITS

_ALLOWLIST = files("credit_risk").joinpath(
    "schemas", "freddie_mac_origination_features_v1.yaml"
)
_OUTPUT_FILES = (
    "metrics.json",
    "logistic_pipeline.joblib",
    "sigmoid_calibrator.joblib",
)


@dataclass(frozen=True)
class Cohort:
    predictors: np.ndarray
    labels: np.ndarray
    loan_ids: np.ndarray
    months: np.ndarray


def _read_partition(connection, directory, manifest, role, column_names, bounds):
    matrices = []
    for name in ("predictors.parquet", "targets.parquet"):
        relative = f"{role}/{name}"
        path = directory / relative
        if manifest["files"].get(relative) != file_sha256(path):
            raise ValueError(f"{path} does not match the model input manifest")
        matrices.append(
            connection.sql(
                "SELECT * EXCLUDE (file_row_number) "
                "FROM read_parquet(?, file_row_number=true) ORDER BY file_row_number",
                params=[str(path)],
            )
        )
    predictors, targets = matrices
    if predictors.columns != column_names or targets.columns != [
        "loan_id",
        "as_of_month",
        "label",
    ]:
        raise ValueError(f"{role} columns do not match the approved input schema")

    records = targets.fetchall()
    if not records:
        raise ValueError(f"{role} has no known outcomes")
    loan_ids, months, raw_labels = zip(*records, strict=True)
    if any(not isinstance(loan, str) or not loan.strip() for loan in loan_ids):
        raise ValueError(f"{role} contains an empty or invalid loan ID")
    start = date.fromisoformat(bounds["start"] + "-01")
    end = date.fromisoformat(bounds["end"] + "-01")
    if any(
        not isinstance(month, date) or month.day != 1 or not start <= month <= end
        for month in months
    ):
        raise ValueError(f"{role} has snapshot months outside its protocol window")
    if records != sorted(records, key=lambda row: (row[1], row[0])):
        raise ValueError(f"{role} target rows are out of manifest order")
    if set(raw_labels) != {0, 1}:
        raise ValueError(f"{role} needs valid outcomes from both classes")

    x = np.asarray(predictors.fetchall(), dtype=object)
    y = np.asarray(raw_labels, dtype=np.int8)
    expected = manifest["splits"][role]
    if (
        x.shape != (len(y), len(column_names))
        or {"rows": len(y), "positives": int(y.sum())} != expected
    ):
        raise ValueError(f"{role} predictor, outcome and manifest counts disagree")
    x[np.equal(x, None)] = np.nan
    return Cohort(
        x,
        y,
        np.asarray(loan_ids),
        np.asarray([month.isoformat()[:7] for month in months]),
    )


def _read_settings(protocol):
    models, policy, calibration = (
        protocol["models"],
        protocol["review_policy"],
        protocol["calibration"],
    )
    selection = [
        (item["metric"], item["direction"]) for item in models["tune_selection"]
    ]
    if (
        models["fit_split"] != "train"
        or models["tune_split"] != "tune"
        or models["refit_after_tuning"] is not False
        or models["logistic_regression"]["regularization"] != "l2"
        or selection
        != [
            ("recall_at_5pct", "max"),
            ("average_precision", "max"),
            ("brier_score", "min"),
            ("grid_order", "first"),
        ]
        or policy["group_by"] != "as_of_month"
        or policy["capacity_rounding"] != "floor"
        or policy["score_direction"] != "descending"
        or policy["tie_break"] != "sha256_of_utf8_loan_id_ascending"
        or policy["hash_collision_fallback"] != "loan_id_ascending"
        or calibration["fit_split"] != "calibration"
        or calibration["method"] != "sigmoid"
        or calibration["input_score"] != "raw_margin_for_positive_class"
        or "logistic_regression" not in calibration["model_ids"]
    ):
        raise ValueError(
            "The protocol does not specify supported logistic reference settings"
        )
    fraction = Decimal(str(policy["fraction"]))
    grid = [float(value) for value in models["logistic_regression"]["grid"]["C"]]
    if (
        not fraction.is_finite()
        or not 0 < fraction <= 1
        or not grid
        or any(not np.isfinite(value) or value <= 0 for value in grid)
    ):
        raise ValueError("The logistic grid or monthly review fraction is invalid")
    return models["random_seed"], grid, fraction


def review_metrics(cohort, scores, probabilities, fraction):
    """Pool positives and selected positives across the monthly review queues."""
    y = cohort.labels
    if (
        scores.shape != y.shape
        or probabilities.shape != y.shape
        or not np.isfinite(scores).all()
        or not np.isfinite(probabilities).all()
        or np.any((probabilities < 0) | (probabilities > 1))
    ):
        raise ValueError("Each outcome must have a finite score and valid probability")
    tie_break = np.asarray(
        [hashlib.sha256(loan.encode("utf-8")).hexdigest() for loan in cohort.loan_ids]
    )
    months = []
    for month in np.unique(cohort.months):
        positions = np.flatnonzero(cohort.months == month)
        slots = int(fraction * len(positions))
        order = np.lexsort(
            (cohort.loan_ids[positions], tie_break[positions], -scores[positions])
        )
        positives = int(y[positions].sum())
        selected_positives = int(y[positions[order[:slots]]].sum())
        months.append(
            {
                "as_of_month": str(month),
                "rows": len(positions),
                "positives": positives,
                "review_slots": slots,
                "selected_positives": selected_positives,
                "recall_at_5pct": selected_positives / positives if positives else None,
            }
        )
    positives = int(y.sum())
    selected = sum(month["review_slots"] for month in months)
    hits = sum(month["selected_positives"] for month in months)
    return {
        "review_slots": selected,
        "positives": positives,
        "selected_positives": hits,
        "recall_at_5pct": hits / positives if positives else None,
        "precision_at_5pct": hits / selected if selected else None,
        "average_precision": float(average_precision_score(y, scores))
        if positives
        else None,
        "brier_score": float(brier_score_loss(y, probabilities)),
        "months": months,
    }


def _fit_reference(train, tune, calibration, features, seed, grid, fraction):
    numeric = [
        index for index, kind in enumerate(features.values()) if kind == "numeric"
    ]
    categorical = [
        index for index, kind in enumerate(features.values()) if kind == "categorical"
    ]
    preprocessor = ColumnTransformer(
        [
            (
                "numeric",
                Pipeline(
                    [
                        (
                            "impute",
                            SimpleImputer(strategy="median", keep_empty_features=True),
                        ),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        (
                            "impute",
                            SimpleImputer(
                                strategy="constant", fill_value="__missing__"
                            ),
                        ),
                        ("encode", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical,
            ),
        ]
    )

    p0 = float(train.labels.mean())
    constant = np.full(len(tune.labels), p0)
    baseline = review_metrics(tune, constant, constant, fraction)

    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        x_train = preprocessor.fit_transform(train.predictors)
        x_tune = preprocessor.transform(tune.predictors)
        candidates = []
        models = []
        for c in grid:
            model = LogisticRegression(
                C=c,
                penalty="l2",
                solver="lbfgs",
                max_iter=1000,
                tol=1e-8,
                random_state=seed,
            ).fit(x_train, train.labels)
            metrics = review_metrics(
                tune,
                model.decision_function(x_tune),
                model.predict_proba(x_tune)[:, 1],
                fraction,
            )
            candidates.append({"C": c, **metrics})
            models.append(model)
        # max keeps the first grid entry when every metric ties.
        index = max(
            range(len(grid)),
            key=lambda i: (
                candidates[i]["recall_at_5pct"],
                candidates[i]["average_precision"],
                -candidates[i]["brier_score"],
            ),
        )
        reference = Pipeline([("preprocess", preprocessor), ("model", models[index])])
        margin = reference.decision_function(calibration.predictors).reshape(-1, 1)
        calibrator = LogisticRegression(
            penalty=None, solver="lbfgs", max_iter=1000, tol=1e-8, random_state=seed
        ).fit(margin, calibration.labels)
        raw_brier = brier_score_loss(
            calibration.labels, reference.predict_proba(calibration.predictors)[:, 1]
        )
        calibrated_brier = brier_score_loss(
            calibration.labels, calibrator.predict_proba(margin)[:, 1]
        )

    report = {
        "train_prevalence": p0,
        "selected_C": grid[index],
        "tune": {"constant": baseline, "logistic_regression": candidates[index]},
        "tune_grid": candidates,
        "calibration_fit": {
            "rows": len(calibration.labels),
            "positives": int(calibration.labels.sum()),
            "raw_brier_score": float(raw_brier),
            "calibrated_brier_score": float(calibrated_brier),
            "sigmoid_slope": float(calibrator.coef_[0, 0]),
            "sigmoid_intercept": float(calibrator.intercept_[0]),
        },
    }
    return reference, calibrator, report


def _verified_report(directory, identity):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if any(manifest.get(key) != value for key, value in identity.items()):
        raise ValueError(
            f"{directory} was built from different inputs. Choose another output directory"
        )
    for name in _OUTPUT_FILES:
        if manifest["files"].get(name) != file_sha256(directory / name):
            raise ValueError(f"{directory / name} does not match the run manifest")
    return json.loads((directory / "metrics.json").read_text(encoding="utf-8"))


def fit_logistic_baseline(
    input_dir: Path, protocol_path: Path, output_dir: Path
) -> dict:
    """Train and select the reference, then fit a sigmoid on its frozen margins."""
    protocol_bytes = protocol_path.read_bytes()
    protocol_hash = hashlib.sha256(protocol_bytes).hexdigest()
    protocol = yaml.safe_load(protocol_bytes)
    seed, grid, fraction = _read_settings(protocol)
    allowlist_bytes = _ALLOWLIST.read_bytes()
    allowlist_hash = hashlib.sha256(allowlist_bytes).hexdigest()
    allowlist = yaml.safe_load(allowlist_bytes)
    features = allowlist["features"]
    input_bytes = (input_dir / "manifest.json").read_bytes()
    input_manifest = json.loads(input_bytes)
    if (
        input_manifest.get("manifest_version") != 1
        or input_manifest.get("protocol_sha256") != protocol_hash
        or input_manifest.get("allowlist_sha256") != allowlist_hash
        or input_manifest.get("feature_schema_version")
        != allowlist["feature_schema_version"]
        or input_manifest.get("features") != list(features)
        or input_manifest.get("row_order") != ["as_of_month", "loan_id"]
    ):
        raise ValueError(
            "Model inputs must match the protocol and ordered feature allowlist"
        )
    with duckdb.connect(config={"threads": 1}) as connection:
        cohorts = {
            role: _read_partition(
                connection,
                input_dir,
                input_manifest,
                role,
                list(features),
                protocol["splits"]["windows"][role],
            )
            for role in DEVELOPMENT_SPLITS
        }
    ids = np.concatenate([cohort.loan_ids for cohort in cohorts.values()])
    if len(set(ids)) != len(ids):
        raise ValueError("Development model inputs have repeated loan IDs")

    lock = Path("uv.lock")
    identity = {
        "manifest_version": 1,
        "protocol_version": protocol["protocol_version"],
        "protocol_sha256": protocol_hash,
        "input_manifest_sha256": hashlib.sha256(input_bytes).hexdigest(),
        "allowlist_sha256": allowlist_hash,
        "implementation_sha256": file_sha256(Path(__file__)),
        "uv_lock_sha256": file_sha256(lock) if lock.is_file() else None,
        "python_version": platform.python_version(),
        "dependencies": {
            name: version(name)
            for name in (
                "duckdb",
                "joblib",
                "numpy",
                "scikit-learn",
                "scipy",
                "threadpoolctl",
            )
        },
        "random_seed": seed,
    }
    if output_dir.exists():
        report = _verified_report(output_dir, identity)
    else:
        try:
            reference, calibrator, report = _fit_reference(
                cohorts["train"],
                cohorts["tune"],
                cohorts["calibration"],
                features,
                seed,
                grid,
                fraction,
            )
        except ConvergenceWarning as error:
            raise ValueError(
                f"Logistic optimization did not converge: {error}"
            ) from error
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".fit-logistic-", dir=output_dir.parent) as temp:
            staged = Path(temp) / "output"
            staged.mkdir()
            joblib.dump(reference, staged / "logistic_pipeline.joblib", compress=3)
            joblib.dump(calibrator, staged / "sigmoid_calibrator.joblib", compress=3)
            (staged / "metrics.json").write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
            manifest = {
                **identity,
                "files": {name: file_sha256(staged / name) for name in _OUTPUT_FILES},
            }
            (staged / "manifest.json").write_text(
                json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            try:
                staged.rename(output_dir)
            except OSError:
                if not output_dir.exists():
                    raise
                report = _verified_report(output_dir, identity)

    return {
        "manifest": str(output_dir / "manifest.json"),
        "report": str(output_dir / "metrics.json"),
        "train_prevalence": report["train_prevalence"],
        "selected_C": report["selected_C"],
        "tune": {
            name: {key: value for key, value in metrics.items() if key != "months"}
            for name, metrics in report["tune"].items()
        },
        "calibration_fit": report["calibration_fit"],
    }
