"""Shared development input verification, review policy and run artifacts."""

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
import numpy as np
import yaml
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from threadpoolctl import threadpool_limits

from credit_risk.ingestion import file_sha256
from credit_risk.temporal_split import DEVELOPMENT_SPLITS

_ALLOWLIST = files("credit_risk").joinpath(
    "schemas", "freddie_mac_origination_features_v1.yaml"
)


@dataclass(frozen=True)
class Cohort:
    predictors: np.ndarray
    labels: np.ndarray
    loan_ids: np.ndarray
    months: np.ndarray


@dataclass(frozen=True)
class DevelopmentInputs:
    protocol: dict
    features: dict[str, str]
    cohorts: dict[str, Cohort]
    review_fraction: Decimal
    provenance: dict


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


def _review_fraction(protocol, model_id):
    models, policy, calibration = (
        protocol["models"],
        protocol["review_policy"],
        protocol["calibration"],
    )
    selection = [
        (item["metric"], item["direction"]) for item in models["tune_selection"]
    ]
    fraction = Decimal(str(policy["fraction"]))
    if (
        models["fit_split"] != "train"
        or models["tune_split"] != "tune"
        or models["refit_after_tuning"] is not False
        or selection
        != [
            ("recall_at_5pct", "max"),
            ("average_precision", "max"),
            ("brier_score", "min"),
            ("grid_order", "first"),
        ]
        or fraction != Decimal("0.05")
        or policy["group_by"] != "as_of_month"
        or policy["capacity_rounding"] != "floor"
        or policy["score_direction"] != "descending"
        or policy["tie_break"] != "sha256_of_utf8_loan_id_ascending"
        or policy["hash_collision_fallback"] != "loan_id_ascending"
        or calibration["fit_split"] != "calibration"
        or calibration["method"] != "sigmoid"
        or calibration["input_score"] != "raw_margin_for_positive_class"
        or model_id not in calibration["model_ids"]
    ):
        raise ValueError(f"The protocol does not specify supported {model_id} settings")
    return fraction


def load_development_inputs(input_dir: Path, protocol_path: Path, model_id: str):
    """Verify and read the three development roles in the recorded physical order."""
    protocol_bytes = protocol_path.read_bytes()
    protocol_hash = hashlib.sha256(protocol_bytes).hexdigest()
    protocol = yaml.safe_load(protocol_bytes)
    fraction = _review_fraction(protocol, model_id)
    allowlist_bytes = _ALLOWLIST.read_bytes()
    allowlist_hash = hashlib.sha256(allowlist_bytes).hexdigest()
    allowlist = yaml.safe_load(allowlist_bytes)
    features = allowlist["features"]
    input_bytes = (input_dir / "manifest.json").read_bytes()
    manifest = json.loads(input_bytes)
    if (
        manifest.get("manifest_version") != 1
        or manifest.get("protocol_sha256") != protocol_hash
        or manifest.get("allowlist_sha256") != allowlist_hash
        or manifest.get("feature_schema_version") != allowlist["feature_schema_version"]
        or manifest.get("features") != list(features)
        or manifest.get("row_order") != ["as_of_month", "loan_id"]
    ):
        raise ValueError(
            "Model inputs must match the protocol and ordered feature allowlist"
        )
    with duckdb.connect(config={"threads": 1}) as connection:
        cohorts = {
            role: _read_partition(
                connection,
                input_dir,
                manifest,
                role,
                list(features),
                protocol["splits"]["windows"][role],
            )
            for role in DEVELOPMENT_SPLITS
        }
    ids = np.concatenate([cohort.loan_ids for cohort in cohorts.values()])
    if len(set(ids)) != len(ids):
        raise ValueError("Development model inputs have repeated loan IDs")
    return DevelopmentInputs(
        protocol,
        features,
        cohorts,
        fraction,
        {
            "manifest_version": 1,
            "protocol_version": protocol["protocol_version"],
            "protocol_sha256": protocol_hash,
            "input_manifest_sha256": hashlib.sha256(input_bytes).hexdigest(),
            "allowlist_sha256": allowlist_hash,
            "random_seed": protocol["models"]["random_seed"],
        },
    )


def choose_candidate(candidates):
    # max retains the first grid entry when every metric ties.
    return max(
        range(len(candidates)),
        key=lambda index: (
            candidates[index]["recall_at_5pct"],
            candidates[index]["average_precision"],
            -candidates[index]["brier_score"],
        ),
    )


def fit_sigmoid(calibration, margins, probabilities, seed):
    """Fit the sigmoid to the frozen model's raw calibration margins."""
    margins = margins.reshape(-1, 1)
    try:
        with threadpool_limits(limits=1), warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            calibrator = LogisticRegression(
                penalty=None, solver="lbfgs", max_iter=1000, tol=1e-8, random_state=seed
            ).fit(margins, calibration.labels)
            calibrated = calibrator.predict_proba(margins)[:, 1]
    except ConvergenceWarning as error:
        raise ValueError(f"Sigmoid optimization did not converge: {error}") from error
    return calibrator, {
        "rows": len(calibration.labels),
        "positives": int(calibration.labels.sum()),
        "raw_brier_score": float(brier_score_loss(calibration.labels, probabilities)),
        "calibrated_brier_score": float(
            brier_score_loss(calibration.labels, calibrated)
        ),
        "sigmoid_slope": float(calibrator.coef_[0, 0]),
        "sigmoid_intercept": float(calibrator.intercept_[0]),
    }


def model_identity(inputs, implementation: Path, *, additional_dependencies=()):
    lock = Path("uv.lock")
    dependencies = (
        "duckdb",
        "joblib",
        "numpy",
        "scikit-learn",
        "scipy",
        "threadpoolctl",
        *additional_dependencies,
    )
    return {
        **inputs.provenance,
        "implementation_sha256": file_sha256(implementation),
        "shared_implementation_sha256": file_sha256(Path(__file__)),
        "uv_lock_sha256": file_sha256(lock) if lock.is_file() else None,
        "python_version": platform.python_version(),
        "dependencies": {name: version(name) for name in dependencies},
    }


def verified_report(directory, identity, model_files):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if any(manifest.get(key) != value for key, value in identity.items()):
        raise ValueError(
            f"{directory} was built from different inputs. Choose another output directory"
        )
    for name in (*model_files, "metrics.json"):
        if manifest["files"].get(name) != file_sha256(directory / name):
            raise ValueError(f"{directory / name} does not match the run manifest")
    return json.loads((directory / "metrics.json").read_text(encoding="utf-8"))


def publish_run(directory, identity, report, model_files, save_models):
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".fit-model-", dir=directory.parent) as temp:
        staged = Path(temp) / "output"
        staged.mkdir()
        save_models(staged)
        (staged / "metrics.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        manifest = {
            **identity,
            "files": {
                name: file_sha256(staged / name)
                for name in (*model_files, "metrics.json")
            },
        }
        (staged / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        try:
            staged.rename(directory)
        except OSError:
            if not directory.exists():
                raise
            return verified_report(directory, identity, model_files)
    return report
