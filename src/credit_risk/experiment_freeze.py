"""Verify and record the selected development models before OOT evaluation."""

import hashlib
import json
import subprocess
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from credit_risk.ingestion import file_sha256
from credit_risk.model_development import choose_candidate
from credit_risk.temporal_split import DEVELOPMENT_SPLITS

_PROTOCOL = "config/experiment_protocol.yaml"
_AMENDMENT = "config/experiment_amendment.yaml"
_ALLOWLIST = "src/credit_risk/schemas/freddie_mac_origination_features_v1.yaml"
_OUTPUT_NAME = "manifest.json"
_REF_FILES = ("logistic_pipeline.joblib", "sigmoid_calibrator.joblib", "metrics.json")
_CAT_FILES = ("catboost_model.cbm", "sigmoid_calibrator.joblib", "metrics.json")


def _git(directory, *arguments):
    try:
        completed = subprocess.run(
            ["git", *arguments],
            cwd=directory,
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as error:
        raise ValueError(
            f"Git could not verify the freeze revision. {error.stderr.strip()}"
        ) from error
    return completed.stdout.strip()


def _revision(root):
    changes = _git(
        root,
        "status",
        "--porcelain",
        "--untracked-files=all",
        "--",
        "config",
        "src/credit_risk",
        "pyproject.toml",
        "uv.lock",
    )
    if changes:
        raise ValueError("Commit the experiment code and configuration before freezing")
    return _git(root, "rev-parse", "--verify", "HEAD")


def _manifest(directory):
    path = directory / "manifest.json"
    contents = path.read_bytes()
    value = json.loads(contents)
    if not isinstance(value, dict) or value.get("manifest_version") != 1:
        raise ValueError(f"Unsupported manifest at {path}")
    return value, hashlib.sha256(contents).hexdigest()


def _matches(manifest, expected, context):
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError(f"{context} does not match the freeze for {key}")


def _verify_files(directory, manifest, names):
    files = manifest.get("files", {})
    for name in names:
        if files.get(name) != file_sha256(directory / name):
            raise ValueError(f"{directory / name} does not match its saved checksum")
    return {name: files[name] for name in names}


def _path_in_record(root, path):
    path = path.resolve()
    if path.is_relative_to(root):
        return path.relative_to(root).as_posix()
    return path.as_posix()


def _trace_vintage(root, vintage, run_dir, protocol_hash):
    split_dir = run_dir / "splits"
    split, split_hash = _manifest(split_dir)
    _matches(split, {"protocol_sha256": protocol_hash}, split_dir)
    split_files = _verify_files(
        split_dir,
        split,
        ("splits.parquet", "development.parquet", "cohort_coverage.csv"),
    )

    source_dir = run_dir
    if vintage == 2018 and not (run_dir / "validated").exists():
        # The first pilot used the ingestion CLI's default paths.
        source_dir = run_dir.parent
    ingestion, ingestion_hash = _manifest(source_dir / "processed")
    validation, validation_hash = _manifest(source_dir / "validated")
    snapshots, snapshot_hash = _manifest(source_dir / "snapshots")
    outcomes, outcome_hash = _manifest(source_dir / "outcomes")
    _matches(ingestion, {"origination_vintage": vintage}, source_dir / "processed")
    origin = {
        "archive_sha256": ingestion["archive_sha256"],
        "schema_version": ingestion["schema_version"],
    }
    _matches(
        validation,
        {**origin, "input_manifest_sha256": ingestion_hash},
        source_dir / "validated",
    )
    eligible = {**origin, "validation_manifest_sha256": validation_hash}
    _matches(snapshots, eligible, source_dir / "snapshots")
    _matches(
        outcomes,
        {**eligible, "snapshot_manifest_sha256": snapshot_hash},
        source_dir / "outcomes",
    )
    _matches(
        split,
        {
            "snapshots_sha256": snapshots["files"]["snapshots.parquet"],
            "outcomes_sha256": outcomes["files"]["outcomes.parquet"],
            "performance_cutoff": outcomes["performance_cutoff_month"][:7],
            "horizon_months": outcomes["horizon_months"],
        },
        split_dir,
    )
    return {
        "vintage": vintage,
        "dataset_release": ingestion["dataset_release"],
        "guide_release": ingestion["guide_release"],
        "downloaded_at_utc": ingestion["downloaded_at_utc"],
        "archive_name": ingestion["archive_name"],
        "archive_sha256": ingestion["archive_sha256"],
        "member_sha256": ingestion["member_sha256"],
        "ingestion_manifest_sha256": ingestion_hash,
        "validation_manifest_sha256": validation_hash,
        "snapshot_manifest_sha256": snapshot_hash,
        "outcome_manifest_sha256": outcome_hash,
        "outcome_rules_version": outcomes["outcome_rules_version"],
        "performance_cutoff": split["performance_cutoff"],
        "split_manifest": _path_in_record(root, split_dir / "manifest.json"),
        "split_manifest_sha256": split_hash,
        "assignment_sha256": split["assignment_sha256"],
        "split_files": split_files,
    }


def _trace_development(root, bundle, protocol_hash):
    runs = {}
    for split in DEVELOPMENT_SPLITS:
        rows = 0
        for source in bundle["sources"][split]:
            vintage = source["vintage"]
            run_dir = root / "data" / f"p3_{vintage}"
            feature_dir = run_dir / "features" / split
            if (root / source["directory"]).resolve() != feature_dir.resolve():
                raise ValueError(
                    f"Unexpected development feature directory for {vintage} {split}"
                )
            features, digest = _manifest(feature_dir)
            if source["manifest_sha256"] != digest:
                raise ValueError(
                    f"{feature_dir} has changed since development inputs were combined"
                )
            if vintage not in runs:
                runs[vintage] = _trace_vintage(root, vintage, run_dir, protocol_hash)
            run = runs[vintage]
            _matches(
                features,
                {
                    "split": split,
                    "allowlist_sha256": bundle["allowlist_sha256"],
                    "features": bundle["features"],
                    "split_manifest_sha256": run["split_manifest_sha256"],
                    "validation_manifest_sha256": run["validation_manifest_sha256"],
                },
                feature_dir,
            )
            rows += features["rows"]
        if rows != bundle["splits"][split]["rows"] or not rows:
            raise ValueError(
                f"{split} source rows disagree with the combined development inputs"
            )
    return [runs[vintage] for vintage in sorted(runs)]


def _model_entry(root, directory, model_id, identity):
    is_reference = model_id == "logistic_regression"
    module = "logistic_baseline.py" if is_reference else "catboost_challenger.py"
    stored, digest = _manifest(directory)
    source = root / "src" / "credit_risk" / module
    _matches(
        stored, {**identity, "implementation_sha256": file_sha256(source)}, directory
    )
    model_files = _verify_files(
        directory, stored, _REF_FILES if is_reference else _CAT_FILES
    )
    report = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    candidates = report["tune_grid"]
    if not candidates:
        raise ValueError(f"{model_id} has no Tune candidates")
    chosen = candidates[choose_candidate(candidates)]
    tune = report["tune"]["logistic_regression"] if is_reference else report["tune"]
    selected = report["selected_C"] if is_reference else report["selected_params"]
    if chosen != tune or selected != chosen["C" if is_reference else "params"]:
        raise ValueError(f"{model_id} saved selection disagrees with its Tune grid")

    return (
        {
            "manifest": _path_in_record(root, directory / "manifest.json"),
            "manifest_sha256": digest,
            "files": model_files,
            "selected_params": {"C": selected} if is_reference else selected,
            "device": "CPU" if is_reference else stored["training"]["task_type"],
            "training": stored.get("training"),
            "missing_category": stored.get("missing_category"),
            "dependencies": stored["dependencies"],
            "python_version": stored["python_version"],
        },
        tune,
        report["calibration_fit"],
    )


def _tune_counts(tune, expected, fraction):
    month_counts = []
    for row in tune["months"]:
        count = row["rows"]
        slots = row["review_slots"]
        if slots != count * fraction[0] // fraction[1]:
            raise ValueError(
                "Tune review slots disagree with the monthly review budget"
            )
        month_counts.append((row["as_of_month"], count, row["positives"], slots))
    _matches(
        {
            "rows": sum(row[1] for row in month_counts),
            "positives": sum(row[2] for row in month_counts),
        },
        expected,
        "Tune month counts",
    )
    if tune["review_slots"] != sum(row[3] for row in month_counts):
        raise ValueError("Tune review slots disagree with the monthly totals")
    return month_counts


def _write_freeze(directory, record):
    path = directory / _OUTPUT_NAME
    if not directory.exists():
        directory.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".freeze-", dir=directory.parent) as temp:
            staged = Path(temp) / "output"
            staged.mkdir()
            (staged / _OUTPUT_NAME).write_text(
                json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8",
                newline="\n",
            )
            try:
                staged.rename(directory)
            except OSError:
                if not directory.exists():
                    raise
    if json.loads(path.read_text(encoding="utf-8")) != record:
        raise ValueError(f"{path} contains a different experiment freeze")
    return path


def freeze_experiment(
    input_dir: Path, logistic_dir: Path, catboost_dir: Path, output_dir: Path
):
    """Write the pre-OOT record for the verified model pair and its input lineage."""
    root = Path(_git(Path.cwd(), "rev-parse", "--show-toplevel")).resolve()
    commit = _revision(root)
    protocol_bytes = (root / _PROTOCOL).read_bytes()
    protocol = yaml.safe_load(protocol_bytes)
    protocol_hash = hashlib.sha256(protocol_bytes).hexdigest()
    amendment_path = root / _AMENDMENT
    amendment = yaml.safe_load(amendment_path.read_bytes())
    _matches(
        amendment,
        {
            "schema_version": 1,
            "base_protocol_version": protocol["protocol_version"],
            "base_protocol_sha256_lf": hashlib.sha256(
                protocol_bytes.replace(b"\r\n", b"\n")
            ).hexdigest(),
        },
        amendment_path,
    )
    allowlist_path = root / _ALLOWLIST
    allowlist = yaml.safe_load(allowlist_path.read_bytes())
    allowlist_hash = file_sha256(allowlist_path)
    development, development_hash = _manifest(root / input_dir)
    _matches(
        development,
        {
            "protocol_sha256": protocol_hash,
            "allowlist_sha256": allowlist_hash,
            "feature_schema_version": allowlist["feature_schema_version"],
            "features": list(allowlist["features"]),
            "row_order": ["as_of_month", "loan_id"],
        },
        input_dir,
    )
    development_files = _verify_files(
        root / input_dir,
        development,
        [
            f"{split}/{file}"
            for split in DEVELOPMENT_SPLITS
            for file in ("predictors.parquet", "targets.parquet")
        ],
    )
    runs = _trace_development(root, development, protocol_hash)

    identity = {
        "protocol_version": protocol["protocol_version"],
        "protocol_sha256": protocol_hash,
        "allowlist_sha256": allowlist_hash,
        "input_manifest_sha256": development_hash,
        "shared_implementation_sha256": file_sha256(
            root / "src/credit_risk/model_development.py"
        ),
        "uv_lock_sha256": file_sha256(root / "uv.lock"),
        "random_seed": protocol["models"]["random_seed"],
    }
    reference, reference_tune, ref_cal = _model_entry(
        root, root / logistic_dir, "logistic_regression", identity
    )
    challenger, challenger_tune, cat_cal = _model_entry(
        root,
        root / catboost_dir,
        "catboost",
        {
            **identity,
            "model_id": "catboost",
            "protocol_device": protocol["models"]["catboost"]["device"].upper(),
        },
    )
    if challenger["device"] != amendment["catboost_training_device"].upper():
        raise ValueError(
            "The CatBoost training device disagrees with the pre-OOT amendment"
        )
    _matches(
        challenger["dependencies"], reference["dependencies"], "Model dependencies"
    )
    _matches(
        challenger, {"python_version": reference["python_version"]}, "Model runtime"
    )
    calibration = development["splits"]["calibration"]
    _matches(ref_cal, calibration, "Logistic calibration")
    _matches(cat_cal, calibration, "CatBoost calibration")
    tune = development["splits"]["tune"]
    fraction = Decimal(str(protocol["review_policy"]["fraction"])).as_integer_ratio()
    if _tune_counts(reference_tune, tune, fraction) != _tune_counts(
        challenger_tune, tune, fraction
    ):
        raise ValueError("The model reports refer to different Tune cohorts")

    record = {
        "freeze_version": 1,
        "code_commit": commit,
        "protocol": {
            "path": _PROTOCOL,
            "version": protocol["protocol_version"],
            "sha256": protocol_hash,
        },
        "amendment": {
            "path": _AMENDMENT,
            "version": amendment["amendment_version"],
            "sha256": file_sha256(amendment_path),
        },
        "allowlist": {
            "path": _ALLOWLIST,
            "sha256": allowlist_hash,
            "features": development["features"],
        },
        "uv_lock_sha256": identity["uv_lock_sha256"],
        "random_seed": identity["random_seed"],
        "dataset_runs": runs,
        "development": {
            "manifest": _path_in_record(root, root / input_dir / "manifest.json"),
            "manifest_sha256": development_hash,
            "splits": development["splits"],
            "files": development_files,
        },
        "models": {"logistic_regression": reference, "catboost": challenger},
        "oot_window": protocol["splits"]["windows"]["oot"],
        "review_by": protocol["freeze"]["review_by"],
    }
    if _revision(root) != commit:
        raise ValueError("The experiment commit changed during the freeze")
    path = _write_freeze(root / output_dir, record)
    return {
        "manifest": _path_in_record(root, path),
        "freeze_sha256": file_sha256(path),
        "code_commit": commit,
        "protocol_version": protocol["protocol_version"],
        "amendment_version": amendment["amendment_version"],
        "development_vintages": [run["vintage"] for run in runs],
        "unrecorded_dataset_release_vintages": [
            run["vintage"] for run in runs if run["dataset_release"] is None
        ],
        "reference": reference["selected_params"],
        "challenger": {"device": challenger["device"], **challenger["selected_params"]},
        "oot_window": record["oot_window"],
    }
