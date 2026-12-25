"""Verify the reviewed inputs and evaluate the frozen models on the 2024 cohort."""

import hashlib
import json
import platform
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostError
from threadpoolctl import threadpool_limits

from credit_risk.catboost_challenger import _MISSING_CATEGORY, _pool, _scores
from credit_risk.data_quality import read_validation_manifest
from credit_risk.experiment_freeze import (
    _CAT_FILES,
    _REF_FILES,
    _git,
    _manifest,
    _matches,
    _path_in_record,
    _revision,
    _verify_files,
    _write_freeze,
)
from credit_risk.ingestion import file_sha256
from credit_risk.model_development import Cohort, _review_fraction
from credit_risk.oot_metrics import (
    CHALLENGER,
    CONSTANT,
    REFERENCE,
    SLICE_BANDS,
    summarize_oot,
)
from credit_risk.oot_preparation import (
    _FILES,
    _NEW_VINTAGES,
    _read_freeze,
    _verify_frozen_file,
)
from credit_risk.outcomes import (
    _HORIZON_MONTHS,
    _OUTCOMES_FILE,
    build_freddie_mac_outcomes,
    read_outcome_manifest,
)
from credit_risk.snapshots import read_snapshot_manifest
from credit_risk.temporal_split import DEVELOPMENT_SPLITS, _parse_month

_RESULT_FILES = ("metrics.json", "predictions.parquet", "reliability.png")
_RULES_VERSION = 1


@dataclass(frozen=True)
class LockedOOT:
    root: Path
    prepared_dir: Path
    protocol: dict
    features: dict
    cohort: Cohort
    vintages: np.ndarray
    prevalence: float
    model_dirs: dict
    evidence: dict


def _verified_models(root, models):
    directories = {}
    for model, names in ((REFERENCE, _REF_FILES), (CHALLENGER, _CAT_FILES)):
        frozen = models[model]
        path = _verify_frozen_file(root / frozen["manifest"], frozen["manifest_sha256"])
        _verify_files(path.parent, frozen, names)
        if frozen["python_version"] != platform.python_version() or any(
            version(package) != saved
            for package, saved in frozen["dependencies"].items()
        ):
            raise ValueError(f"The runtime differs from the frozen {model} environment")
        directories[model] = path.parent
    if models[CHALLENGER]["missing_category"] != _MISSING_CATEGORY:
        raise ValueError("The CatBoost missing category differs from the frozen model")
    return directories


def _verified_sources(root, sources, dataset_runs):
    frozen_runs = {run["vintage"]: run for run in dataset_runs}
    source_years = [record["vintage"] for record in sources]
    if len(source_years) != len(set(source_years)) or set(source_years) != {
        *frozen_runs,
        *_NEW_VINTAGES,
    }:
        raise ValueError(
            "Prepared OOT vintages differ from the frozen and annual samples"
        )

    assignments = []
    quarantine = {}
    for record in sources:
        vintage = record["vintage"]
        directory = root / record["source_dir"]
        if vintage in frozen_runs:
            historical = frozen_runs[vintage]
            _matches(record, historical, f"Vintage {vintage}")
            if historical["outcome_rules_version"] != _RULES_VERSION:
                raise ValueError(f"Vintage {vintage} uses different outcome rules")
            plan = _verify_frozen_file(
                root / historical["split_manifest"], historical["split_manifest_sha256"]
            )
            assignments.append(
                str(
                    _verify_frozen_file(
                        plan.parent / "splits.parquet",
                        historical["split_files"]["splits.parquet"],
                    )
                )
            )
        for stage, name in (
            ("processed", "ingestion"),
            ("validated", "validation"),
            ("snapshots", "snapshot"),
        ):
            _verify_frozen_file(
                directory / stage / "manifest.json", record[f"{name}_manifest_sha256"]
            )
        if record["oot_rows"]:
            validation = read_validation_manifest(directory / "validated")
            snapshots = read_snapshot_manifest(directory / "snapshots")
            _matches(
                validation, {"archive_sha256": record["archive_sha256"]}, directory
            )
            _matches(
                snapshots,
                {"validation_manifest_sha256": record["validation_manifest_sha256"]},
                directory,
            )
            quarantine[str(vintage)] = {
                name: table["quarantined_rows"]
                for name, table in validation["tables"].items()
            }
    return assignments, quarantine


def _read_cohort(prepared_dir, manifest, features, assignments):
    with duckdb.connect(config={"threads": 1}) as connection:
        keys = connection.read_parquet(
            str(prepared_dir / "cohort.parquet"), file_row_number=True
        )
        if keys.columns != [
            "loan_id",
            "as_of_month",
            "origination_vintage",
            "file_row_number",
        ]:
            raise ValueError("OOT cohort keys differ from the prepared schema")
        keys.create_view("oot_keys")
        records = (
            keys.order("file_row_number")
            .project("loan_id, as_of_month, origination_vintage")
            .fetchall()
        )
        if not records or len(records) != manifest["rows"]:
            raise ValueError("OOT cohort row count differs from the prepared manifest")
        ids, dates, vintages = zip(*records, strict=True)
        if any(not isinstance(loan, str) or not loan.strip() for loan in ids) or len(
            set(ids)
        ) != len(ids):
            raise ValueError("OOT cohort has invalid or duplicate loan IDs")
        if any(month is None or month.day != 1 for month in dates) or records != sorted(
            records, key=lambda row: (row[1], row[0])
        ):
            raise ValueError(
                "OOT cohort dates or physical row order differ from the prepared contract"
            )
        monthly = dict(
            connection.sql(
                "SELECT strftime(as_of_month, '%Y-%m'), count(*) FROM oot_keys GROUP BY 1"
            ).fetchall()
        )
        planned = connection.execute(
            "SELECT strftime(m, '%Y-%m') FROM generate_series(?::DATE, ?::DATE, INTERVAL '1 month') cal(m)",
            [
                _parse_month(manifest["oot_window"][bound], bound)
                for bound in ("start", "end")
            ],
        ).fetchall()
        if monthly != manifest["monthly_rows"] or monthly.keys() != {
            month for (month,) in planned
        }:
            raise ValueError(
                "OOT monthly coverage differs from the locked window or manifest"
            )
        counts = dict(
            connection.sql(
                "SELECT origination_vintage, count(*) FROM oot_keys GROUP BY 1"
            ).fetchall()
        )
        expected = {
            source["vintage"]: source["oot_rows"]
            for source in manifest["sources"]
            if source["oot_rows"]
        }
        if counts != expected:
            raise ValueError(
                "OOT cohort vintages differ from the prepared source counts"
            )
        required = dict(
            connection.execute(
                "SELECT origination_vintage, (max(as_of_month) + ? * INTERVAL '1 month')::DATE FROM oot_keys GROUP BY 1",
                [_HORIZON_MONTHS],
            ).fetchall()
        )
        for source in manifest["sources"]:
            if (
                source["vintage"] in required
                and _parse_month(source["performance_cutoff"], "Performance cutoff")
                < required[source["vintage"]]
            ):
                raise ValueError(f"Vintage {source['vintage']} has immature OOT rows")
        (overlap,) = connection.execute(
            "SELECT count(*) FROM oot_keys SEMI JOIN ("
            "SELECT loan_id FROM read_parquet(?) WHERE split IN (?, ?, ?)"
            ") AS development USING (loan_id)",
            [assignments, *DEVELOPMENT_SPLITS],
        ).fetchone()
        if overlap:
            raise ValueError("OOT loan IDs overlap the frozen development assignments")
        items = connection.read_parquet(
            str(prepared_dir / "predictors.parquet"), file_row_number=True
        )
        if items.columns != [*features, "file_row_number"]:
            raise ValueError("OOT predictors differ from the frozen feature allowlist")
        matrix = np.asarray(
            items.order("file_row_number")
            .project("* EXCLUDE (file_row_number)")
            .fetchall(),
            dtype=object,
        )
    if matrix.shape != (len(ids), len(features)):
        raise ValueError("OOT predictors are not aligned with the cohort")
    matrix[np.equal(matrix, None)] = np.nan
    return Cohort(
        matrix,
        np.empty(0, dtype=np.int8),
        np.asarray(ids),
        np.asarray([m.isoformat()[:7] for m in dates]),
    ), np.asarray(vintages)


def _lock_inputs(freeze_path, prepared_dir):
    root = Path.cwd().resolve()
    revision = _revision(root)
    freeze, freeze_hash, protocol, allowlist = _read_freeze(root, freeze_path)
    _git(root, "merge-base", "--is-ancestor", freeze["code_commit"], revision)
    protected = (
        "docs/problem.md",
        "src/credit_risk/features.py",
        "src/credit_risk/snapshots.py",
        "src/credit_risk/outcomes.py",
        "src/credit_risk/logistic_baseline.py",
        "src/credit_risk/catboost_challenger.py",
        "src/credit_risk/model_development.py",
    )
    if _git(
        root, "diff", "--name-only", freeze["code_commit"], revision, "--", *protected
    ):
        raise ValueError(
            "Frozen outcome, feature or model code differs from the experiment freeze"
        )
    features = allowlist["features"]
    prepared, prepared_hash = _manifest(prepared_dir)
    _matches(
        prepared,
        {
            "freeze_sha256": freeze_hash,
            "oot_window": freeze["oot_window"],
            "horizon_months": _HORIZON_MONTHS,
            "features": list(features),
            "feature_schema_version": allowlist["feature_schema_version"],
            "allowlist_sha256": freeze["allowlist"]["sha256"],
            "row_order": ["as_of_month", "loan_id"],
            "development_overlap_rows": 0,
        },
        prepared_dir,
    )
    _verify_files(prepared_dir, prepared, _FILES)
    settings = protocol["uncertainty"]
    _matches(
        settings,
        {
            "method": "paired_bootstrap_within_snapshot_month",
            "interval": "percentile",
            "recompute_monthly_capacity_and_rank": True,
            "undefined_replicates": "drop_and_report",
        },
        "Bootstrap policy",
    )
    _matches(
        protocol["calibration"],
        {"promotion_score": "calibrated_probability"},
        "Scoring policy",
    )
    _review_fraction(protocol, REFERENCE)
    directories = _verified_models(root, freeze["models"])
    assignments, quarantine = _verified_sources(
        root, prepared["sources"], freeze["dataset_runs"]
    )
    cohort, vintages = _read_cohort(prepared_dir, prepared, features, assignments)
    train = freeze["development"]["splits"]["train"]
    if not 0 < train["positives"] < train["rows"]:
        raise ValueError("The frozen Train prevalence requires both classes")
    evidence = {
        "manifest_version": 1,
        "evaluation_code_commit": revision,
        "experiment_freeze": {
            "path": _path_in_record(root, freeze_path),
            "sha256": freeze_hash,
            "code_commit": freeze["code_commit"],
        },
        "prepared_oot": {
            "directory": _path_in_record(root, prepared_dir),
            "manifest_sha256": prepared_hash,
            **prepared,
        },
        "protocol": freeze["protocol"],
        "amendment": freeze["amendment"],
        "allowlist": freeze["allowlist"],
        "models": freeze["models"],
        "uv_lock_sha256": freeze["uv_lock_sha256"],
        "model_seed": freeze["random_seed"],
        "bootstrap": settings,
        "outcome_rules_version": _RULES_VERSION,
        "oot_source_quarantines": quarantine,
        "diagnostic_slice_bands": SLICE_BANDS,
        "review_by": protocol["freeze"]["review_by"],
    }
    return LockedOOT(
        root,
        prepared_dir,
        protocol,
        features,
        cohort,
        vintages,
        train["positives"] / train["rows"],
        directories,
        evidence,
    )


def freeze_oot(freeze_path: Path, prepared_dir: Path, output_dir: Path):
    """Record the evidence for the reviewers before OOT scoring or label extraction."""
    run = _lock_inputs(freeze_path, prepared_dir)
    path = _write_freeze(output_dir, run.evidence)
    return {
        "manifest": str(path),
        "manifest_sha256": file_sha256(path),
        "evaluation_code_commit": run.evidence["evaluation_code_commit"],
        "review_by": run.evidence["review_by"],
        "rows": len(run.cohort.loan_ids),
        "outcome_rules_version": _RULES_VERSION,
        "oot_source_quarantines": run.evidence["oot_source_quarantines"],
        "sources_without_release_id": [
            row["vintage"]
            for row in run.evidence["prepared_oot"]["sources"]
            if row["oot_rows"] and row["dataset_release"] is None
        ],
    }


def _read_outcomes(run, workspace):
    with duckdb.connect(config={"threads": 1}) as connection:
        connection.read_parquet(
            str(run.prepared_dir / "cohort.parquet"), file_row_number=True
        ).create_view("oot_keys")
        connection.execute(
            "CREATE TEMP TABLE labels (position BIGINT, label TINYINT, mature BOOLEAN, reason VARCHAR, reo BOOLEAN, early_payoff BOOLEAN)"
        )
        for source in run.evidence["prepared_oot"]["sources"]:
            if not source["oot_rows"]:
                continue
            directory = run.root / source["source_dir"]
            vintage = source["vintage"]
            cutoff = _parse_month(source["performance_cutoff"], "Performance cutoff")
            if "outcome_manifest_sha256" in source:
                outcome_dir = directory / "outcomes"
                _verify_frozen_file(
                    outcome_dir / "manifest.json", source["outcome_manifest_sha256"]
                )
                manifest = read_outcome_manifest(outcome_dir)
            else:
                outcome_dir = workspace / f"outcomes-{vintage}"
                manifest = build_freddie_mac_outcomes(
                    directory / "validated",
                    directory / "snapshots",
                    outcome_dir,
                    performance_cutoff=cutoff,
                )
            _matches(
                manifest,
                {
                    "snapshot_manifest_sha256": source["snapshot_manifest_sha256"],
                    "validation_manifest_sha256": source["validation_manifest_sha256"],
                    "outcome_rules_version": _RULES_VERSION,
                    "horizon_months": _HORIZON_MONTHS,
                    "performance_cutoff_month": cutoff.isoformat(),
                },
                outcome_dir,
            )
            connection.execute(
                """
                INSERT INTO labels
                SELECT k.file_row_number, o.label, o.horizon_mature, o.outcome_reason,
                       o.reo_month IS NOT NULL,
                       coalesce(o.label = 0 AND o.outcome_reason = 'voluntary_payoff'
                                AND o.termination_month < o.horizon_end_month, false)
                FROM oot_keys k JOIN read_parquet(?) o USING (loan_id, as_of_month)
                WHERE k.origination_vintage = ?
                """,
                [str(outcome_dir / _OUTCOMES_FILE), vintage],
            )
        records = connection.sql("SELECT * FROM labels ORDER BY position").fetchall()
    if len(records) != len(run.cohort.loan_ids) or any(
        row[0] != index or row[2] is not True or row[1] not in {0, 1, None}
        for index, row in enumerate(records)
    ):
        raise ValueError(
            "OOT outcomes must supply exactly one valid, mature row for every snapshot"
        )
    return (
        np.asarray(
            [-1 if row[1] is None else row[1] for row in records], dtype=np.int8
        ),
        np.asarray([row[3] for row in records]),
        np.asarray([row[4] for row in records], dtype=bool),
        np.asarray([row[5] for row in records], dtype=bool),
    )


def _predict(run):
    cohort = run.cohort
    model_paths = run.model_dirs
    results = {}
    with threadpool_limits(limits=1):
        reference = joblib.load(model_paths[REFERENCE] / "logistic_pipeline.joblib")
        try:
            challenger = CatBoostClassifier().load_model(
                str(model_paths[CHALLENGER] / "catboost_model.cbm")
            )
            margins, raw = _scores(challenger, _pool(cohort, run.features))
        except CatBoostError as error:
            raise ValueError(
                f"The frozen CatBoost model could not score OOT: {error}"
            ) from error
        for name, margin, probability in (
            (
                REFERENCE,
                reference.decision_function(cohort.predictors),
                reference.predict_proba(cohort.predictors)[:, 1],
            ),
            (CHALLENGER, margins, raw),
        ):
            if margin.shape != (len(cohort.loan_ids),) or not np.isfinite(margin).all():
                raise ValueError(f"{name} returned invalid or unpaired OOT margins")
            calibrator = joblib.load(model_paths[name] / "sigmoid_calibrator.joblib")
            results[name] = (
                probability,
                calibrator.predict_proba(margin.reshape(-1, 1))[:, 1],
            )
    for name, pair in results.items():
        for vector in pair:
            if (
                vector.shape != (len(cohort.loan_ids),)
                or not np.isfinite(vector).all()
                or np.any((vector < 0) | (vector > 1))
            ):
                raise ValueError(
                    f"{name} returned invalid or unpaired OOT probabilities"
                )
    baseline = np.full(len(cohort.loan_ids), run.prevalence)
    results[CONSTANT] = (baseline, baseline)
    return results


def _write_predictions(path, run, labels, reasons, scores, ranks):
    data = {
        "loan_id": run.cohort.loan_ids,
        "as_of_month": run.cohort.months,
        "origination_vintage": run.vintages,
        "label": labels,
        "outcome_reason": reasons,
    }
    for name, (raw, calibrated) in scores.items():
        data[f"{name}_raw"] = raw
        data[f"{name}_calibrated"] = calibrated
        data[f"{name}_rank"] = ranks[name][0]
        data[f"{name}_selected"] = ranks[name][1]
    rank_columns = ", ".join(
        f"nullif({name}_rank, 0) AS {name}_rank" for name in scores
    )
    excluded = ", ".join(f"{name}_rank" for name in scores)
    with duckdb.connect(config={"threads": 1}) as connection:
        connection.register("predictions", pd.DataFrame(data))
        connection.sql(
            f"SELECT loan_id, (as_of_month || '-01')::DATE AS as_of_month, "
            f"origination_vintage, nullif(label, -1) AS label, "
            f"* EXCLUDE (loan_id, as_of_month, origination_vintage, label, {excluded}), {rank_columns} "
            "FROM predictions ORDER BY as_of_month, loan_id"
        ).write_parquet(str(path), compression="zstd")


def _write_reliability(path, models):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10, 4.8), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 2, sharex=True, sharey=True)
    maximum = max(
        (
            value
            for name in (REFERENCE, CHALLENGER)
            for bins in models[name]["reliability"].values()
            for row in bins
            if row["rows"]
            for value in (row["mean_probability"], row["observed_rate"])
        ),
        default=0.1,
    )
    limit = min(1.0, max(0.01, 1.08 * maximum))
    for ax, kind in zip(axes, ("raw", "calibrated"), strict=True):
        ax.plot(
            [0, limit],
            [0, limit],
            color="0.55",
            linestyle="--",
            label="Perfect calibration",
        )
        for name, title in (
            (REFERENCE, "Logistic Regression"),
            (CHALLENGER, "CatBoost"),
        ):
            rows = [row for row in models[name]["reliability"][kind] if row["rows"]]
            ax.plot(
                [row["mean_probability"] for row in rows],
                [row["observed_rate"] for row in rows],
                marker="o",
                label=title,
            )
        ax.set(
            title=kind.capitalize(),
            xlabel="Mean predicted probability",
            xlim=(0, limit),
            ylim=(0, limit),
        )
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Observed event fraction")
    axes[0].legend(loc="best")
    figure.suptitle("2024 OOT calibration · known outcomes")
    figure.savefig(path, dpi=150)


def _summary(output_dir, expected):
    manifest, _ = _manifest(output_dir)
    _matches(manifest, expected, output_dir)
    _verify_files(output_dir, manifest, _RESULT_FILES)
    report = json.loads((output_dir / "metrics.json").read_bytes())
    models = report["primary"]["models"]
    return {
        "manifest": str(output_dir / "manifest.json"),
        "report": str(output_dir / "metrics.json"),
        "outcome_coverage": {
            key: value
            for key, value in report["outcome_coverage"].items()
            if key != "months"
        },
        "decision": report["decision"],
        "recall_delta": report["primary"]["recall_delta"],
        "recall_delta_interval": report["uncertainty"]["recall_delta_interval"],
        "valid_bootstrap_replicates": report["uncertainty"]["valid_replicates"],
        "models": {
            name: {
                key: models[name][key]
                for key in (
                    "review_slots",
                    "selected_positives",
                    "recall_at_5pct",
                    "average_precision",
                    "raw_brier",
                    "calibrated_brier",
                )
            }
            for name in (REFERENCE, CHALLENGER, CONSTANT)
        },
    }


def evaluate_oot(reviewed_path: Path, output_dir: Path):
    """Evaluate one reviewed OOT run and preserve its first complete result."""
    contents = reviewed_path.read_bytes()
    reviewed = json.loads(contents)
    try:
        freeze_path = Path(reviewed["experiment_freeze"]["path"])
        prepared_dir = Path(reviewed["prepared_oot"]["directory"])
    except (KeyError, TypeError) as error:
        raise ValueError(
            f"Expected a freeze-oot review manifest at {reviewed_path}"
        ) from error
    run = _lock_inputs(freeze_path, prepared_dir)
    if run.evidence != reviewed:
        raise ValueError(
            "The OOT inputs or evaluation code differ from the reviewed freeze"
        )
    identity = {
        "manifest_version": 1,
        "evaluation_code_commit": reviewed["evaluation_code_commit"],
        "reviewed_manifest_sha256": hashlib.sha256(contents).hexdigest(),
        "prepared_manifest_sha256": reviewed["prepared_oot"]["manifest_sha256"],
    }
    if output_dir.exists():
        return _summary(output_dir, identity)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".evaluate-oot-", dir=output_dir.parent) as temp:
        work = Path(temp)
        staged = work / "output"
        staged.mkdir()
        scores = _predict(run)
        labels, reasons, reo, early = _read_outcomes(run, work)
        cohort = Cohort(
            run.cohort.predictors, labels, run.cohort.loan_ids, run.cohort.months
        )
        report, ranks = summarize_oot(
            cohort,
            list(run.features),
            scores,
            reo,
            early,
            _review_fraction(run.protocol, REFERENCE),
            run.protocol,
        )
        report["guardrails"] = {
            "duplicate_analysis_keys": 0,
            "cross_split_loan_overlap": 0,
            "future_feature_violations": 0,
            "invalid_or_unpaired_predictions": 0,
            "all_oot_rows_mature": True,
        }
        _write_reliability(staged / "reliability.png", report["primary"]["models"])
        _write_predictions(
            staged / "predictions.parquet", run, labels, reasons, scores, ranks
        )
        (staged / "metrics.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        manifest = {
            **identity,
            "files": {name: file_sha256(staged / name) for name in _RESULT_FILES},
        }
        (staged / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        if _revision(run.root) != identity["evaluation_code_commit"]:
            raise ValueError("The evaluation code changed during the OOT run")
        try:
            staged.rename(output_dir)
        except OSError:
            if not output_dir.exists():
                raise
    return _summary(output_dir, identity)
