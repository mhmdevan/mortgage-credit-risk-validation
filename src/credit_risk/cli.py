"""Command-line entry point for the mortgage credit risk project."""

import argparse
import csv
import json
from datetime import date, datetime
from pathlib import Path
from zipfile import BadZipFile
from zlib import error as ZlibError

import duckdb
import yaml

from credit_risk.data_quality import validate_freddie_mac_data
from credit_risk.development_report import write_development_report
from credit_risk.features import build_development_inputs
from credit_risk.ingestion import ingest_freddie_mac_archive
from credit_risk.outcome_audit import compare_outcome_review, prepare_outcome_audit
from credit_risk.outcomes import build_freddie_mac_outcomes, read_outcome_manifest
from credit_risk.quality_report import write_quality_report
from credit_risk.snapshots import build_freddie_mac_snapshots
from credit_risk.temporal_split import DEVELOPMENT_SPLITS, build_temporal_split


def _count_csv_records(path: Path) -> int:
    with path.open(encoding="utf-8", newline="") as stream:
        # A quoted newline belongs to its CSV record.
        rows = csv.reader(stream, strict=True)
        if not next(rows, None):
            raise ValueError(f"CSV header is missing in {path}")
        return sum(1 for row in rows if row)


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and run the requested command."""
    parser = argparse.ArgumentParser(
        prog="credit-risk",
        description="Mortgage delinquency model development and validation.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="Summarize the synthetic CSV fixture.")
    demo.add_argument(
        "--fixture-dir",
        type=Path,
        default=Path("tests/fixtures"),
        help="Directory containing the synthetic CSVs (default: tests/fixtures).",
    )
    ingest = commands.add_parser(
        "ingest", help="Convert a Freddie Mac sample ZIP to Parquet."
    )
    ingest.add_argument(
        "--archive", type=Path, help="Override the ZIP path in the source contract."
    )
    ingest.add_argument(
        "--source-config",
        type=Path,
        default=Path("source.yaml"),
        help="Freddie Mac source contract (default: source.yaml).",
    )
    ingest.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed"),
        help="Directory for the tables and manifest (default: data/processed).",
    )
    ingest.add_argument(
        "--dataset-release", type=int, help="Release number shown in Clarity."
    )
    ingest.add_argument(
        "--performance-cutoff",
        type=date.fromisoformat,
        help="Published performance cutoff in YYYY-MM-DD format.",
    )
    ingest.add_argument(
        "--downloaded-at",
        type=datetime.fromisoformat,
        help="Download timestamp in ISO 8601 format with a time-zone offset.",
    )
    validate = commands.add_parser(
        "validate-data",
        help="Check ingested rows and quarantine data-quality failures.",
    )
    validate.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data/processed"),
        help="Directory produced by ingest (default: data/processed).",
    )
    validate.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/validated"),
        help="Directory for validated tables and quarantine (default: data/validated).",
    )
    report = commands.add_parser(
        "report-data-quality", help="Summarize validated data in JSON and CSV."
    )
    report.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data/processed"),
        help="Directory produced by ingest (default: data/processed).",
    )
    report.add_argument(
        "--validated-dir",
        type=Path,
        default=Path("data/validated"),
        help="Directory produced by validate-data (default: data/validated).",
    )
    report.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/local/data_quality"),
        help="Directory for the report bundle (default: reports/local/data_quality).",
    )
    snapshots = commands.add_parser(
        "build-snapshots", help="Select the Freddie Mac early-life decision cohort."
    )
    snapshots.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data/validated"),
        help="Directory produced by validate-data (default: data/validated).",
    )
    snapshots.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/snapshots"),
        help="Directory for the cohort and eligibility audit (default: data/snapshots).",
    )
    outcomes = commands.add_parser(
        "build-outcomes", help="Label 12-month delinquency for eligible snapshots."
    )
    outcomes.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data/validated"),
        help="Directory produced by validate-data (default: data/validated).",
    )
    outcomes.add_argument(
        "--snapshots-dir",
        type=Path,
        default=Path("data/snapshots"),
        help="Directory produced by build-snapshots (default: data/snapshots).",
    )
    outcomes.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/outcomes"),
        help="Directory for the outcomes and manifest (default: data/outcomes).",
    )
    outcomes.add_argument(
        "--performance-cutoff",
        type=date.fromisoformat,
        help="Performance cutoff in YYYY-MM-DD format (default: last accepted report month).",
    )
    audit = commands.add_parser(
        "audit-outcomes",
        help="Prepare manual outcome review and summarize REO sensitivity.",
    )
    audit.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data/validated"),
        help="Directory produced by validate-data (default: data/validated).",
    )
    audit.add_argument(
        "--outcomes-dir",
        type=Path,
        default=Path("data/outcomes"),
        help="Directory produced by build-outcomes (default: data/outcomes).",
    )
    audit.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/local/outcome_audit"),
        help="Directory for the audit files (default: reports/local/outcome_audit).",
    )
    audit.add_argument(
        "--reviewed-csv", type=Path, help="Compare a filled review template by case ID."
    )
    split = commands.add_parser(
        "split", help="Build temporal assignments and a development-only label table."
    )
    split.add_argument(
        "--snapshots",
        type=Path,
        default=Path("data/snapshots/snapshots.parquet"),
        help="Snapshot Parquet or synthetic CSV.",
    )
    split.add_argument(
        "--outcomes",
        type=Path,
        default=Path("data/outcomes/outcomes.parquet"),
        help="Outcome Parquet or synthetic CSV.",
    )
    split.add_argument(
        "--protocol",
        type=Path,
        default=Path("config/experiment_protocol.yaml"),
        help="Versioned experiment protocol.",
    )
    split.add_argument(
        "--performance-cutoff",
        help="Last reporting month in YYYY-MM. Defaults to the verified outcome manifest.",
    )
    split.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/splits"),
        help="New directory for the temporal split bundle.",
    )
    features = commands.add_parser(
        "build-features", help="Build point-in-time predictors for a development split."
    )
    features.add_argument("--validated-dir", type=Path, default=Path("data/validated"))
    features.add_argument("--snapshots-dir", type=Path, default=Path("data/snapshots"))
    features.add_argument("--split-dir", type=Path, default=Path("data/splits"))
    features.add_argument("--split", choices=DEVELOPMENT_SPLITS, default="train")
    features.add_argument("--output-dir", type=Path, required=True)
    development = commands.add_parser(
        "report-development", help="Summarize development cohorts and model inputs."
    )
    development.add_argument("--split-dir", type=Path, default=Path("data/splits"))
    development.add_argument(
        "--features-dir", type=Path, default=Path("data/features/train")
    )
    development.add_argument(
        "--protocol", type=Path, default=Path("config/experiment_protocol.yaml")
    )
    development.add_argument(
        "--output-dir", type=Path, default=Path("reports/local/development")
    )
    logistic = commands.add_parser(
        "fit-logistic",
        help="Fit and calibrate the logistic reference on development data.",
    )
    logistic.add_argument("--input-dir", type=Path, default=Path("data/p3_development"))
    logistic.add_argument(
        "--protocol", type=Path, default=Path("config/experiment_protocol.yaml")
    )
    logistic.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/logistic_baseline")
    )
    catboost = commands.add_parser(
        "fit-catboost", help="Fit and calibrate the CatBoost challenger."
    )
    catboost.add_argument("--input-dir", type=Path, default=Path("data/p3_development"))
    catboost.add_argument(
        "--protocol", type=Path, default=Path("config/experiment_protocol.yaml")
    )
    catboost.add_argument("--output-dir", type=Path)
    catboost.add_argument(
        "--device",
        choices=("cpu", "gpu"),
        help="Override the protocol's CatBoost device.",
    )
    catboost.add_argument(
        "--gpu-device", type=int, default=0, help="Visible GPU index."
    )
    gpu_check = commands.add_parser(
        "check-catboost-gpu", help="Train a small CatBoost model on the chosen GPU."
    )
    gpu_check.add_argument(
        "--gpu-device", type=int, default=0, help="Visible GPU index."
    )
    freeze = commands.add_parser(
        "freeze-experiment",
        help="Verify and record the selected models before OOT evaluation.",
    )
    freeze.add_argument("--input-dir", type=Path, default=Path("data/p3_development"))
    freeze.add_argument(
        "--logistic-dir", type=Path, default=Path("artifacts/logistic_reference")
    )
    freeze.add_argument(
        "--catboost-dir", type=Path, default=Path("artifacts/catboost_challenger_gpu")
    )
    freeze.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/experiment_freeze")
    )
    oot = commands.add_parser(
        "prepare-oot",
        help="Prepare cohort keys and predictors for the 2024 OOT window.",
    )
    oot.add_argument(
        "--freeze", type=Path, default=Path("artifacts/experiment_freeze/manifest.json")
    )
    oot.add_argument("--output-dir", type=Path, default=Path("data/oot_2024"))
    oot_freeze = commands.add_parser(
        "freeze-oot", help="Record the 2024 OOT inputs and scoring revision for review."
    )
    oot_freeze.add_argument(
        "--freeze", type=Path, default=Path("artifacts/experiment_freeze/manifest.json")
    )
    oot_freeze.add_argument("--prepared-dir", type=Path, default=Path("data/oot_2024"))
    oot_freeze.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/oot_2024_review")
    )
    oot_evaluation = commands.add_parser(
        "evaluate-oot", help="Evaluate the frozen models using the reviewed OOT record."
    )
    oot_evaluation.add_argument("--reviewed", type=Path, required=True)
    oot_evaluation.add_argument(
        "--output-dir", type=Path, default=Path("reports/local/oot_2024")
    )
    args = parser.parse_args(argv)

    try:
        if args.command == "demo":
            summary = {
                "dataset": "synthetic",
                "origination_rows": _count_csv_records(
                    args.fixture_dir / "origination.csv"
                ),
                "performance_monthly_rows": _count_csv_records(
                    args.fixture_dir / "performance_monthly.csv"
                ),
            }
        elif args.command == "ingest":
            manifest = ingest_freddie_mac_archive(
                args.archive,
                args.output_dir,
                args.source_config,
                dataset_release=args.dataset_release,
                performance_cutoff=args.performance_cutoff,
                downloaded_at=args.downloaded_at,
            )
            summary = {
                "archive_sha256": manifest["archive_sha256"],
                "manifest": str(args.output_dir / "manifest.json"),
                "origination_rows": manifest["tables"]["origination"]["rows"],
                "performance_monthly_rows": manifest["tables"]["performance_monthly"][
                    "rows"
                ],
            }
        elif args.command == "validate-data":
            manifest = validate_freddie_mac_data(args.input_dir, args.output_dir)
            summary = {
                "manifest": str(args.output_dir / "manifest.json"),
                "tables": {
                    table: {
                        key: value for key, value in stats.items() if key != "files"
                    }
                    for table, stats in manifest["tables"].items()
                },
            }
        elif args.command == "report-data-quality":
            quality_report = write_quality_report(
                args.input_dir, args.validated_dir, args.output_dir
            )
            metrics = (
                "input_rows",
                "accepted_rows",
                "quarantined_rows",
                "exact_duplicates_removed",
                "distinct_loans",
                "first_month",
                "last_month",
            )
            summary = {
                "csv": str(args.output_dir / "data_quality.csv"),
                "json": str(args.output_dir / "data_quality.json"),
                "tables": {
                    table: {key: stats["total"][key] for key in metrics}
                    for table, stats in quality_report["tables"].items()
                },
            }
        elif args.command == "build-snapshots":
            manifest = build_freddie_mac_snapshots(args.input_dir, args.output_dir)
            summary = {
                "manifest": str(args.output_dir / "manifest.json"),
                "input_loans": manifest["input_loans"],
                "eligible_loans": manifest["eligible_loans"],
                "excluded_loans": manifest["excluded_loans"],
                "exclusion_reasons": manifest["exclusion_reasons"],
            }
        elif args.command == "build-outcomes":
            manifest = build_freddie_mac_outcomes(
                args.input_dir,
                args.snapshots_dir,
                args.output_dir,
                performance_cutoff=args.performance_cutoff,
            )
            summary = {
                "manifest": str(args.output_dir / "manifest.json"),
                "input_snapshots": manifest["input_snapshots"],
                "performance_cutoff_month": manifest["performance_cutoff_month"],
                "cutoff_source": manifest["cutoff_source"],
                "mature_snapshots": manifest["mature_snapshots"],
                "label_counts": manifest["label_counts"],
                "outcome_reasons": manifest["outcome_reasons"],
                "events_in_termination_month": manifest["events_in_termination_month"],
                "reo_snapshots": manifest["reo_snapshots"],
            }
        elif args.command == "split":
            cutoff = args.performance_cutoff
            if cutoff is None:
                if args.outcomes.name != "outcomes.parquet":
                    raise ValueError("Provide --performance-cutoff for custom outcomes")
                outcome_manifest = read_outcome_manifest(args.outcomes.parent)
                saved_cutoff = outcome_manifest.get("performance_cutoff_month")
                if not saved_cutoff:
                    raise ValueError("Outcome manifest has no performance cutoff")
                cutoff = saved_cutoff[:7]
            manifest = build_temporal_split(
                args.snapshots, args.outcomes, args.protocol, cutoff, args.output_dir
            )
            summary = {
                "manifest": str(args.output_dir / "manifest.json"),
                "performance_cutoff": manifest["performance_cutoff"],
                "assignment_sha256": manifest["assignment_sha256"],
                "outside_windows_rows": manifest["outside_windows_rows"],
                "split_counts": manifest["split_counts"],
            }
        elif args.command == "build-features":
            manifest = build_development_inputs(
                args.validated_dir,
                args.snapshots_dir,
                args.split_dir,
                args.split,
                args.output_dir,
            )
            summary = {
                "manifest": str(args.output_dir / "manifest.json"),
                "feature_schema_version": manifest["feature_schema_version"],
                "split": manifest["split"],
                "rows": manifest["rows"],
                "features": manifest["features"],
            }
        elif args.command == "report-development":
            manifest = write_development_report(
                args.split_dir, args.features_dir, args.protocol, args.output_dir
            )
            summary = {
                "manifest": str(args.output_dir / "manifest.json"),
                "splits": manifest["splits"],
                "outside_windows_rows": manifest["outside_windows_rows"],
                "feature_split": manifest["feature_split"],
                "feature_rows": manifest["feature_rows"],
                "feature_count": manifest["feature_count"],
            }
        elif args.command == "fit-logistic":
            from credit_risk.logistic_baseline import fit_logistic_baseline

            summary = fit_logistic_baseline(
                args.input_dir, args.protocol, args.output_dir
            )
        elif args.command == "fit-catboost":
            from credit_risk.catboost_challenger import fit_catboost_challenger

            summary = fit_catboost_challenger(
                args.input_dir,
                args.protocol,
                args.output_dir,
                device=args.device,
                gpu_device=args.gpu_device,
            )
        elif args.command == "check-catboost-gpu":
            from credit_risk.catboost_challenger import check_catboost_gpu

            summary = check_catboost_gpu(args.gpu_device)
        elif args.command == "freeze-experiment":
            from credit_risk.experiment_freeze import freeze_experiment

            summary = freeze_experiment(
                args.input_dir, args.logistic_dir, args.catboost_dir, args.output_dir
            )
        elif args.command == "prepare-oot":
            from credit_risk.oot_preparation import prepare_oot

            manifest = prepare_oot(args.freeze, args.output_dir)
            summary = {
                "manifest": str(args.output_dir / "manifest.json"),
                **{
                    key: manifest[key]
                    for key in (
                        "rows",
                        "monthly_rows",
                        "required_performance_cutoff",
                        "development_overlap_rows",
                        "freeze_sha256",
                    )
                },
            }
        elif args.command == "freeze-oot":
            from credit_risk.oot_evaluation import freeze_oot

            summary = freeze_oot(args.freeze, args.prepared_dir, args.output_dir)
        elif args.command == "evaluate-oot":
            from credit_risk.oot_evaluation import evaluate_oot

            summary = evaluate_oot(args.reviewed, args.output_dir)
        elif args.reviewed_csv:
            summary = compare_outcome_review(args.output_dir, args.reviewed_csv)
        else:
            manifest = prepare_outcome_audit(
                args.input_dir, args.outcomes_dir, args.output_dir
            )
            summary = {
                "manifest": str(args.output_dir / "manifest.json"),
                **{
                    key: manifest[key]
                    for key in (
                        "sample_labels",
                        "primary_labels",
                        "ra_labels",
                        "labels_changed",
                        "earlier_event_months",
                    )
                },
            }
    except duckdb.Error as error:
        parser.exit(1, f"{parser.prog}: {str(error).splitlines()[0]}\n")
    except (
        OSError,
        ValueError,
        csv.Error,
        BadZipFile,
        ZlibError,
        yaml.YAMLError,
    ) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")

    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0
