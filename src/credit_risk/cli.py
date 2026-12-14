"""Command-line entry point for the mortgage credit risk project."""

import argparse
import csv
import json
from datetime import date, datetime
from pathlib import Path
from zipfile import BadZipFile
from zlib import error as ZlibError

import yaml

from credit_risk.ingestion import ingest_freddie_mac_archive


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
        else:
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
    except (
        OSError,
        ValueError,
        csv.Error,
        BadZipFile,
        ZlibError,
        yaml.YAMLError,
    ) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")

    print(json.dumps(summary, indent=2))
    return 0
