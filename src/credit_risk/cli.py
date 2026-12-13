"""Command-line entry point for the mortgage credit risk project."""

import argparse
import csv
import json
from pathlib import Path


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
    commands = parser.add_subparsers(required=True)
    demo = commands.add_parser("demo", help="Summarize the synthetic CSV fixture.")
    demo.add_argument(
        "--fixture-dir",
        type=Path,
        default=Path("tests/fixtures"),
        help="Directory containing the synthetic CSVs (default: tests/fixtures).",
    )
    args = parser.parse_args(argv)

    try:
        summary = {
            "dataset": "synthetic",
            "origination_rows": _count_csv_records(
                args.fixture_dir / "origination.csv"
            ),
            "performance_monthly_rows": _count_csv_records(
                args.fixture_dir / "performance_monthly.csv"
            ),
        }
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")

    print(json.dumps(summary, indent=2))
    return 0
