"""Score one month and export its selected review queue in one run."""

import argparse
import json
from datetime import date
from pathlib import Path

import duckdb
import yaml

from credit_risk.monthly_review import _parse_month, score_monthly
from credit_risk.monthly_review_export import export_review_queue


def run_monthly_batch(
    prepared_dir: Path,
    freeze_path: Path,
    month: date,
    scored_root: Path,
    queue_root: Path,
) -> dict[str, str | int]:
    """Produce both audited artifacts for the same month and frozen model."""
    if month.day != 1:
        raise ValueError("The review month must start on its first day")
    month_key = month.isoformat()[:7]
    scored_dir = scored_root / month_key
    queue_dir = queue_root / month_key
    if scored_dir.resolve() == queue_dir.resolve():
        raise ValueError("Choose distinct roots for scored files and review queues")

    scored = score_monthly(prepared_dir, freeze_path, month, scored_dir)
    exported = export_review_queue(scored_dir, month, queue_dir)
    if (
        scored["as_of_month"],
        scored["rows"],
        scored["review_slots"],
        scored["model_version"],
    ) != (
        exported["as_of_month"],
        exported["scored_rows"],
        exported["exported_rows"],
        exported["model_version"],
    ):
        raise ValueError("Scoring and export describe different monthly review runs")
    return {
        "as_of_month": month_key,
        "scored_rows": scored["rows"],
        "review_slots": scored["review_slots"],
        "exported_rows": exported["exported_rows"],
        "model_version": scored["model_version"],
        "scores": scored["scores"],
        "score_manifest": scored["manifest"],
        "queue": exported["queue"],
        "queue_manifest": exported["manifest"],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--month", type=_parse_month, required=True)
    parser.add_argument("--prepared-dir", type=Path, default=Path("data/oot_2024"))
    parser.add_argument(
        "--freeze", type=Path, default=Path("artifacts/experiment_freeze/manifest.json")
    )
    parser.add_argument(
        "--scored-root", type=Path, default=Path("reports/local/monthly_review")
    )
    parser.add_argument(
        "--queue-root", type=Path, default=Path("reports/local/review_queue")
    )
    args = parser.parse_args(argv)
    try:
        result = run_monthly_batch(
            args.prepared_dir,
            args.freeze,
            args.month,
            args.scored_root,
            args.queue_root,
        )
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        duckdb.Error,
        yaml.YAMLError,
    ) as error:
        parser.exit(1, f"monthly-batch: {error}\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
