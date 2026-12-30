"""Export the verified selection from a scored monthly review queue."""

import argparse
import csv
import json
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from credit_risk.experiment_freeze import _manifest, _matches, _verify_files
from credit_risk.ingestion import file_sha256
from credit_risk.monthly_review import _SCORES, _parse_month
from credit_risk.oot_metrics import REFERENCE

_QUEUE = "review_queue.csv"
_COLUMNS = (
    "loan_id",
    "as_of_month",
    "review_rank",
    "event_probability_12m",
    "model_version",
)


def _read_selection(path, month, rows, slots, model_version):
    with duckdb.connect(config={"threads": 1}) as connection:
        scored = connection.read_parquet(str(path), hive_partitioning=False)
        if set(scored.columns) != {*_COLUMNS, "selected_for_review"}:
            raise ValueError(
                "The score file columns differ from the monthly review schema"
            )
        scored.create("monthly_scores")
        counts = connection.execute(
            """
            WITH ranked AS (
                SELECT *, row_number() OVER (
                    ORDER BY event_probability_12m DESC, sha256(loan_id), loan_id
                ) AS expected_rank
                FROM monthly_scores
            )
            SELECT count(*), count(DISTINCT loan_id),
                   count(*) FILTER (WHERE selected_for_review),
                   count(*) FILTER (
                       WHERE loan_id IS NULL OR trim(loan_id) = ''
                          OR as_of_month IS DISTINCT FROM ?::DATE
                          OR model_version IS DISTINCT FROM ?
                          OR NOT coalesce(isfinite(event_probability_12m)
                                          AND event_probability_12m BETWEEN 0 AND 1, FALSE)
                          OR review_rank IS DISTINCT FROM expected_rank
                          OR selected_for_review IS DISTINCT FROM (expected_rank <= ?)
                   )
            FROM ranked
            """,
            [month, model_version, slots],
        ).fetchone()
        if counts != (rows, rows, slots, 0):
            raise ValueError(
                "Scores, ranks, or selection differ from the monthly manifest"
            )
        return connection.sql(
            """
            SELECT loan_id, as_of_month, review_rank, event_probability_12m, model_version
            FROM monthly_scores WHERE selected_for_review ORDER BY review_rank
            """
        ).fetchall()


def _spreadsheet_id(value):
    # Keep formula-like and numeric identifiers as text in the spreadsheet export.
    if (
        value.lstrip().startswith(("=", "+", "-", "@"))
        or value.startswith(("\t", "\r", "\n"))
        or value.isdecimal()
    ):
        return "'" + value
    return value


def _publish_queue(output_dir, records, identity):
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".review-queue-", dir=output_dir.parent) as temp:
        staged = Path(temp) / "output"
        staged.mkdir()
        csv_path = staged / _QUEUE
        with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(_COLUMNS)
            writer.writerows(
                (_spreadsheet_id(loan), month.isoformat(), rank, probability, version)
                for loan, month, rank, probability, version in records
            )
        record = {**identity, "files": {_QUEUE: file_sha256(csv_path)}}
        (staged / "manifest.json").write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        try:
            staged.rename(output_dir)
        except OSError:
            if not output_dir.exists():
                raise


def export_review_queue(scored_dir: Path, month: date, output_dir: Path):
    """Publish the ranked selection with the exact source artifact checksums."""
    source, source_digest = _manifest(scored_dir)
    month_key = month.isoformat()[:7]
    rows, slots = source["rows"], source["review_slots"]
    if type(rows) is not int or rows < 1 or type(slots) is not int:
        raise ValueError("The monthly manifest requires valid row and review counts")
    model_version = f"{REFERENCE}@{source['model_manifest_sha256']}"
    _matches(
        source,
        {
            "as_of_month": month_key,
            "model_version": model_version,
            "review_fraction": "0.05",
            "review_slots": rows // 20,
        },
        scored_dir,
    )
    hashes = _verify_files(scored_dir, source, (_SCORES,))
    identity = {
        "manifest_version": 1,
        "as_of_month": month_key,
        "scored_rows": rows,
        "exported_rows": slots,
        "model_version": model_version,
        "source_manifest_sha256": source_digest,
        "source_scores_sha256": hashes[_SCORES],
    }
    if not output_dir.exists():
        selected = _read_selection(
            scored_dir / _SCORES, month, rows, slots, model_version
        )
        _publish_queue(output_dir, selected, identity)

    saved, _ = _manifest(output_dir)
    _matches(saved, identity, output_dir)
    _verify_files(output_dir, saved, (_QUEUE,))
    return {
        "as_of_month": month_key,
        "scored_rows": rows,
        "exported_rows": slots,
        "model_version": model_version,
        "queue": str(output_dir / _QUEUE),
        "manifest": str(output_dir / "manifest.json"),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--month", type=_parse_month, required=True)
    parser.add_argument(
        "--scored-root", type=Path, default=Path("reports/local/monthly_review")
    )
    parser.add_argument(
        "--output-root", type=Path, default=Path("reports/local/review_queue")
    )
    args = parser.parse_args(argv)
    month_key = args.month.isoformat()[:7]
    try:
        result = export_review_queue(
            args.scored_root / month_key, args.month, args.output_root / month_key
        )
    except (OSError, ValueError, KeyError, TypeError, duckdb.Error) as error:
        parser.exit(1, f"review-queue: {error}\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
