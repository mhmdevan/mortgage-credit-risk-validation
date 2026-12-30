"""Replay the frozen review queue across all months in a prepared cohort."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import yaml

from credit_risk.experiment_freeze import _manifest, _matches, _verify_files
from credit_risk.ingestion import file_sha256
from credit_risk.monthly_review import _parse_month, score_monthly

_SUMMARY_NAME = "monthly_summary.csv"
_SUMMARY_COLUMNS = (
    "as_of_month",
    "rows",
    "review_slots",
    "mean_event_probability_12m",
    "mean_selected_event_probability_12m",
    "review_cutoff_probability_12m",
)


def _summarize_queue(connection, run):
    rows, selected, mean_score, mean_selected, cutoff = connection.execute(
        """
        SELECT count(*), count(*) FILTER (WHERE selected_for_review),
               avg(event_probability_12m),
               avg(event_probability_12m) FILTER (WHERE selected_for_review),
               min(event_probability_12m) FILTER (WHERE selected_for_review)
        FROM read_parquet(?)
        """,
        [run["scores"]],
    ).fetchone()
    if (rows, selected) != (run["rows"], run["review_slots"]):
        raise ValueError(
            f"Queue counts differ from the manifest for {run['as_of_month']}"
        )
    return {
        "as_of_month": run["as_of_month"],
        "rows": rows,
        "review_slots": selected,
        "mean_event_probability_12m": mean_score,
        "mean_selected_event_probability_12m": mean_selected,
        "review_cutoff_probability_12m": cutoff,
    }


def _publish_summary(directory, record):
    if not directory.exists():
        with TemporaryDirectory(
            prefix=".monthly-replay-", dir=directory.parent
        ) as temp:
            staged = Path(temp) / "output"
            staged.mkdir()
            summary_path = staged / _SUMMARY_NAME
            with summary_path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(
                    stream, fieldnames=_SUMMARY_COLUMNS, lineterminator="\n"
                )
                writer.writeheader()
                writer.writerows(
                    {key: month[key] for key in _SUMMARY_COLUMNS}
                    for month in record["monthly_series"]
                )
            manifest = {**record, "files": {_SUMMARY_NAME: file_sha256(summary_path)}}
            (staged / "manifest.json").write_text(
                json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8",
                newline="\n",
            )
            try:
                staged.rename(directory)
            except OSError:
                if not directory.exists():
                    raise

    saved, _ = _manifest(directory)
    _matches(saved, record, directory)
    _verify_files(directory, saved, (_SUMMARY_NAME,))


def replay_monthly(prepared_dir: Path, freeze_path: Path, output_root: Path):
    """Score or verify every prepared month, then save an aggregate report."""
    prepared, prepared_digest = _manifest(prepared_dir)
    planned = prepared.get("monthly_rows")
    if (
        not isinstance(planned, dict)
        or not planned
        or any(type(count) is not int or count < 1 for count in planned.values())
        or sum(planned.values()) != prepared["rows"]
    ):
        raise ValueError("The prepared manifest has invalid monthly row counts")
    months = [(key, _parse_month(key)) for key in sorted(planned)]
    freeze_digest = file_sha256(freeze_path)
    _matches(prepared, {"freeze_sha256": freeze_digest}, prepared_dir)
    identity = {
        "manifest_version": 1,
        "prepared_manifest_sha256": prepared_digest,
        "freeze_sha256": freeze_digest,
    }
    report_dir = output_root / "replay"
    if report_dir.exists():
        saved, _ = _manifest(report_dir)
        _matches(saved, identity, report_dir)
        _verify_files(report_dir, saved, (_SUMMARY_NAME,))

    series = []
    with duckdb.connect(config={"threads": 1}) as connection:
        for key, month in months:
            directory = output_root / key
            run = score_monthly(prepared_dir, freeze_path, month, directory)
            monthly_record, digest = _manifest(directory)
            _matches(
                monthly_record,
                {**identity, "as_of_month": key, "rows": planned[key]},
                directory,
            )
            series.append(
                {
                    **_summarize_queue(connection, run),
                    "monthly_manifest_sha256": digest,
                    "model_version": run["model_version"],
                }
            )
    model_versions = {month["model_version"] for month in series}
    if len(model_versions) != 1:
        raise ValueError("Monthly queues reference different model versions")

    record = {
        **identity,
        "model_version": model_versions.pop(),
        "months_completed": len(series),
        "first_month": series[0]["as_of_month"],
        "last_month": series[-1]["as_of_month"],
        "rows": sum(month["rows"] for month in series),
        "review_slots": sum(month["review_slots"] for month in series),
        "monthly_series": series,
    }
    _publish_summary(report_dir, record)
    return {
        **{
            key: record[key]
            for key in (
                "months_completed",
                "first_month",
                "last_month",
                "rows",
                "review_slots",
                "model_version",
            )
        },
        "summary": str(report_dir / _SUMMARY_NAME),
        "manifest": str(report_dir / "manifest.json"),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, default=Path("data/oot_2024"))
    parser.add_argument(
        "--freeze", type=Path, default=Path("artifacts/experiment_freeze/manifest.json")
    )
    parser.add_argument(
        "--output-root", type=Path, default=Path("reports/local/monthly_review")
    )
    args = parser.parse_args(argv)
    try:
        result = replay_monthly(args.prepared_dir, args.freeze, args.output_root)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        argparse.ArgumentTypeError,
        duckdb.Error,
        yaml.YAMLError,
    ) as error:
        parser.exit(1, f"monthly-replay: {error}\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
