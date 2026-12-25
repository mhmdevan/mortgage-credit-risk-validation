"""Summarize development cohorts and allowlisted predictor distributions."""

import csv
import json
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import duckdb
import yaml

from credit_risk.ingestion import file_sha256
from credit_risk.temporal_split import DEVELOPMENT_SPLITS, read_development_split

_COUNT_FIELDS = (
    "assigned_rows",
    "mature_rows",
    "immature_rows",
    "known_outcomes",
    "unknown_outcomes",
    "positives",
    "negatives",
    "review_slots",
)
_RATE_FIELDS = ("label_coverage_pct", "prevalence_pct")
_FEATURE_FIELDS = (
    "feature",
    "kind",
    "non_null_rows",
    "missing_rows",
    "missing_pct",
    "distinct_non_null",
    "minimum",
    "p05",
    "p25",
    "median",
    "p75",
    "p95",
    "maximum",
)
_LEVEL_FIELDS = ("feature", "level", "rows", "share_of_non_null_pct")


def write_development_report(
    split_dir: Path, features_dir: Path, protocol_path: Path, output_dir: Path
) -> dict[str, Any]:
    """Publish cohort and feature summaries from one verified development run."""
    split_bytes = (split_dir / "manifest.json").read_bytes()
    feature_bytes = (features_dir / "manifest.json").read_bytes()
    protocol_bytes = protocol_path.read_bytes()
    split_manifest = json.loads(split_bytes)
    feature_manifest = json.loads(feature_bytes)
    split_hash = sha256(split_bytes).hexdigest()
    feature_hash = sha256(feature_bytes).hexdigest()
    role = feature_manifest.get("split")
    if (
        split_manifest.get("manifest_version") != 1
        or feature_manifest.get("manifest_version") != 1
        or feature_manifest.get("split_manifest_sha256") != split_hash
        or role not in DEVELOPMENT_SPLITS
        or split_manifest.get("protocol_sha256") != sha256(protocol_bytes).hexdigest()
    ):
        raise ValueError(
            "Protocol, temporal splits, and development features must match"
        )

    review_policy = yaml.safe_load(protocol_bytes)["review_policy"]
    fraction = review_policy["fraction"]
    if (
        not isinstance(fraction, (float, int))
        or not 0 <= fraction <= 1
        or review_policy["capacity_rounding"] != "floor"
        or review_policy["group_by"] != "as_of_month"
    ):
        raise ValueError(
            "Development report requires a monthly review fraction with floor rounding"
        )

    coverage = _checked_file(split_dir, split_manifest, "cohort_coverage.csv")
    predictors = _checked_file(features_dir, feature_manifest, "predictors.parquet")
    _checked_file(features_dir, feature_manifest, "targets.parquet")
    if output_dir.exists():
        raise FileExistsError(
            f"Choose a new development report directory: {output_dir}"
        )

    with duckdb.connect(config={"threads": 1}) as connection:
        months, summary = _cohort_summary(
            connection, split_dir, coverage, Decimal(str(fraction))
        )
        for split, counts in summary.items():
            origin = split_manifest["split_counts"][split]
            if any(
                counts[field] != origin[field]
                for field in ("assigned_rows", "mature_rows")
            ):
                raise ValueError("Coverage does not match the split manifest")
        if feature_manifest.get("rows") != summary[role]["known_outcomes"]:
            raise ValueError("Feature row count does not match the development cohort")
        profiles, levels = _feature_summary(connection, predictors, feature_manifest)

    tables = {
        "monthly_development.csv": (
            ("split", "as_of_month", *_COUNT_FIELDS, *_RATE_FIELDS),
            months,
        ),
        "feature_summary.csv": (_FEATURE_FIELDS, profiles),
        "categorical_counts.csv": (_LEVEL_FIELDS, levels),
    }
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(
        prefix=".development-report-", dir=output_dir.parent
    ) as temp:
        staged = Path(temp) / "output"
        staged.mkdir()
        for name, (fields, rows) in tables.items():
            with (staged / name).open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)

        manifest = {
            "report_version": 1,
            "protocol_version": split_manifest["protocol_version"],
            "performance_cutoff": split_manifest["performance_cutoff"],
            "split_manifest_sha256": split_hash,
            "feature_manifest_sha256": feature_hash,
            "outside_windows_rows": split_manifest["outside_windows_rows"],
            "review_fraction": fraction,
            "splits": summary,
            "feature_split": role,
            "feature_rows": feature_manifest["rows"],
            "feature_count": len(profiles),
            "files": {name: file_sha256(staged / name) for name in tables},
        }
        (staged / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        staged.rename(output_dir)
    return manifest


def _checked_file(directory: Path, manifest: dict[str, Any], name: str) -> Path:
    path = directory / name
    if manifest.get("files", {}).get(name) != file_sha256(path):
        raise ValueError(f"{path} does not match its manifest")
    return path


def _cohort_summary(
    connection: duckdb.DuckDBPyConnection,
    split_dir: Path,
    coverage: Path,
    fraction: Decimal,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    labels = {}
    for split in DEVELOPMENT_SPLITS:
        observed = (
            read_development_split(connection, split_dir, split)
            .aggregate(
                "as_of_month, count(*) AS known, count_if(label = 1) AS positives, "
                "count_if(label = 0) AS negatives",
                group_expr="as_of_month",
            )
            .fetchall()
        )
        labels.update(
            ((split, month.isoformat()), (known, positives, negatives))
            for month, known, positives, negatives in observed
        )

    summary = {split: dict.fromkeys(_COUNT_FIELDS, 0) for split in DEVELOPMENT_SPLITS}
    months = []
    with coverage.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, strict=True):
            split = row["split"]
            if split not in DEVELOPMENT_SPLITS:
                continue
            month = row["as_of_month"]
            assigned = int(row["assigned_rows"])
            mature = int(row["mature_rows"])
            known = int(row["known_outcomes"])
            unknown = int(row["unknown_outcomes"])
            rows, positives, negatives = labels.pop((split, month), (0, 0, 0))
            if (
                not 0 <= known <= mature <= assigned
                or known != rows
                or known != positives + negatives
                or mature != known + unknown
            ):
                raise ValueError(f"Inconsistent label coverage for {split} in {month}")
            counts = {
                "assigned_rows": assigned,
                "mature_rows": mature,
                "immature_rows": assigned - mature,
                "known_outcomes": known,
                "unknown_outcomes": unknown,
                "positives": positives,
                "negatives": negatives,
                "review_slots": int(fraction * known),
            }
            months.append(
                {
                    "split": split,
                    "as_of_month": month,
                    **counts,
                    **_cohort_rates(counts),
                }
            )
            for field, value in counts.items():
                summary[split][field] += value
    if labels:
        raise ValueError("Development labels are missing from monthly coverage")
    return months, {
        split: {**counts, **_cohort_rates(counts)} for split, counts in summary.items()
    }


def _cohort_rates(counts: dict[str, int]) -> dict[str, float | None]:
    return {
        "label_coverage_pct": _percent(counts["known_outcomes"], counts["mature_rows"]),
        "prevalence_pct": _percent(counts["positives"], counts["known_outcomes"]),
    }


def _feature_summary(
    connection: duckdb.DuckDBPyConnection,
    path: Path,
    manifest: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    relation = connection.read_parquet(str(path))
    rows = manifest["rows"]
    if (
        relation.columns != manifest["features"]
        or relation.count("*").fetchone()[0] != rows
    ):
        raise ValueError(
            "Predictor columns or row count do not match the feature manifest"
        )

    relation.create_view("eda_predictors")
    profiles = []
    levels = []
    for name, dtype in zip(relation.columns, relation.types, strict=True):
        field = '"' + name.replace('"', '""') + '"'
        known, distinct = connection.sql(
            f"SELECT count({field}), count(DISTINCT {field}) FROM eda_predictors"
        ).fetchone()
        profile = {
            "feature": name,
            "non_null_rows": known,
            "missing_rows": rows - known,
            "missing_pct": _percent(rows - known, rows),
            "distinct_non_null": distinct,
        }
        if dtype == duckdb.sqltype("DOUBLE"):
            low, quantiles, high = connection.sql(
                f"SELECT min({field}), quantile_cont({field}, [0.05, 0.25, 0.5, 0.75, 0.95]), "
                f"max({field}) FROM eda_predictors"
            ).fetchone()
            profile.update(kind="numeric", minimum=low, maximum=high)
            profile.update(
                zip(
                    ("p05", "p25", "median", "p75", "p95"),
                    quantiles or [None] * 5,
                    strict=True,
                )
            )
        elif dtype == duckdb.sqltype("VARCHAR"):
            profile["kind"] = "categorical"
            for value, count in connection.sql(
                f"SELECT {field}, count(*) FROM eda_predictors WHERE {field} IS NOT NULL "
                "GROUP BY 1 ORDER BY 2 DESC, 1"
            ).fetchall():
                levels.append(
                    {
                        "feature": name,
                        "level": value,
                        "rows": count,
                        "share_of_non_null_pct": _percent(count, known),
                    }
                )
        else:
            raise ValueError(f"Unexpected predictor type for {name}: {dtype}")
        profiles.append(profile)
    return profiles, levels


def _percent(numerator: int, denominator: int) -> float | None:
    return round(100.0 * numerator / denominator, 4) if denominator else None
