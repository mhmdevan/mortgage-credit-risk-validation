"""Prepare the locked 2024 out-of-time cohort before constructing outcomes."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import yaml

from credit_risk.data_quality import (
    read_validation_manifest,
    validate_freddie_mac_data,
)
from credit_risk.experiment_freeze import _path_in_record, _verify_files
from credit_risk.features import _TYPES, _origination_projection
from credit_risk.freddie_mac import load_freddie_mac_schema
from credit_risk.ingestion import file_sha256, ingest_freddie_mac_archive
from credit_risk.snapshots import (
    SNAPSHOTS_FILE,
    build_freddie_mac_snapshots,
    read_snapshot_manifest,
)
from credit_risk.temporal_split import (
    DEVELOPMENT_SPLITS,
    _parse_month,
    _read_split_rules,
)

_NEW_VINTAGES = (2023, 2024)
_FILES = ("cohort.parquet", "predictors.parquet")
_PROVENANCE_FIELDS = (
    "dataset_release",
    "guide_release",
    "downloaded_at_utc",
    "archive_name",
    "archive_sha256",
    "member_sha256",
)


def _verify_frozen_file(path, checksum):
    if file_sha256(path) != checksum:
        raise ValueError(f"{path} differs from the pre-OOT freeze")
    return path


def _read_freeze(root, path):
    contents = path.read_bytes()
    freeze = json.loads(contents)
    try:
        if freeze["freeze_version"] != 1:
            raise ValueError(f"Unsupported pre-OOT freeze at {path}")
        configs = {}
        for name in ("protocol", "amendment", "allowlist"):
            entry = freeze[name]
            configs[name] = _verify_frozen_file(root / entry["path"], entry["sha256"])
        _verify_frozen_file(root / "uv.lock", freeze["uv_lock_sha256"])
        protocol = yaml.safe_load(configs["protocol"].read_bytes())
        allowlist = yaml.safe_load(configs["allowlist"].read_bytes())
        development = freeze["development"]
        bundle = json.loads(
            _verify_frozen_file(
                root / development["manifest"], development["manifest_sha256"]
            ).read_bytes()
        )
        vintages = [run["vintage"] for run in freeze["dataset_runs"]]
        if len(vintages) != len(set(vintages)) or set(vintages) != {
            source["vintage"]
            for split in DEVELOPMENT_SPLITS
            for source in bundle["sources"][split]
        }:
            raise ValueError("The frozen vintages disagree with the development inputs")
        if (
            freeze["oot_window"] != protocol["splits"]["windows"]["oot"]
            or list(allowlist["features"]) != freeze["allowlist"]["features"]
        ):
            raise ValueError(
                "The OOT window or feature allowlist disagrees with the freeze"
            )
    except (KeyError, TypeError) as error:
        raise ValueError(f"Invalid pre-OOT freeze at {path}") from error
    return freeze, hashlib.sha256(contents).hexdigest(), protocol, allowlist


def _add_source(connection, source_dir, vintage, validation, projection, bounds):
    origin_file = validation["tables"]["origination"]["files"]["accepted"]["file"]
    snapshot_file = str(source_dir / "snapshots" / SNAPSHOTS_FILE)
    (expected,) = connection.execute(
        "SELECT count(*) FROM read_parquet(?) WHERE as_of_month BETWEEN ? AND ?",
        [snapshot_file, *bounds],
    ).fetchone()
    (selected,) = connection.execute(
        f"""
        INSERT INTO oot_inputs
        SELECT s.loan_id, s.as_of_month, ?::SMALLINT AS origination_vintage,
               {projection}
        FROM read_parquet(?) AS s
        JOIN read_parquet(?) AS o USING (loan_id)
        WHERE s.as_of_month BETWEEN ? AND ?
          AND o.first_payment_month = s.first_payment_month
          AND o.first_payment_month <= s.as_of_month
        """,
        [vintage, snapshot_file, str(source_dir / "validated" / origin_file), *bounds],
    ).fetchone()
    if selected != expected:
        raise ValueError(
            f"Vintage {vintage} has OOT snapshots without matching origination"
        )
    return selected


def _new_source(root, vintage, archive, contract_path, connection):
    archive_hash = file_sha256(archive)
    source_dir = root / "data" / "oot_sources" / f"{vintage}-{archive_hash}"
    contract = yaml.safe_load((root / "source.yaml").read_bytes())
    contract["pilot"].update(
        origination_vintage=vintage,
        local_archive=archive.relative_to(root).as_posix(),
        expected_members={
            "origination": f"sample_orig_{vintage}.txt",
            "performance_monthly": f"sample_perf_{vintage}.txt",
        },
    )
    contract_path.write_text(yaml.safe_dump(contract), encoding="utf-8")
    ingestion = ingest_freddie_mac_archive(
        archive, source_dir / "processed", contract_path
    )
    if ingestion["archive_sha256"] != archive_hash:
        raise ValueError(f"{archive} changed while preparing the OOT source")
    validation = validate_freddie_mac_data(
        source_dir / "processed", source_dir / "validated"
    )
    build_freddie_mac_snapshots(source_dir / "validated", source_dir / "snapshots")
    performance_file = validation["tables"]["performance_monthly"]["files"]["accepted"][
        "file"
    ]
    (cutoff,) = connection.execute(
        "SELECT max(reporting_month) FROM read_parquet(?)",
        [str(source_dir / "validated" / performance_file)],
    ).fetchone()
    if cutoff is None:
        raise ValueError(
            f"Vintage {vintage} has no accepted performance reporting month"
        )
    trace = {
        "vintage": vintage,
        **{name: ingestion[name] for name in _PROVENANCE_FIELDS},
        **{
            f"{name}_manifest_sha256": file_sha256(
                source_dir / directory / "manifest.json"
            )
            for name, directory in (
                ("ingestion", "processed"),
                ("validation", "validated"),
                ("snapshot", "snapshots"),
            )
        },
        "performance_cutoff": cutoff.isoformat()[:7],
    }
    return source_dir, validation, trace


def _publish_bundle(output_dir, staged, manifest, connection):
    names = ", ".join(f'"{name}"' for name in manifest["features"])
    column_groups = ("loan_id, as_of_month, origination_vintage", names)
    if not output_dir.exists():
        for file, columns in zip(_FILES, column_groups, strict=True):
            connection.sql(
                f"SELECT {columns} FROM oot_inputs ORDER BY as_of_month, loan_id"
            ).write_parquet(str(staged / file), compression="zstd")
        manifest_path = staged / "manifest.json"
        manifest_path.write_text(
            json.dumps(
                {
                    **manifest,
                    "files": {file: file_sha256(staged / file) for file in _FILES},
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
            newline="\n",
        )
        try:
            staged.rename(output_dir)
        except OSError:
            if not output_dir.exists():
                raise

    saved = json.loads((output_dir / "manifest.json").read_bytes())
    if any(saved.get(key) != value for key, value in manifest.items()):
        raise ValueError(f"{output_dir} contains a different OOT preparation")
    _verify_files(output_dir, saved, _FILES)
    return saved


def prepare_oot(freeze_path: Path, output_dir: Path):
    """Publish aligned cohort keys and predictors using the frozen OOT window."""
    root = Path.cwd().resolve()
    freeze, freeze_hash, protocol, allowlist = _read_freeze(root, freeze_path)
    windows, horizon, _ = _read_split_rules(protocol)
    _, start, end = windows[-1]
    if (start.isoformat(), end.isoformat()) != ("2024-01-01", "2024-12-01"):
        raise ValueError(
            "The 2023 and 2024 samples are configured for January–December 2024 OOT"
        )
    archives = {
        year: root / "data" / "raw" / "freddie_mac" / f"sample_{year}.zip"
        for year in _NEW_VINTAGES
    }
    missing = [archive.name for archive in archives.values() if not archive.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing Freddie Mac sample ZIPs in data/raw/freddie_mac: {', '.join(missing)}"
        )

    features = allowlist["features"]
    schema = load_freddie_mac_schema()
    projection = _origination_projection(features, schema["tables"]["origination"])
    columns = ", ".join(f'"{name}" {_TYPES[kind]}' for name, kind in features.items())
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".oot-preparation-", dir=output_dir.parent) as temp:
        work_dir = Path(temp)
        staged = work_dir / "output"
        staged.mkdir()
        with duckdb.connect(config={"threads": 1}) as connection:
            connection.execute(
                "CREATE TEMP TABLE oot_inputs (loan_id VARCHAR, as_of_month DATE, "
                f"origination_vintage SMALLINT, {columns})"
            )
            traces = []
            assignments = []
            for run in freeze["dataset_runs"]:
                vintage = run["vintage"]
                split = _verify_frozen_file(
                    root / run["split_manifest"], run["split_manifest_sha256"]
                )
                assignment = _verify_frozen_file(
                    split.parent / "splits.parquet",
                    run["split_files"]["splits.parquet"],
                )
                assignments.append(str(assignment))
                directory = split.parent.parent
                if vintage == 2018 and not (directory / "validated").exists():
                    directory = directory.parent
                for stage, name in (
                    ("validated", "validation"),
                    ("snapshots", "snapshot"),
                ):
                    _verify_frozen_file(
                        directory / stage / "manifest.json",
                        run[f"{name}_manifest_sha256"],
                    )
                validation = read_validation_manifest(directory / "validated")
                read_snapshot_manifest(directory / "snapshots")
                selected = _add_source(
                    connection, directory, vintage, validation, projection, (start, end)
                )
                traces.append(
                    {
                        **run,
                        "source_dir": _path_in_record(root, directory),
                        "oot_rows": selected,
                    }
                )

            for vintage, archive in archives.items():
                directory, validation, trace = _new_source(
                    root, vintage, archive, work_dir / "source.yaml", connection
                )
                selected = _add_source(
                    connection, directory, vintage, validation, projection, (start, end)
                )
                traces.append(
                    {
                        **trace,
                        "source_dir": _path_in_record(root, directory),
                        "oot_rows": selected,
                    }
                )

            rows, distinct_loans = connection.sql(
                "SELECT count(*), count(DISTINCT loan_id) FROM oot_inputs"
            ).fetchone()
            if rows != distinct_loans:
                raise ValueError("The combined OOT cohort contains duplicate loan IDs")
            (overlap,) = connection.execute(
                """
                SELECT count(*) FROM oot_inputs SEMI JOIN (
                    SELECT loan_id FROM read_parquet(?) WHERE split IN (?, ?, ?)
                ) AS development USING (loan_id)
                """,
                [assignments, *DEVELOPMENT_SPLITS],
            ).fetchone()
            if overlap:
                raise ValueError(
                    f"{overlap} OOT loans overlap frozen development assignments"
                )
            monthly = connection.execute(
                """
                SELECT strftime(month, '%Y-%m'), count(o.loan_id)
                FROM generate_series(?::DATE, ?::DATE, INTERVAL '1 month') AS calendar(month)
                LEFT JOIN oot_inputs AS o ON o.as_of_month = calendar.month
                GROUP BY month ORDER BY month
                """,
                [start, end],
            ).fetchall()
            empty_months = [month for month, count in monthly if count == 0]
            if empty_months:
                raise ValueError(
                    f"No eligible OOT snapshots in {', '.join(empty_months)}"
                )
            required_by_vintage = dict(
                connection.execute(
                    "SELECT origination_vintage, (max(as_of_month) + ? * INTERVAL '1 month')::DATE "
                    "FROM oot_inputs GROUP BY origination_vintage",
                    [horizon],
                ).fetchall()
            )
            for trace in traces:
                needed = required_by_vintage.get(trace["vintage"])
                cutoff = _parse_month(trace["performance_cutoff"], "Performance cutoff")
                if needed is not None and cutoff < needed:
                    raise ValueError(
                        f"Vintage {trace['vintage']} needs performance through {needed:%Y-%m}"
                    )
            (required,) = connection.execute(
                "SELECT strftime(?::DATE + ? * INTERVAL '1 month', '%Y-%m')",
                [end, horizon],
            ).fetchone()
            manifest = {
                "manifest_version": 1,
                "freeze_sha256": freeze_hash,
                "oot_window": freeze["oot_window"],
                "required_performance_cutoff": required,
                "horizon_months": horizon,
                "features": list(features),
                "feature_schema_version": allowlist["feature_schema_version"],
                "allowlist_sha256": freeze["allowlist"]["sha256"],
                "row_order": ["as_of_month", "loan_id"],
                "rows": rows,
                "monthly_rows": dict(monthly),
                "development_overlap_rows": overlap,
                "sources": traces,
            }
            return _publish_bundle(output_dir, staged, manifest, connection)
