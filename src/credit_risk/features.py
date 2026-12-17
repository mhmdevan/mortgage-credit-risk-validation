"""Publish allowlisted origination predictors and separate development targets."""

import hashlib
import json
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import duckdb
import yaml

from credit_risk.data_quality import read_validation_manifest
from credit_risk.freddie_mac import load_freddie_mac_schema
from credit_risk.ingestion import file_sha256
from credit_risk.snapshots import SNAPSHOTS_FILE, read_snapshot_manifest
from credit_risk.temporal_split import read_development_split

_ALLOWLIST = files("credit_risk").joinpath(
    "schemas", "freddie_mac_origination_features_v1.yaml"
)
_TYPES = {"numeric": "DOUBLE", "categorical": "VARCHAR"}
_ORDER = "as_of_month, loan_id"


def _origination_projection(
    features: dict[str, str], source_columns: list[dict[str, Any]]
) -> str:
    sources = {column["name"]: column for column in source_columns}
    projection = []
    for name, kind in features.items():
        field = f'o."{name}"'
        missing_codes = sources[name].get("missing_codes", [])
        if missing_codes:
            literals = ", ".join(
                "'" + code.replace("'", "''") + "'" for code in missing_codes
            )
            field = f"CASE WHEN CAST({field} AS VARCHAR) NOT IN ({literals}) THEN {field} END"
        projection.append(f'CAST({field} AS {_TYPES[kind]}) AS "{name}"')
    return ", ".join(projection)


def _write_inputs(
    connection: duckdb.DuckDBPyConnection,
    output_dir: Path,
    names: list[str],
    projection: str,
) -> dict[str, Any]:
    connection.execute(
        f"""
        CREATE TEMP TABLE development_inputs AS
        SELECT d.loan_id, d.as_of_month, d.label, {projection}
        FROM development_targets AS d
        JOIN eligible_snapshots AS s USING (loan_id, as_of_month)
        JOIN origination AS o USING (loan_id)
        WHERE o.first_payment_month = s.first_payment_month
          AND o.first_payment_month <= d.as_of_month
        """
    )
    count, distinct_loans = connection.sql(
        "SELECT count(*), count(DISTINCT loan_id) FROM development_inputs"
    ).fetchone()
    if (
        count != distinct_loans
        or count
        != connection.sql("SELECT count(*) FROM development_targets").fetchone()[0]
    ):
        raise ValueError(
            "Each development target must match one eligible snapshot "
            "and one origination available by that snapshot"
        )

    predictors = output_dir / "predictors.parquet"
    targets = output_dir / "targets.parquet"
    predictor_columns = ", ".join(f'"{name}"' for name in names)
    connection.sql(
        f"SELECT {predictor_columns} FROM development_inputs ORDER BY {_ORDER}"
    ).write_parquet(str(predictors), compression="zstd")
    connection.sql(
        f"SELECT loan_id, as_of_month, label FROM development_inputs ORDER BY {_ORDER}"
    ).write_parquet(str(targets), compression="zstd")

    profile = {}
    for name in names:
        missing, distinct = connection.sql(
            f'SELECT count(*) - count("{name}"), count(DISTINCT "{name}") '
            "FROM development_inputs"
        ).fetchone()
        profile[name] = {"null_rows": missing, "distinct_non_null": distinct}
    return {
        "rows": count,
        "feature_profile": profile,
        "files": {path.name: file_sha256(path) for path in (predictors, targets)},
    }


def build_development_inputs(
    validated_dir: Path,
    snapshots_dir: Path,
    split_dir: Path,
    split: str,
    output_dir: Path,
) -> dict[str, Any]:
    """Build aligned predictors and targets for one allowed development role."""
    allowlist_bytes = _ALLOWLIST.read_bytes()
    allowlist = yaml.safe_load(allowlist_bytes)
    schema = load_freddie_mac_schema()
    schema_version = schema["schema_version"]
    features = allowlist["features"]
    origin_fields = schema["tables"]["origination"]
    if (
        allowlist["source_table"] != "origination"
        or allowlist["source_schema_version"] != schema_version
        or not features
        or not features.keys() <= {field["name"] for field in origin_fields}
        or not set(features.values()) <= _TYPES.keys()
        or {"loan_id", "first_payment_month", "maturity_month"} & features.keys()
    ):
        raise ValueError("Invalid versioned origination feature allowlist")

    validation = read_validation_manifest(validated_dir)
    snapshots = read_snapshot_manifest(snapshots_dir)
    validation_hash = file_sha256(validated_dir / "manifest.json")
    split_manifest_path = split_dir / "manifest.json"
    split_manifest_bytes = split_manifest_path.read_bytes()
    split_manifest = json.loads(split_manifest_bytes)
    if (
        validation["schema_version"] != schema_version
        or snapshots["schema_version"] != schema_version
        or snapshots["validation_manifest_sha256"] != validation_hash
        or split_manifest.get("snapshots_sha256") != snapshots["files"][SNAPSHOTS_FILE]
    ):
        raise ValueError(
            "Validated origination, snapshots and split must share one run"
        )
    if output_dir.exists():
        raise FileExistsError(f"Choose a new feature output directory: {output_dir}")

    names = list(features)
    projection = _origination_projection(features, origin_fields)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".features-", dir=output_dir.parent) as temp:
        staged = Path(temp) / "output"
        staged.mkdir()
        with duckdb.connect(config={"threads": 1}) as connection:
            read_development_split(connection, split_dir, split).project(
                "loan_id, as_of_month, label"
            ).create("development_targets")
            connection.read_parquet(str(snapshots_dir / SNAPSHOTS_FILE)).create_view(
                "eligible_snapshots"
            )
            origination = validation["tables"]["origination"]["files"]["accepted"]
            connection.read_parquet(
                str(validated_dir / origination["file"])
            ).create_view("origination")
            output = _write_inputs(connection, staged, names, projection)

        manifest = {
            "manifest_version": 1,
            "feature_schema_version": allowlist["feature_schema_version"],
            "allowlist_sha256": hashlib.sha256(allowlist_bytes).hexdigest(),
            "validation_manifest_sha256": validation_hash,
            "split_manifest_sha256": hashlib.sha256(split_manifest_bytes).hexdigest(),
            "split": split,
            "features": names,
            "row_order": ["as_of_month", "loan_id"],
            **output,
        }
        (staged / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        staged.rename(output_dir)
    return manifest
