"""Publish a verified Freddie Mac sample as a pair of Parquet tables."""

import hashlib
import json
from datetime import UTC, date, datetime
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Any
from zipfile import ZipFile, ZipInfo

import duckdb
import yaml

from credit_risk.freddie_mac import (
    SourceTable,
    load_freddie_mac_schema,
    read_freddie_mac_file,
)

_TABLES: tuple[SourceTable, ...] = ("origination", "performance_monthly")
_MANIFEST_NAME = "manifest.json"
_COMPRESSION = "zstd"


def ingest_freddie_mac_archive(
    archive_path: Path | None,
    output_dir: Path,
    source_config: Path,
    *,
    dataset_release: int | None = None,
    performance_cutoff: date | None = None,
    downloaded_at: datetime | None = None,
) -> dict[str, Any]:
    """Ingest a complete sample ZIP or reuse an identical verified output."""
    contract = yaml.safe_load(source_config.read_text(encoding="utf-8"))
    schema = load_freddie_mac_schema()
    try:
        pilot = contract["pilot"]
        source = contract["source"]
        schema_version = pilot["schema_version"]
        guide_release = source["guide"]["release"]
        expected_members = {
            table: pilot["expected_members"][table] for table in _TABLES
        }
        source_identity = {
            name: source[name] for name in ("provider", "dataset", "variant")
        }
        vintage = pilot["origination_vintage"]
        contract_version = contract["contract_version"]
        if archive_path is None:
            archive_path = source_config.parent / pilot["local_archive"]
        expected_origination_rows = pilot.get("expected_origination_rows")
    except (AttributeError, KeyError, TypeError) as error:
        raise ValueError(f"Invalid source contract in {source_config}") from error

    if (
        schema_version != schema["schema_version"]
        or guide_release != schema["guide_release"]
    ):
        raise ValueError("Source contract and packaged Freddie Mac schema disagree")
    if downloaded_at is not None and downloaded_at.utcoffset() is None:
        raise ValueError("The download timestamp must include a time-zone offset")

    with archive_path.open("rb") as archive_stream:
        inputs = {
            "manifest_version": 1,
            "source": source_identity,
            "source_contract_version": contract_version,
            "schema_version": schema_version,
            "schema_sha256": hashlib.sha256(
                _json_text(schema).encode("utf-8")
            ).hexdigest(),
            "guide_release": guide_release,
            "dataset_release": dataset_release,
            "origination_vintage": vintage,
            "performance_cutoff": (
                performance_cutoff.isoformat() if performance_cutoff else None
            ),
            "downloaded_at_utc": (
                downloaded_at.astimezone(UTC).isoformat() if downloaded_at else None
            ),
            "archive_name": archive_path.name,
            "archive_sha256": hashlib.file_digest(archive_stream, "sha256").hexdigest(),
            "expected_members": expected_members,
            "expected_origination_rows": expected_origination_rows,
            "parquet_writer": {
                "duckdb": duckdb.__version__,
                "compression": _COMPRESSION,
            },
        }
        if output_dir.exists():
            return _read_completed_output(output_dir, inputs)

        archive_stream.seek(0)
        with ZipFile(archive_stream) as sample:
            members = {
                table: _find_member(sample, expected_members[table])
                for table in _TABLES
            }
            output_dir.parent.mkdir(parents=True, exist_ok=True)
            # Keep the stage on the destination filesystem for one directory rename.
            with TemporaryDirectory(prefix=".ingest-", dir=output_dir.parent) as temp:
                work_dir = Path(temp)
                staged = work_dir / "output"
                staged.mkdir()
                tables, member_hashes = _write_tables(sample, members, work_dir, staged)
                origination_rows = tables["origination"]["rows"]
                if (
                    expected_origination_rows is not None
                    and origination_rows != expected_origination_rows
                ):
                    raise ValueError(
                        f"Expected {expected_origination_rows} origination rows, "
                        f"found {origination_rows}"
                    )

                manifest = {**inputs, "member_sha256": member_hashes, "tables": tables}
                (staged / _MANIFEST_NAME).write_text(
                    _json_text(manifest), encoding="utf-8", newline="\n"
                )
                try:
                    staged.rename(output_dir)
                except OSError:
                    # A concurrent run may have published while we were writing.
                    if output_dir.exists():
                        return _read_completed_output(output_dir, inputs)
                    raise
                return manifest


def _find_member(sample: ZipFile, expected_name: str) -> ZipInfo:
    matches = [
        member
        for member in sample.infolist()
        if not member.is_dir() and PurePosixPath(member.filename).name == expected_name
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one ZIP member named {expected_name}, found {len(matches)}"
        )
    return matches[0]


def _write_tables(
    sample: ZipFile,
    members: dict[SourceTable, ZipInfo],
    work_dir: Path,
    staged: Path,
) -> tuple[dict[SourceTable, dict[str, Any]], dict[str, str]]:
    tables = {}
    member_hashes = {}
    with duckdb.connect(
        config={"threads": 1, "preserve_insertion_order": True}
    ) as connection:
        for table, member in members.items():
            # Write to controlled local names instead of extracting ZIP paths.
            raw_path = work_dir / f"{table}.txt"
            digest = hashlib.sha256()
            with sample.open(member) as source, raw_path.open("wb") as extracted:
                while chunk := source.read(1024 * 1024):
                    digest.update(chunk)
                    extracted.write(chunk)
            member_hashes[member.filename] = digest.hexdigest()

            parquet = staged / f"{table}.parquet"
            try:
                relation = read_freddie_mac_file(connection, raw_path, table)
                relation.write_parquet(str(parquet), compression=_COMPRESSION)
                rows = (
                    connection.read_parquet(str(parquet))
                    .aggregate("count(*)")
                    .fetchone()[0]
                )
            except duckdb.Error as error:
                message = str(error).splitlines()[0]
                raise ValueError(f"{member.filename}: {message}") from error
            if rows == 0:
                raise ValueError(f"{member.filename} contains no data rows")
            tables[table] = {
                "source_member": member.filename,
                "rows": rows,
                "file": parquet.name,
                "sha256": file_sha256(parquet),
            }
    return tables, member_hashes


def read_ingestion_manifest(output_dir: Path) -> dict[str, Any]:
    """Load a completed ingestion manifest and verify both Parquet checksums."""
    error_message = f"Ingestion output is incomplete or invalid in {output_dir}"
    try:
        manifest = json.loads((output_dir / _MANIFEST_NAME).read_text(encoding="utf-8"))
        if manifest["manifest_version"] != 1 or not all(
            isinstance(manifest[key], str)
            for key in ("schema_version", "schema_sha256", "archive_sha256")
        ):
            raise ValueError(error_message)
        for table in _TABLES:
            parquet = output_dir / f"{table}.parquet"
            saved = manifest["tables"][table]
            if (
                saved["file"] != parquet.name
                or saved["rows"] < 1
                or saved["sha256"] != file_sha256(parquet)
                or saved["source_member"] not in manifest["member_sha256"]
            ):
                raise ValueError(error_message)
    except (KeyError, OSError, TypeError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(error_message) from error
    return manifest


def _read_completed_output(output_dir: Path, inputs: dict[str, Any]) -> dict[str, Any]:
    error_message = (
        f"Cannot reuse {output_dir}. Its manifest or Parquet files differ from this run. "
        "Choose a new --output-dir."
    )
    try:
        manifest = read_ingestion_manifest(output_dir)
    except ValueError as error:
        raise ValueError(error_message) from error
    if any(
        key not in manifest or manifest[key] != value for key, value in inputs.items()
    ):
        raise ValueError(error_message)
    return manifest


def file_sha256(path: Path) -> str:
    """Calculate a file's SHA-256 without loading it into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _json_text(value: dict[str, Any]) -> str:
    return json.dumps(value, indent=2, sort_keys=True) + "\n"
