import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import duckdb
import pytest
import yaml

ORIGINATION = "sample_orig_2018.txt"
PERFORMANCE = "sample_perf_2018.txt"


@pytest.fixture
def sample_project(tmp_path: Path) -> tuple[Path, dict[str, bytes]]:
    source_path = Path(__file__).resolve().parents[1] / "source.yaml"
    source = yaml.safe_load(source_path.read_text(encoding="utf-8"))
    source["pilot"]["expected_origination_rows"] = 2
    (tmp_path / "source.yaml").write_text(yaml.safe_dump(source), encoding="utf-8")

    loan_ids = ("000000000001", "000000000002")
    origination = [
        "740|201803|N|204802|01234|0|1|P|91|40|225000|90|4.125|"
        f"R|N|FRM|MA|SF|021|{loan_id}|P|360|2|SYNTHETIC SELLER|N|||N|2|N|740"
        for loan_id in loan_ids
    ]
    performance = []
    for loan_id, month, status in (
        (loan_ids[0], "201803", "00"),
        (loan_ids[0], "201804", "03"),
        (loan_ids[1], "201803", "XX"),
    ):
        fields = [""] * 35
        fields[:6] = [loan_id, month, "224997.53", status, "1", "359"]
        fields[33] = "SYNTHETIC SERVICER"
        performance.append("|".join(fields))

    members = {
        ORIGINATION: ("\n".join(origination) + "\n").encode(),
        PERFORMANCE: ("\n".join(performance) + "\n").encode(),
    }
    archive_path = tmp_path / source["pilot"]["local_archive"]
    archive_path.parent.mkdir(parents=True)
    _write_zip(archive_path, members)
    return archive_path, members


def _write_zip(path: Path, members: dict[str, bytes]) -> None:
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        for name, content in members.items():
            archive.writestr(name, content)


def _run_ingest(project: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["credit-risk", "ingest", *args],
        cwd=project,
        capture_output=True,
        text=True,
        check=False,
    )


def test_ingest_writes_reproducible_tables_and_manifest(
    tmp_path: Path, sample_project: tuple[Path, dict[str, bytes]]
) -> None:
    archive_path, members = sample_project
    provenance = (
        "--dataset-release",
        "48",
        "--performance-cutoff",
        "2026-06-30",
        "--downloaded-at",
        "2026-12-14T03:00:00+03:00",
    )
    result = _run_ingest(tmp_path, *provenance)
    assert result.returncode == 0, result.stderr
    summary = json.loads(result.stdout)
    assert summary["origination_rows"] == 2
    assert summary["performance_monthly_rows"] == 3

    output = tmp_path / "data" / "processed"
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == "freddie_mac_standard_48_v1"
    assert manifest["dataset_release"] == manifest["guide_release"] == 48
    assert manifest["performance_cutoff"] == "2026-06-30"
    assert manifest["downloaded_at_utc"] == "2026-12-14T00:00:00+00:00"
    assert (
        manifest["archive_sha256"]
        == hashlib.sha256(archive_path.read_bytes()).hexdigest()
    )
    assert manifest["member_sha256"] == {
        name: hashlib.sha256(payload).hexdigest() for name, payload in members.items()
    }

    with duckdb.connect() as connection:
        observed = connection.execute(
            """
            SELECT o.loan_id, p.reporting_month, p.delinquency_status
            FROM read_parquet(?) AS o
            JOIN read_parquet(?) AS p USING (loan_id)
            ORDER BY o.loan_id, p.reporting_month
            """,
            [
                str(output / "origination.parquet"),
                str(output / "performance_monthly.parquet"),
            ],
        ).fetchall()
    assert observed == [
        ("000000000001", date(2018, 3, 1), "00"),
        ("000000000001", date(2018, 4, 1), "03"),
        ("000000000002", date(2018, 3, 1), "XX"),
    ]

    rerun = _run_ingest(tmp_path, *provenance)
    assert rerun.returncode == 0, rerun.stderr
    assert json.loads(rerun.stdout) == summary
    replay = _run_ingest(tmp_path, *provenance, "--output-dir", "data/replay")
    assert replay.returncode == 0, replay.stderr
    for name in ("manifest.json", "origination.parquet", "performance_monthly.parquet"):
        assert (output / name).read_bytes() == (
            tmp_path / "data" / "replay" / name
        ).read_bytes()


@pytest.mark.parametrize(
    ("issue", "error"),
    [
        ("missing_member", f"{PERFORMANCE}, found 0"),
        ("duplicate_member", f"{PERFORMANCE}, found 2"),
        ("bad_performance_width", f"{PERFORMANCE}: Invalid Input Error"),
        ("short_origination", "Expected 2 origination rows, found 1"),
        ("truncated_zip", "File is not a zip file"),
    ],
)
def test_invalid_archive_never_publishes_output(
    tmp_path: Path,
    sample_project: tuple[Path, dict[str, bytes]],
    issue: str,
    error: str,
) -> None:
    archive_path, members = sample_project
    if issue == "missing_member":
        del members[PERFORMANCE]
    elif issue == "duplicate_member":
        members[f"another/{PERFORMANCE}"] = members[PERFORMANCE]
    elif issue == "bad_performance_width":
        members[PERFORMANCE] = b"000000000001|201803|00\n"
    elif issue == "short_origination":
        members[ORIGINATION] = members[ORIGINATION].splitlines()[0] + b"\n"
    _write_zip(archive_path, members)
    if issue == "truncated_zip":
        archive_path.write_bytes(archive_path.read_bytes()[:-40])

    result = _run_ingest(tmp_path)
    assert result.returncode == 1
    assert result.stdout == ""
    assert error in result.stderr
    assert not (tmp_path / "data" / "processed").exists()
    assert not list((tmp_path / "data").glob(".ingest-*"))


def test_concurrent_runs_and_corrupt_existing_output(
    tmp_path: Path, sample_project: tuple[Path, dict[str, bytes]]
) -> None:
    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(_run_ingest, (tmp_path, tmp_path)))
    assert all(result.returncode == 0 for result in results), [
        result.stderr for result in results
    ]
    assert results[0].stdout == results[1].stdout

    output = tmp_path / "data" / "processed"
    manifest = (output / "manifest.json").read_bytes()
    parquet = output / "performance_monthly.parquet"
    parquet.write_bytes(b"damaged")
    failed = _run_ingest(tmp_path)
    assert failed.returncode == 1
    assert "Cannot reuse" in failed.stderr
    assert (output / "manifest.json").read_bytes() == manifest
    assert parquet.read_bytes() == b"damaged"
