import json
from datetime import date
from pathlib import Path
from shutil import copyfile
from zipfile import ZipFile

import duckdb
import pytest
import yaml

from credit_risk.cli import main
from credit_risk.data_quality import validate_freddie_mac_data
from credit_risk.ingestion import file_sha256, ingest_freddie_mac_archive
from credit_risk.snapshots import build_freddie_mac_snapshots

_ROOT = Path(__file__).resolve().parents[1]
_ALLOWLIST = "src/credit_risk/schemas/freddie_mac_origination_features_v1.yaml"


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _write_sample(root, year, loans, cutoff):
    path = root / "data" / "raw" / "freddie_mac" / f"sample_{year}.zip"
    path.parent.mkdir(parents=True, exist_ok=True)
    origination = []
    performance = []
    for loan, first in loans:
        score = 9999 if loan == 2 else 600 + loan
        origination.append(
            f"{score}|{first}|N|205302|01234|0|1|P|91|40|225000|90|4.125|"
            f"R|N|FRM|MA|SF|021|{loan:012d}|P|360|2|SYNTHETIC SELLER|N|||N|2|N|740"
        )
        fields = [""] * 35
        fields[:6] = [f"{loan:012d}", first, "224997.53", "00", "1", "359"]
        performance.append("|".join(fields))
    fields[1:4] = [cutoff, "193652.67", "03"]
    performance.append("|".join(fields))
    with ZipFile(path, "w") as archive:
        archive.writestr(f"sample_orig_{year}.txt", "\n".join(origination) + "\n")
        archive.writestr(f"sample_perf_{year}.txt", "\n".join(performance) + "\n")
    return path


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    paths = {
        "protocol": "config/experiment_protocol.yaml",
        "amendment": "config/experiment_amendment.yaml",
        "allowlist": _ALLOWLIST,
    }
    for path in (*paths.values(), "uv.lock"):
        destination = tmp_path / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        copyfile(_ROOT / path, destination)

    source = yaml.safe_load((_ROOT / "source.yaml").read_bytes())
    source["pilot"]["expected_origination_rows"] = 12
    (tmp_path / "source.yaml").write_text(yaml.safe_dump(source), encoding="utf-8")
    source["pilot"]["expected_origination_rows"] = 2
    historical_source = tmp_path / "historical.yaml"
    historical_source.write_text(yaml.safe_dump(source), encoding="utf-8")
    archive = _write_sample(tmp_path, 2018, [(1, "201811"), (2, "202401")], "202501")
    # Keep the first sample in the original pilot directories.
    data = tmp_path / "data"
    ingestion = ingest_freddie_mac_archive(
        archive, data / "processed", historical_source
    )
    validate_freddie_mac_data(data / "processed", data / "validated")
    build_freddie_mac_snapshots(data / "validated", data / "snapshots")

    split = data / "p3_2018" / "splits"
    split.mkdir(parents=True)
    with duckdb.connect() as connection:
        connection.sql(
            """
            SELECT * FROM (VALUES
                ('000000000001', DATE '2018-11-01', 'train'),
                ('000000000002', DATE '2024-01-01', 'oot')
            ) AS assignments(loan_id, as_of_month, split)
            """
        ).write_parquet(str(split / "splits.parquet"))
    _write_json(split / "manifest.json", {"manifest_version": 1})
    bundle = data / "p3_development" / "manifest.json"
    _write_json(
        bundle,
        {"sources": {"train": [{"vintage": 2018}], "tune": [], "calibration": []}},
    )
    freeze_path = tmp_path / "artifacts" / "experiment_freeze" / "manifest.json"
    _write_json(
        freeze_path,
        {
            "freeze_version": 1,
            **{
                name: {"path": path, "sha256": file_sha256(tmp_path / path)}
                for name, path in paths.items()
            },
            "allowlist": {
                "path": _ALLOWLIST,
                "sha256": file_sha256(tmp_path / _ALLOWLIST),
                "features": list(
                    yaml.safe_load((tmp_path / _ALLOWLIST).read_bytes())["features"]
                ),
            },
            "uv_lock_sha256": file_sha256(tmp_path / "uv.lock"),
            "oot_window": {"start": "2024-01", "end": "2024-12"},
            "development": {
                "manifest": bundle.relative_to(tmp_path).as_posix(),
                "manifest_sha256": file_sha256(bundle),
            },
            "dataset_runs": [
                {
                    "vintage": 2018,
                    "performance_cutoff": "2025-01",
                    "archive_sha256": ingestion["archive_sha256"],
                    "validation_manifest_sha256": file_sha256(
                        data / "validated" / "manifest.json"
                    ),
                    "snapshot_manifest_sha256": file_sha256(
                        data / "snapshots" / "manifest.json"
                    ),
                    "split_manifest": (split / "manifest.json")
                    .relative_to(tmp_path)
                    .as_posix(),
                    "split_manifest_sha256": file_sha256(split / "manifest.json"),
                    "split_files": {
                        "splits.parquet": file_sha256(split / "splits.parquet")
                    },
                }
            ],
        },
    )
    return tmp_path


@pytest.mark.parametrize("problem", [None, "overlap", "immature"])
def test_prepare_oot(project, capsys, problem):
    prior = [(10 + month, f"2023{month:02d}") for month in range(3, 13)]
    prior += [(1 if problem == "overlap" else 30, "202401"), (31, "202402")]
    current = [(100 + month, f"2024{month:02d}") for month in range(1, 13)]
    _write_sample(project, 2023, prior, "202502")
    _write_sample(
        project, 2024, current, "202511" if problem == "immature" else "202512"
    )
    output = project / "data" / "oot_2024"

    if problem:
        with pytest.raises(SystemExit) as failure:
            main(["prepare-oot"])
        assert failure.value.code == 1
        message = (
            "1 OOT loans overlap frozen development assignments"
            if problem == "overlap"
            else "Vintage 2024 needs performance through 2025-12"
        )
        assert message in capsys.readouterr().err
        assert not output.exists()
        if problem == "immature":
            _write_sample(project, 2024, current, "202512")
            assert main(["prepare-oot"]) == 0
            assert json.loads(capsys.readouterr().out)["rows"] == 15
        return

    assert main(["prepare-oot"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["rows"] == 15
    assert summary["development_overlap_rows"] == 0
    assert summary["required_performance_cutoff"] == "2025-12"
    assert summary["monthly_rows"] == {
        f"2024-{month:02d}": {1: 3, 2: 2}.get(month, 1) for month in range(1, 13)
    }

    manifest = json.loads((output / "manifest.json").read_bytes())
    assert [source["oot_rows"] for source in manifest["sources"]] == [1, 2, 12]
    assert sorted(path.name for path in output.iterdir()) == [
        "cohort.parquet",
        "manifest.json",
        "predictors.parquet",
    ]
    assert not list((project / "data").rglob("outcomes.parquet"))
    with duckdb.connect() as connection:
        cohort = connection.read_parquet(str(output / "cohort.parquet"))
        predictors = connection.read_parquet(str(output / "predictors.parquet"))
        keys = cohort.fetchall()
        assert keys[0] == ("000000000002", date(2024, 1, 1), 2018)
        assert predictors.columns == manifest["features"]
        assert [row[0] for row in predictors.project("credit_score").fetchall()] == [
            None if int(loan_id) == 2 else 600 + int(loan_id) for loan_id, _, _ in keys
        ]
    assert main(["prepare-oot"]) == 0
    assert json.loads(capsys.readouterr().out) == summary
