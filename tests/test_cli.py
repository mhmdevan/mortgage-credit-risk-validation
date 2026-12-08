import json
import subprocess
from pathlib import Path

FIXTURE_DIR = Path(__file__).parent / "fixtures"


def test_demo_reads_synthetic_fixture() -> None:
    result = subprocess.run(
        ["credit-risk", "demo", "--fixture-dir", str(FIXTURE_DIR)],
        capture_output=True,
        text=True,
        check=True,
    )

    assert json.loads(result.stdout) == {
        "dataset": "synthetic",
        "origination_rows": 9,
        "performance_monthly_rows": 107,
    }


def test_demo_reports_missing_input(tmp_path: Path) -> None:
    result = subprocess.run(
        ["credit-risk", "demo", "--fixture-dir", str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1
    assert "origination.csv" in result.stderr
    assert result.stdout == ""
