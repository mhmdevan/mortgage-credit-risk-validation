from datetime import date
from decimal import Decimal
from pathlib import Path

import duckdb
import pytest

from credit_risk.freddie_mac import load_freddie_mac_schema, read_freddie_mac_file


def _performance_fields(
    month: str, status: str, exit_code: str = "", exit_month: str = ""
) -> list[str]:
    fields = [""] * 35
    fields[:6] = ["000000000001", month, "224997.53", status, "1", "359"]
    fields[8:11] = [exit_code, exit_month, "4.125"]
    fields[13] = "-125.50"
    fields[25] = "999"
    fields[32:35] = ["7", "SYNTHETIC SERVICER", "45.50"]
    return fields


def test_origination_layout_preserves_identifiers_and_markers(tmp_path: Path) -> None:
    path = tmp_path / "sample_orig_2018.txt"
    row = (
        "9999|201803|9|204802|01234|0|1|P|91|999|225000|90|4.125|"
        "R|N|FRM|MA|SF|021|000000000001|P|360|2|SYNTHETIC SELLER|N|||N|7|N|9999"
    )
    path.write_text(row + "\n", encoding="utf-8")

    with duckdb.connect() as connection:
        loans = read_freddie_mac_file(connection, path, "origination")

        assert len(loans.columns) == 31
        assert loans.select(
            "loan_id, first_payment_month, maturity_month, msa_code, postal_code, "
            "original_upb, original_interest_rate, credit_score, original_dti, "
            "property_valuation_method, vantage_score_4"
        ).fetchone() == (
            "000000000001",
            date(2018, 3, 1),
            date(2048, 2, 1),
            "01234",
            "021",
            225000,
            Decimal("4.125"),
            9999,
            999,
            "7",
            9999,
        )


def test_performance_layout_preserves_padded_and_special_codes(
    tmp_path: Path,
) -> None:
    path = tmp_path / "sample_perf_2018.txt"
    rows = [
        _performance_fields("201803", "00"),
        _performance_fields("201804", "03"),
        _performance_fields("201805", "RA"),
        _performance_fields("201806", "XX", "01", "201806"),
    ]
    path.write_bytes("\r\n".join("|".join(row) for row in rows).encode("utf-8"))

    with duckdb.connect() as connection:
        history = read_freddie_mac_file(connection, path, "performance_monthly")

        assert len(history.columns) == 35
        assert history.order("reporting_month").select(
            "loan_id, reporting_month, delinquency_status, zero_balance_code, "
            "zero_balance_month"
        ).fetchall() == [
            ("000000000001", date(2018, 3, 1), "00", None, None),
            ("000000000001", date(2018, 4, 1), "03", None, None),
            ("000000000001", date(2018, 5, 1), "RA", None, None),
            ("000000000001", date(2018, 6, 1), "XX", "01", date(2018, 6, 1)),
        ]
        assert history.select(
            "current_actual_upb, mi_recoveries, estimated_ltv, "
            "mi_cancellation_indicator, servicer_name, bankruptcy_cramdown_costs"
        ).fetchone() == (
            Decimal("224997.53"),
            Decimal("-125.50"),
            999,
            "7",
            "SYNTHETIC SERVICER",
            Decimal("45.50"),
        )

    columns = load_freddie_mac_schema()["tables"]["performance_monthly"]
    assert columns[3]["missing_codes"] == ["XX"]
    assert columns[3]["special_codes"] == {"RA": "reo_acquisition"}


@pytest.mark.parametrize("month", ["20181", "201813"])
def test_rejects_malformed_reporting_month(tmp_path: Path, month: str) -> None:
    path = tmp_path / "sample_perf_2018.txt"
    path.write_text("|".join(_performance_fields(month, "00")) + "\n", encoding="utf-8")

    with (
        duckdb.connect() as connection,
        pytest.raises(duckdb.Error, match="YYYYMM|[Mm]onth out of range"),
    ):
        read_freddie_mac_file(connection, path, "performance_monthly").fetchall()


@pytest.mark.parametrize("width", [34, 36])
def test_rejects_rows_with_wrong_column_count(tmp_path: Path, width: int) -> None:
    path = tmp_path / "sample_perf_2018.txt"
    row = (_performance_fields("201803", "00") + ["unexpected"])[:width]
    path.write_text("|".join(row) + "\n", encoding="utf-8")

    with (
        duckdb.connect() as connection,
        pytest.raises(duckdb.InvalidInputException, match="Expected Number of Columns"),
    ):
        read_freddie_mac_file(connection, path, "performance_monthly").fetchall()
