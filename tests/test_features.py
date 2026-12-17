from pathlib import Path

import duckdb
import pytest

from credit_risk.features import _write_inputs


def test_feature_assembly_rejects_origination_available_after_snapshot(tmp_path: Path):
    with duckdb.connect() as connection:
        connection.execute(
            """
            CREATE TABLE development_targets AS
            SELECT '1' AS loan_id, DATE '2018-11-01' AS as_of_month, 1 AS label;
            CREATE TABLE eligible_snapshots AS
            SELECT '1' AS loan_id, DATE '2018-11-01' AS as_of_month,
                   DATE '2018-12-01' AS first_payment_month;
            CREATE TABLE origination AS
            SELECT '1' AS loan_id, DATE '2018-12-01' AS first_payment_month,
                   700 AS credit_score;
            """
        )
        with pytest.raises(ValueError, match="origination available by that snapshot"):
            _write_inputs(connection, tmp_path, ["credit_score"], "o.credit_score")
        assert list(tmp_path.iterdir()) == []
