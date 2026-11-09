
import json

import pandas as pd
import pytest

from data_pipeline.load import load_outputs


@pytest.fixture
def sample_daily_summary():
    return pd.DataFrame(
        {
            "pickup_date": pd.to_datetime(
                ["2025-01-01", "2025-01-02"]
            ),
            "trip_count": [100, 120],
            "daily_total_amount": [2500.50, 3100.75],
        }
    )


@pytest.fixture
def sample_audit():
    return {
        "source_rows": 220,
        "reporting_period_rows": 220,
        "excluded_outside_period_rows": 0,
        "positive_duration_rows": 218,
        "negative_duration_rows": 1,
        "zero_duration_rows": 1,
        "daily_output_rows": 2,
        "reporting_period_total_amount": 5601.25,
    }


def test_load_outputs_creates_both_files(
    tmp_path,
    sample_daily_summary,
    sample_audit,
):
    paths = load_outputs(
        sample_daily_summary,
        sample_audit,
        tmp_path,
    )

    assert paths["daily_summary"].exists()
    assert paths["audit"].exists()


def test_parquet_output_can_be_read_back(
    tmp_path,
    sample_daily_summary,
    sample_audit,
):
    paths = load_outputs(
        sample_daily_summary,
        sample_audit,
        tmp_path,
    )

    loaded = pd.read_parquet(paths["daily_summary"])

    pd.testing.assert_frame_equal(
        loaded,
        sample_daily_summary,
    )


def test_json_audit_can_be_read_back(
    tmp_path,
    sample_daily_summary,
    sample_audit,
):
    paths = load_outputs(
        sample_daily_summary,
        sample_audit,
        tmp_path,
    )

    with paths["audit"].open("r", encoding="utf-8") as file:
        loaded_audit = json.load(file)

    assert loaded_audit == sample_audit


def test_empty_summary_is_rejected(
    tmp_path,
    sample_audit,
):
    empty_summary = pd.DataFrame(
        columns=[
            "pickup_date",
            "trip_count",
            "daily_total_amount",
        ]
    )

    with pytest.raises(ValueError, match="empty daily summary"):
        load_outputs(
            empty_summary,
            sample_audit,
            tmp_path,
        )


def test_duplicate_dates_are_rejected(
    tmp_path,
    sample_audit,
):
    duplicate_summary = pd.DataFrame(
        {
            "pickup_date": pd.to_datetime(
                ["2025-01-01", "2025-01-01"]
            ),
            "trip_count": [100, 120],
            "daily_total_amount": [2500.50, 3100.75],
        }
    )

    with pytest.raises(ValueError, match="duplicate pickup dates"):
        load_outputs(
            duplicate_summary,
            sample_audit,
            tmp_path,
        )
