
import pandas as pd
import pytest

from data_pipeline.transform import transform_trips


@pytest.fixture
def sample_trips():
    """Small dataset covering the important transformation cases."""

    return pd.DataFrame({
        "lpep_pickup_datetime": pd.to_datetime([
            "2024-12-31 23:50:00",  # Outside reporting period
            "2025-01-01 10:00:00",  # Positive duration
            "2025-01-01 11:00:00",  # Zero duration
            "2025-01-02 12:00:00",  # Negative duration
            "2025-04-01 00:00:00",  # Outside reporting period
        ]),
        "lpep_dropoff_datetime": pd.to_datetime([
            "2024-12-31 23:55:00",
            "2025-01-01 10:30:00",
            "2025-01-01 11:00:00",
            "2025-01-02 11:55:00",
            "2025-04-01 00:30:00",
        ]),
        "total_amount": [100.0, 10.0, 5.0, -2.0, 200.0],
    })


def test_q1_filter_and_daily_aggregation(sample_trips):
    daily, audit = transform_trips(sample_trips)

    assert audit["source_rows"] == 5
    assert audit["reporting_period_rows"] == 3
    assert audit["excluded_outside_period_rows"] == 2

    assert audit["daily_output_rows"] == 2
    assert audit["reporting_period_total_amount"] == 13.0

    assert daily["trip_count"].sum() == 3
    assert daily["daily_total_amount"].sum() == 13.0


def test_timestamp_quality_counts(sample_trips):
    _, audit = transform_trips(sample_trips)

    assert audit["positive_duration_rows"] == 1
    assert audit["zero_duration_rows"] == 1
    assert audit["negative_duration_rows"] == 1


def test_negative_amount_is_retained(sample_trips):
    daily, audit = transform_trips(sample_trips)

    # The negative amount must contribute to the daily total.
    january_second = daily.loc[
        daily["pickup_date"] == pd.Timestamp("2025-01-02"),
        "daily_total_amount",
    ].iloc[0]

    assert january_second == -2.0
    assert audit["reporting_period_rows"] == 3


def test_input_dataframe_is_not_modified(sample_trips):
    original = sample_trips.copy(deep=True)

    transform_trips(sample_trips)

    pd.testing.assert_frame_equal(sample_trips, original)


def test_missing_required_column_raises_error():
    incomplete = pd.DataFrame({
        "lpep_pickup_datetime": pd.to_datetime(["2025-01-01"])
    })

    with pytest.raises(ValueError, match="Missing required columns"):
        transform_trips(incomplete)


def test_missing_required_value_raises_error(sample_trips):
    sample_trips.loc[1, "total_amount"] = None

    with pytest.raises(ValueError, match="contain missing values"):
        transform_trips(sample_trips)


def test_invalid_reporting_period_raises_error(sample_trips):
    with pytest.raises(ValueError, match="end_date must be later"):
        transform_trips(
            sample_trips,
            start_date="2025-04-01",
            end_date="2025-01-01",
        )


def test_empty_reporting_period_raises_error(sample_trips):
    with pytest.raises(ValueError, match="No trips found"):
        transform_trips(
            sample_trips,
            start_date="2026-01-01",
            end_date="2026-04-01",
        )
