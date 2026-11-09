
import pandas as pd
import pytest

from data_pipeline import pipeline


def create_raw_files(raw_dir):
    """Create three small Parquet files for an integration test."""

    raw_dir.mkdir(parents=True, exist_ok=True)

    test_data = {
        "green_tripdata_2025-01.parquet": {
            "pickup": [
                "2025-01-01 10:00:00",
                "2024-12-31 23:00:00",
            ],
            "dropoff": [
                "2025-01-01 10:15:00",
                "2024-12-31 23:10:00",
            ],
            "amount": [10.00, 8.00],
        },
        "green_tripdata_2025-02.parquet": {
            "pickup": [
                "2025-02-01 11:00:00",
            ],
            "dropoff": [
                "2025-02-01 10:55:00",
            ],
            "amount": [-2.00],
        },
        "green_tripdata_2025-03.parquet": {
            "pickup": [
                "2025-03-01 12:00:00",
            ],
            "dropoff": [
                "2025-03-01 12:00:00",
            ],
            "amount": [5.00],
        },
    }

    for filename, values in test_data.items():
        df = pd.DataFrame(
            {
                "lpep_pickup_datetime": pd.to_datetime(
                    values["pickup"]
                ),
                "lpep_dropoff_datetime": pd.to_datetime(
                    values["dropoff"]
                ),
                "total_amount": values["amount"],
            }
        )

        df.to_parquet(raw_dir / filename, index=False)


def test_pipeline_runs_end_to_end(tmp_path, monkeypatch):
    # 1. Arrange: create isolated input and output directories.
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"

    create_raw_files(raw_dir)

    # Redirect the pipeline to the temporary directories.
    monkeypatch.setattr(pipeline, "RAW_DATA_DIR", raw_dir)
    monkeypatch.setattr(
        pipeline,
        "PROCESSED_DATA_DIR",
        processed_dir,
    )

    # 2. Act: execute the complete pipeline.
    pipeline.run_pipeline()

    # 3. Assert: both output files were created.
    parquet_path = (
        processed_dir / "daily_revenue_q1_2025.parquet"
    )
    json_path = (
        processed_dir / "pipeline_audit_q1_2025.json"
    )

    assert parquet_path.exists()
    assert json_path.exists()

    # 4. Verify the saved daily summary.
    daily = pd.read_parquet(parquet_path)

    # Three Q1 trips occurred on three different dates.
    assert len(daily) == 3

    # Each Q1 trip must be counted exactly once.
    assert daily["trip_count"].sum() == 3

    # The output must contain all three expected pickup dates.
    expected_dates = pd.to_datetime(
        [
            "2025-01-01",
            "2025-02-01",
            "2025-03-01",
        ]
    )

    pd.testing.assert_series_equal(
        daily["pickup_date"],
        pd.Series(expected_dates, name="pickup_date"),
    )

    # Negative and zero-duration trips remain included.
    assert round(daily["daily_total_amount"].sum(), 2) == 13.00

    # 5. Verify the saved audit report.
    import json

    with json_path.open("r", encoding="utf-8") as file:
        audit = json.load(file)

    assert audit["source_rows"] == 4
    assert audit["reporting_period_rows"] == 3
    assert audit["excluded_outside_period_rows"] == 1
    assert audit["positive_duration_rows"] == 1
    assert audit["negative_duration_rows"] == 1
    assert audit["zero_duration_rows"] == 1
    assert audit["daily_output_rows"] == 3
    assert audit["reporting_period_total_amount"] == 13.00


def test_pipeline_fails_when_raw_file_is_missing(
    tmp_path,
    monkeypatch,
):
    # Create an empty raw directory.
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    processed_dir = tmp_path / "processed"

    monkeypatch.setattr(pipeline, "RAW_DATA_DIR", raw_dir)
    monkeypatch.setattr(
        pipeline,
        "PROCESSED_DATA_DIR",
        processed_dir,
    )

    # The first required file is missing.
    with pytest.raises(
        FileNotFoundError,
        match="Run extract.py before running the pipeline",
    ):
        pipeline.run_pipeline()

    # No processed output should have been created.
    assert not processed_dir.exists()
