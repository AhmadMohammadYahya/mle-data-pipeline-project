
from __future__ import annotations

import pandas as pd


def transform_trips(
    trips: pd.DataFrame,
    start_date: str = "2025-01-01",
    end_date: str = "2025-04-01",
) -> tuple[pd.DataFrame, dict[str, int | float]]:
    """
    Filter taxi trips to a reporting period and aggregate
    daily net recorded passenger charges.

    The reporting period includes start_date and excludes end_date.

    Negative and zero trip durations are retained because
    timestamp anomalies do not automatically invalidate
    the recorded passenger charges.
    """

    required_columns = [
        "lpep_pickup_datetime",
        "lpep_dropoff_datetime",
        "total_amount",
    ]

    # 1. Validate the input structure.
    missing_columns = [
        column
        for column in required_columns
        if column not in trips.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # 2. Work on a copy; never modify the caller's raw DataFrame.
    df = trips[required_columns].copy()

    # 3. Validate required values.
    if df[required_columns].isna().any().any():
        raise ValueError(
            "Required columns contain missing values."
        )

    # 4. Convert fields to appropriate types.
    df["lpep_pickup_datetime"] = pd.to_datetime(
        df["lpep_pickup_datetime"],
        errors="raise",
    )

    df["lpep_dropoff_datetime"] = pd.to_datetime(
        df["lpep_dropoff_datetime"],
        errors="raise",
    )

    df["total_amount"] = pd.to_numeric(
        df["total_amount"],
        errors="raise",
    )

    # 5. Validate the reporting period.
    period_start = pd.Timestamp(start_date)
    period_end = pd.Timestamp(end_date)

    if period_end <= period_start:
        raise ValueError(
            "end_date must be later than start_date."
        )

    # 6. Filter using pickup timestamp.
    # Start is inclusive; end is exclusive.
    q1_trips = df.loc[
        (df["lpep_pickup_datetime"] >= period_start)
        & (df["lpep_pickup_datetime"] < period_end)
    ].copy()

    if q1_trips.empty:
        raise ValueError(
            "No trips found within the requested reporting period."
        )

    # 7. Calculate timestamp-quality statistics.
    duration = (
        q1_trips["lpep_dropoff_datetime"]
        - q1_trips["lpep_pickup_datetime"]
    )

    negative_duration_count = int((duration < pd.Timedelta(0)).sum())
    zero_duration_count = int((duration == pd.Timedelta(0)).sum())
    positive_duration_count = int((duration > pd.Timedelta(0)).sum())

    # 8. Assign each trip to its pickup calendar date.
    q1_trips["pickup_date"] = (
        q1_trips["lpep_pickup_datetime"].dt.normalize()
    )

    # 9. Aggregate daily trip counts and recorded charges.
    daily_summary = (
        q1_trips.groupby("pickup_date", as_index=False)
        .agg(
            trip_count=("total_amount", "size"),
            daily_total_amount=("total_amount", "sum"),
        )
        .sort_values("pickup_date")
        .reset_index(drop=True)
    )

    # Round currency output to two decimal places.
    daily_summary["daily_total_amount"] = (
        daily_summary["daily_total_amount"].round(2)
    )

    # 10. Produce an audit report.
    audit = {
        "source_rows": int(len(trips)),
        "reporting_period_rows": int(len(q1_trips)),
        "excluded_outside_period_rows": int(
            len(trips) - len(q1_trips)
        ),
        "positive_duration_rows": positive_duration_count,
        "negative_duration_rows": negative_duration_count,
        "zero_duration_rows": zero_duration_count,
        "daily_output_rows": int(len(daily_summary)),
        "reporting_period_total_amount": round(
            float(q1_trips["total_amount"].sum()), 2
        ),
    }

    return daily_summary, audit
