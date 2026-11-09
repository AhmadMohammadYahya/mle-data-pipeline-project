
from __future__ import annotations

import pandas as pd
from prefect import flow, task

from data_pipeline.load import load_outputs
from data_pipeline.pipeline import (
    EXPECTED_FILES,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
)
from data_pipeline.transform import transform_trips


# ---------------------------------------------------------
# TASK 1: Read the staged raw Parquet files.
# ---------------------------------------------------------

@task(
    name="Read Staged Green Taxi Data",
    log_prints=True,
)
def read_staged_data() -> pd.DataFrame:
    monthly_data = []

    for filename in EXPECTED_FILES:
        file_path = RAW_DATA_DIR / filename

        if not file_path.exists():
            raise FileNotFoundError(
                f"Required raw data file not found: {file_path}"
            )

        month_df = pd.read_parquet(file_path)
        monthly_data.append(month_df)

        print(f"Loaded {filename}: {len(month_df):,} rows")

    all_trips = pd.concat(
        monthly_data,
        ignore_index=True,
    )

    print(f"Total source rows: {len(all_trips):,}")

    return all_trips


# ---------------------------------------------------------
# TASK 2: Transform the raw data.
# ---------------------------------------------------------

@task(
    name="Transform Green Taxi Data",
    log_prints=True,
)
def transform_data(
    trips: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, int | float]]:

    daily_summary, audit = transform_trips(trips)

    print(
        f"Reporting-period rows: "
        f"{audit['reporting_period_rows']:,}"
    )

    print(
        f"Excluded rows: "
        f"{audit['excluded_outside_period_rows']:,}"
    )

    print(
        f"Daily output rows: "
        f"{audit['daily_output_rows']:,}"
    )

    print(
        f"Recorded charges: "
        f"${audit['reporting_period_total_amount']:,.2f}"
    )

    return daily_summary, audit


# ---------------------------------------------------------
# TASK 3: Load the processed outputs.
# ---------------------------------------------------------

@task(
    name="Load Green Taxi Outputs",
    log_prints=True,
)
def load_data(
    daily_summary: pd.DataFrame,
    audit: dict[str, int | float],
) -> dict[str, str]:

    output_paths = load_outputs(
        daily_summary=daily_summary,
        audit=audit,
        output_dir=PROCESSED_DATA_DIR,
    )

    print(f"Daily summary: {output_paths['daily_summary']}")
    print(f"Audit report: {output_paths['audit']}")

    return {
        name: str(path)
        for name, path in output_paths.items()
    }


# ---------------------------------------------------------
# MAIN PREFECT FLOW
# ---------------------------------------------------------

@flow(
    name="Green Taxi Q1 2025 ETL",
    description=(
        "Read staged Green Taxi data, calculate Q1 daily "
        "revenue, and save the processed outputs."
    ),
    log_prints=True,
)
def green_taxi_q1_flow() -> dict[str, str]:

    trips = read_staged_data()

    daily_summary, audit = transform_data(trips)

    output_paths = load_data(
        daily_summary,
        audit,
    )

    print("=" * 50)
    print("PREFECT ETL FLOW COMPLETED")
    print("=" * 50)

    print(f"Source rows: {audit['source_rows']:,}")
    print(f"Q1 rows: {audit['reporting_period_rows']:,}")
    print(
        f"Recorded charges: "
        f"${audit['reporting_period_total_amount']:,.2f}"
    )

    return output_paths


if __name__ == "__main__":
    green_taxi_q1_flow()
