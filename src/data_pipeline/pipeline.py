
from __future__ import annotations

from pathlib import Path

import pandas as pd

from data_pipeline.load import load_outputs
from data_pipeline.transform import transform_trips


# Resolve the project root independently of the current terminal directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

# Explicitly define the three source files required by this assignment.
EXPECTED_FILES = [
    "green_tripdata_2025-01.parquet",
    "green_tripdata_2025-02.parquet",
    "green_tripdata_2025-03.parquet",
]


def run_pipeline() -> None:
    """Run the transformation and loading stages of the Q1 pipeline."""

    print("=" * 60)
    print("GREEN TAXI Q1 2025 DATA PIPELINE")
    print("=" * 60)

    # ---------------------------------------------------------
    # 1. EXTRACTED DATA: Read the previously staged raw files.
    # ---------------------------------------------------------
    print("\n[1/3] READING STAGED RAW DATA")

    monthly_data = []

    for filename in EXPECTED_FILES:
        file_path = RAW_DATA_DIR / filename

        if not file_path.exists():
            raise FileNotFoundError(
                f"Required raw data file not found: {file_path}\n"
                "Run extract.py before running the pipeline."
            )

        month_df = pd.read_parquet(file_path)
        monthly_data.append(month_df)

        print(
            f"  Loaded {filename}: "
            f"{len(month_df):,} rows"
        )

    all_trips = pd.concat(
        monthly_data,
        ignore_index=True,
    )

    print(f"\n  Total source rows: {len(all_trips):,}")

    # ---------------------------------------------------------
    # 2. TRANSFORM: Filter Q1 and calculate daily revenue.
    # ---------------------------------------------------------
    print("\n[2/3] TRANSFORMING DATA")

    daily_summary, audit = transform_trips(all_trips)

    print(f"  Reporting-period rows: "
          f"{audit['reporting_period_rows']:,}")

    print(f"  Excluded outside-period rows: "
          f"{audit['excluded_outside_period_rows']:,}")

    print(f"  Positive-duration rows: "
          f"{audit['positive_duration_rows']:,}")

    print(f"  Negative-duration rows: "
          f"{audit['negative_duration_rows']:,}")

    print(f"  Zero-duration rows: "
          f"{audit['zero_duration_rows']:,}")

    print(f"  Daily output rows: "
          f"{audit['daily_output_rows']:,}")

    # ---------------------------------------------------------
    # 3. LOAD: Save the daily summary and audit report.
    # ---------------------------------------------------------
    print("\n[3/3] LOADING PROCESSED OUTPUTS")

    output_paths = load_outputs(
        daily_summary=daily_summary,
        audit=audit,
        output_dir=PROCESSED_DATA_DIR,
    )

    print(f"  Daily summary: {output_paths['daily_summary']}")
    print(f"  Audit report:  {output_paths['audit']}")

    # ---------------------------------------------------------
    # 4. FINAL RECONCILIATION
    # ---------------------------------------------------------
    print("\n" + "=" * 60)
    print("PIPELINE RECONCILIATION")
    print("=" * 60)

    print(f"Source rows:       {audit['source_rows']:,}")
    print(f"Q1 rows:           {audit['reporting_period_rows']:,}")
    print(f"Excluded rows:     {audit['excluded_outside_period_rows']:,}")

    print(
        "Recorded charges: "
        f"${audit['reporting_period_total_amount']:,.2f}"
    )

    print(f"Daily records:     {audit['daily_output_rows']:,}")

    print("\nPipeline completed successfully.")


if __name__ == "__main__":
    run_pipeline()
