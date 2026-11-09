
from pathlib import Path

import pandas as pd

from data_pipeline.transform import transform_trips


# Project root
PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

# Read all three original Parquet files.
files = sorted(RAW_DATA_DIR.glob("green_tripdata_2025-*.parquet"))

if len(files) != 3:
    raise RuntimeError(f"Expected 3 Parquet files, found {len(files)}")

monthly_data = [
    pd.read_parquet(file_path)
    for file_path in files
]

all_trips = pd.concat(monthly_data, ignore_index=True)

# Run the actual production transformation function.
daily_summary, audit = transform_trips(all_trips)

# Display audit results.
print("\n=== TRANSFORMATION AUDIT ===")

for key, value in audit.items():
    print(f"{key}: {value}")

# Display daily output.
print("\n=== DAILY SUMMARY ===")
print(daily_summary.head(10).to_string(index=False))

print("\n=== OUTPUT VALIDATION ===")
print("Daily rows:", len(daily_summary))
print("Unique dates:", daily_summary["pickup_date"].nunique())
print("Total trip count:", daily_summary["trip_count"].sum())
print(
    "Daily amount sum:",
    round(daily_summary["daily_total_amount"].sum(), 2),
)

# Verify against our exploration results.
assert audit["source_rows"] == 146486
assert audit["reporting_period_rows"] == 146475
assert audit["excluded_outside_period_rows"] == 11

assert audit["positive_duration_rows"] == 145799
assert audit["negative_duration_rows"] == 518
assert audit["zero_duration_rows"] == 158

assert audit["daily_output_rows"] == 90
assert audit["reporting_period_total_amount"] == 3395290.56

assert daily_summary["trip_count"].sum() == 146475
assert round(daily_summary["daily_total_amount"].sum(), 2) == 3395290.56

print("\nAll transformation checks passed.")
