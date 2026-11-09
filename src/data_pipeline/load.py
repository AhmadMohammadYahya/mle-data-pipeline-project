
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def load_outputs(
    daily_summary: pd.DataFrame,
    audit: dict[str, int | float],
    output_dir: Path,
) -> dict[str, Path]:
    """
    Save the daily revenue summary and pipeline audit report.

    Each output is first written to a temporary file and then
    moved into its final location.
    """

    # 1. Validate the daily summary structure.
    required_columns = {
        "pickup_date",
        "trip_count",
        "daily_total_amount",
    }

    missing_columns = required_columns - set(daily_summary.columns)

    if missing_columns:
        raise ValueError(
            f"Daily summary is missing columns: {sorted(missing_columns)}"
        )

    if daily_summary.empty:
        raise ValueError("Cannot load an empty daily summary.")

    if daily_summary["pickup_date"].duplicated().any():
        raise ValueError("Daily summary contains duplicate pickup dates.")

    # 2. Prepare the output directory.
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 3. Define final output paths.
    parquet_path = output_dir / "daily_revenue_q1_2025.parquet"
    json_path = output_dir / "pipeline_audit_q1_2025.json"

    # 4. Define temporary paths.
    parquet_temp = output_dir / "daily_revenue_q1_2025.parquet.tmp"
    json_temp = output_dir / "pipeline_audit_q1_2025.json.tmp"

    try:
        # 5. Write the daily summary as Parquet.
        daily_summary.to_parquet(
            parquet_temp,
            engine="pyarrow",
            index=False,
        )

        # 6. Write the audit report as readable JSON.
        with json_temp.open("w", encoding="utf-8") as file:
            json.dump(audit, file, indent=4)

        # 7. Move temporary files to their final paths.
        parquet_temp.replace(parquet_path)
        json_temp.replace(json_path)

    finally:
        # 8. Remove any temporary files left after an error.
        parquet_temp.unlink(missing_ok=True)
        json_temp.unlink(missing_ok=True)

    return {
        "daily_summary": parquet_path,
        "audit": json_path,
    }
