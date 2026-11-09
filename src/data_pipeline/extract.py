
"""
Extract stage for the NYC Green Taxi data pipeline.

Downloads the January, February, and March 2025 Green Taxi
Parquet files from the official NYC TLC data source.

Raw files are stored in data/raw/ and are never transformed
or modified by this module.
"""

from pathlib import Path

import pyarrow.parquet as pq
import requests


# ---------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------

# Official NYC TLC Trip Record Data download location.
BASE_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data"

# We are processing the first three months of 2025.
YEAR = 2025
MONTHS = (1, 2, 3)

# Find the project root independently of the current
# PowerShell working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Raw data destination.
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

# Download settings.
CHUNK_SIZE = 1024 * 1024  # 1 MB
TIMEOUT = (30, 180)       # Connection timeout, read timeout


# ---------------------------------------------------------
# 2. Build the download URL and filename
# ---------------------------------------------------------

def build_filename(year: int, month: int) -> str:
    """Return the expected Parquet filename for a month."""
    return f"green_tripdata_{year}-{month:02d}.parquet"


def build_url(filename: str) -> str:
    """Build the official TLC download URL."""
    return f"{BASE_URL}/{filename}"


# ---------------------------------------------------------
# 3. Validate a downloaded Parquet file
# ---------------------------------------------------------

def validate_parquet(file_path: Path) -> int:
    """
    Check that a file is a readable Parquet file.

    Returns:
        Number of rows in the Parquet file.

    Raises:
        ValueError: If the file is empty or has no rows.
        Exception: If PyArrow cannot read the Parquet metadata.
    """
    parquet_file = pq.ParquetFile(file_path)
    row_count = parquet_file.metadata.num_rows

    if row_count <= 0:
        raise ValueError(f"Parquet file contains no rows: {file_path}")

    return row_count


# ---------------------------------------------------------
# 4. Download one file
# ---------------------------------------------------------

def download_file(url: str, destination: Path) -> None:
    """
    Download a file using streaming.

    A temporary .part file is used so an interrupted download
    does not leave a partially downloaded file with a .parquet
    extension.

    The completed file is validated before being accepted.
    """

    # If a valid file already exists, do not download it again.
    if destination.exists():
        try:
            rows = validate_parquet(destination)
            print(f"Already downloaded and valid: {destination.name}")
            print(f"  Rows: {rows:,}")
            return
        except Exception:
            print(f"Existing file is invalid. Re-downloading: {destination.name}")

    # Temporary download path.
    temporary_file = destination.with_suffix(
        destination.suffix + ".part"
    )

    # Remove an old incomplete download, if one exists.
    if temporary_file.exists():
        temporary_file.unlink()

    print(f"Downloading: {destination.name}")
    print(f"URL: {url}")

    try:
        # Stream the response instead of loading the whole file
        # into memory.
        with requests.get(
            url,
            stream=True,
            timeout=TIMEOUT,
        ) as response:

            # Raise an error for HTTP failures such as 404 or 500.
            response.raise_for_status()

            total_bytes = int(response.headers.get("content-length", 0))
            downloaded_bytes = 0

            with temporary_file.open("wb") as output_file:
                for chunk in response.iter_content(chunk_size=CHUNK_SIZE):
                    if not chunk:
                        continue

                    output_file.write(chunk)
                    downloaded_bytes += len(chunk)

                    # Display progress when the server provides
                    # the expected content length.
                    if total_bytes:
                        percentage = downloaded_bytes / total_bytes * 100
                        print(
                            f"\r  Progress: {percentage:.1f}%",
                            end="",
                            flush=True,
                        )

            if total_bytes:
                print()

        # Validate the downloaded file before accepting it.
        rows = validate_parquet(temporary_file)

        # Rename only after successful validation.
        # The final filename therefore represents a completed file.
        temporary_file.replace(destination)

        size_mb = destination.stat().st_size / (1024 * 1024)

        print(f"Download completed: {destination.name}")
        print(f"  Size: {size_mb:,.2f} MB")
        print(f"  Rows: {rows:,}")

    except Exception:
        # Do not leave a partial download behind.
        if temporary_file.exists():
            temporary_file.unlink()

        raise


# ---------------------------------------------------------
# 5. Extract all three months
# ---------------------------------------------------------

def extract() -> None:
    """Download all configured monthly Green Taxi files."""

    # Create data/raw/ if it does not exist.
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("NYC GREEN TAXI DATA EXTRACTION")
    print("=" * 60)
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Raw data directory: {RAW_DATA_DIR}")
    print()

    for month in MONTHS:
        filename = build_filename(YEAR, month)
        url = build_url(filename)
        destination = RAW_DATA_DIR / filename

        download_file(url, destination)
        print()

    print("=" * 60)
    print("EXTRACTION FINISHED")
    print("=" * 60)


# ---------------------------------------------------------
# 6. Script entry point
# ---------------------------------------------------------

if __name__ == "__main__":
    extract()
