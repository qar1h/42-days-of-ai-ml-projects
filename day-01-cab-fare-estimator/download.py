"""Download the June 2026 yellow cab trips into the data folder."""

import os
import sys
from http.client import HTTPException
from pathlib import Path
from urllib.request import urlopen

import pyarrow as pa
import pyarrow.parquet as pq

TRIPS_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2026-06.parquet"
DATA_FILE = Path(__file__).resolve().parent / "data" / "yellow_tripdata_2026-06.parquet"

TIMEOUT_SECONDS = 30
CHUNK_BYTES = 1024 * 1024

FAILED_MESSAGE = (
    "The download did not finish. Nothing was saved. "
    "Check your internet and run it again: uv run download.py"
)


class ShortDownload(Exception):
    """Fewer bytes arrived than the server promised."""


REASONS_NOT_FINISHED = (
    KeyboardInterrupt,  # Ctrl+C
    OSError,  # no connection, a timeout, a "not found" page, or a full disk
    HTTPException,  # a reply that makes no sense
    ShortDownload,
    pa.ArrowException,  # the file is not Parquet
)


def save_response(url, file_path):
    """Copy what the server sends into file_path. Return the size it promised."""
    with urlopen(url, timeout=TIMEOUT_SECONDS) as response, open(file_path, "wb") as file:
        while chunk := response.read(CHUNK_BYTES):
            file.write(chunk)
        return response.headers["Content-Length"]


def check_opens(file_path):
    """Raise an error unless the file opens as Parquet."""
    # We open the file ourselves so that it is always closed again. Given only the path,
    # pyarrow keeps a bad file open, and Windows then refuses to delete it.
    with open(file_path, "rb") as file:
        pq.ParquetFile(file)


def check_complete(file_path, promised_bytes):
    """Raise an error unless the file has the promised size and opens as Parquet.

    The size check is needed because a connection that ends early raises no error:
    the chunks just stop, as they do at the end of a full download.
    """
    saved_bytes = file_path.stat().st_size
    if str(saved_bytes) != promised_bytes:
        raise ShortDownload(f"got {saved_bytes} bytes, expected {promised_bytes}")
    check_opens(file_path)


def download_file(url, data_file):
    """Download to a temporary name, and use the real name only for a complete file."""
    data_file.parent.mkdir(parents=True, exist_ok=True)
    part_file = data_file.with_name(data_file.name + ".part")
    try:
        promised_bytes = save_response(url, part_file)
        check_complete(part_file, promised_bytes)
        os.replace(part_file, data_file)
    finally:
        # Runs after success, failure and Ctrl+C. After success it finds nothing to remove.
        part_file.unlink(missing_ok=True)


def is_readable(data_file):
    """Say whether the file that is already here can be used. This needs no internet."""
    try:
        check_opens(data_file)
    except (OSError, pa.ArrowException):
        return False
    return True


def main(url=TRIPS_URL, data_file=DATA_FILE):
    """Run the command and return its exit code: 0 if the data is ready, 1 if not."""
    if data_file.exists():
        if is_readable(data_file):
            print(f"The trip data is already here: {data_file}")
            return 0
        print("The trip data file can't be read, so it is being downloaded again.")

    print("Downloading the June 2026 trips (about 65 MB)...", flush=True)
    try:
        download_file(url, data_file)
    except REASONS_NOT_FINISHED:
        print(FAILED_MESSAGE, file=sys.stderr)
        return 1
    print(f"Done. The trip data is saved here: {data_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
