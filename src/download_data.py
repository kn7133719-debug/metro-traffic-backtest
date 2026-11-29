"""Download and validate the official UCI archive; raw files stay local/ignored."""
from __future__ import annotations
import gzip
import hashlib
import io
import urllib.request
from pathlib import Path
import pandas as pd
from src.pipeline import EXPECTED_COLUMNS, EXPECTED_ROWS, SOURCE_URL, validate_zip_bytes

PROJECT_DIR = Path(__file__).resolve().parents[1]


def download(destination: Path | None = None) -> dict:
    destination = destination or PROJECT_DIR / "raw" / "metro-interstate-traffic-volume.zip"
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(SOURCE_URL, headers={"User-Agent": "metro-traffic-backtest/1.0 (reproducible research)"})
    with urllib.request.urlopen(request, timeout=120) as response:
        payload = response.read()
    member = validate_zip_bytes(payload)
    import zipfile
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        compressed = archive.read(member)
    # Prove the nested gzip is valid and the CSV parses as the expected dataset before saving.
    try:
        csv_bytes = gzip.decompress(compressed)
    except (OSError, EOFError) as exc:
        raise ValueError("UCI ZIP member is not a valid complete gzip stream") from exc
    header = pd.read_csv(io.BytesIO(csv_bytes), nrows=0).columns
    if EXPECTED_COLUMNS - set(header):
        raise ValueError(f"Downloaded CSV has unexpected columns: {sorted(set(EXPECTED_COLUMNS) - set(header))}")
    actual_rows = sum(len(chunk) for chunk in pd.read_csv(io.BytesIO(csv_bytes), usecols=["date_time"], chunksize=100_000))
    if actual_rows != EXPECTED_ROWS:
        raise ValueError(f"Expected {EXPECTED_ROWS} observations, downloaded {actual_rows}")
    temporary = destination.with_suffix(destination.suffix + ".part")
    temporary.write_bytes(payload)
    digest = hashlib.sha256(temporary.read_bytes()).hexdigest()
    temporary.replace(destination)
    return {"path": str(destination), "archive_member": member, "rows_checked": actual_rows,
            "sha256": digest, "size_bytes": destination.stat().st_size}

if __name__ == "__main__":
    import json
    print(json.dumps(download(), indent=2))
