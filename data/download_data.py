# Công dụng: Tải và xác minh dữ liệu gốc từ UCI.
# Hoạt động: Kiểm tra bản lưu bằng SHA-256 hoặc tải XLS rồi lưu thông tin nguồn.

"""Download the original UCI workbook without extracting arbitrary ZIP paths."""

import argparse
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
SOURCE_URL = "https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients"
DOWNLOAD_URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
FILENAME = "default of credit card clients.xls"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def download_data(raw_dir=None):
    """Reuse only a cache matching its receipt. Never silently replace source bytes."""
    raw_dir = Path(raw_dir) if raw_dir is not None else ROOT / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    destination = raw_dir / FILENAME
    receipt_path = raw_dir / "source_metadata.json"
    if destination.exists():
        if not receipt_path.exists():
            raise ValueError("Workbook exists without source_metadata.json; use a new raw directory.")
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if sha256(destination) != receipt["sha256"]:
            raise ValueError("Raw workbook SHA-256 differs from the acquisition receipt.")
        return destination, receipt

    request = Request(DOWNLOAD_URL, headers={"User-Agent": "HMNC-group07-research/1.0"})
    with urlopen(request, timeout=90) as response:
        archive_bytes = response.read()
    with ZipFile(BytesIO(archive_bytes)) as archive:
        matches = [name for name in archive.namelist() if Path(name).name == FILENAME]
        if len(matches) != 1:
            raise ValueError(f"Expected one UCI workbook; found {matches}")
        workbook = archive.read(matches[0])
    if not workbook.startswith(bytes.fromhex("D0CF11E0A1B11AE1")):
        raise ValueError("Downloaded file is not the expected legacy Excel workbook.")
    receipt = {
        "dataset": "Default of Credit Card Clients", "uci_id": 350,
        "source_url": SOURCE_URL, "download_url": DOWNLOAD_URL,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "filename": FILENAME, "size_bytes": len(workbook),
        "sha256": hashlib.sha256(workbook).hexdigest(),
        "archive_sha256": hashlib.sha256(archive_bytes).hexdigest(),
        "license": "CC BY 4.0", "doi": "10.24432/C55S3H",
    }
    temporary = destination.with_suffix(".xls.part")
    temporary.write_bytes(workbook)
    temporary.replace(destination)
    receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
    return destination, receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    args = parser.parse_args()
    _, metadata = download_data(args.raw_dir)
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
