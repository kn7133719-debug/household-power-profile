#!/usr/bin/env python3
"""Download and verify the official UCI household power archive."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ARCHIVE_URL = "https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip"
EXPECTED_MEMBER = "household_power_consumption.txt"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(project_dir: Path, url: str = ARCHIVE_URL) -> tuple[Path, dict]:
    raw_dir = project_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    archive_path = raw_dir / "uci_household_power.zip"
    request = urllib.request.Request(url, headers={"User-Agent": "household-power-profile/1.0 (reproducible research)"})
    with urllib.request.urlopen(request, timeout=120) as response, archive_path.open("wb") as out:
        shutil.copyfileobj(response, out)
    archive_hash = sha256_file(archive_path)
    if not zipfile.is_zipfile(archive_path):
        raise ValueError("Скачанный объект не является ZIP-архивом")
    with zipfile.ZipFile(archive_path) as archive:
        bad_member = archive.testzip()
        if bad_member:
            raise ValueError(f"Поврежденный элемент ZIP: {bad_member}")
        members = [n for n in archive.namelist() if n.rsplit("/", 1)[-1] == EXPECTED_MEMBER]
        if len(members) != 1:
            raise ValueError(f"Ожидался ровно один {EXPECTED_MEMBER}; найдено: {members}")
        member = members[0]
        data_path = raw_dir / EXPECTED_MEMBER
        with archive.open(member) as src, data_path.open("wb") as dst:
            shutil.copyfileobj(src, dst)
    data_hash = sha256_file(data_path)
    with data_path.open("rb") as stream:
        header = stream.readline().decode("utf-8-sig").strip()
    expected_header = "Date;Time;Global_active_power;Global_reactive_power;Voltage;Global_intensity;Sub_metering_1;Sub_metering_2;Sub_metering_3"
    if header != expected_header:
        raise ValueError(f"Неожиданный заголовок таблицы: {header!r}")
    provenance = {
        "source_url": "https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption",
        "download_url": url,
        "archive_filename": archive_path.name,
        "archive_bytes": archive_path.stat().st_size,
        "archive_sha256": archive_hash,
        "data_filename": data_path.name,
        "data_bytes": data_path.stat().st_size,
        "data_sha256": data_hash,
        "zip_integrity": "passed",
        "table_header_check": "passed",
        "downloaded_utc": datetime.now(timezone.utc).isoformat(),
    }
    (raw_dir / "download_manifest.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    outputs_dir = project_dir / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    (outputs_dir / "source_provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return data_path, provenance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--url", default=ARCHIVE_URL)
    args = parser.parse_args()
    path, info = download(args.project_dir, args.url)
    print(f"Downloaded and verified: {path}")
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
