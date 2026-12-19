"""Download the official PREDATOR preprocessed dataset into this Mask3D project."""

from collections import Counter
import hashlib
import io
import json
import os
from pathlib import Path
import time
from urllib.request import Request, urlopen
import zipfile

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "data/raw/3dmatch_predator"
URL = "https://share.phys.ethz.ch/~gseg/Predator/data.zip"


def main():
    archives = ROOT / "archives"
    archives.mkdir(parents=True, exist_ok=True)
    destination = archives / "data.zip"
    partial = archives / "data.zip.part"
    with urlopen(Request(URL, method="HEAD"), timeout=25) as response:
        expected = int(response.headers["Content-Length"])

    with urlopen(Request(URL, headers={"Range": "bytes=-4194304"}), timeout=30) as response:
        if response.status != 206:
            raise RuntimeError("The source did not honor the archive inventory range")
        tail = response.read()
    with zipfile.ZipFile(io.BytesIO(tail)) as archive:
        entries = archive.infolist()
    if any(Path(entry.filename).suffix.lower() == ".sens" for entry in entries):
        raise RuntimeError("Unexpected raw sensor data in the preprocessed archive")
    inventory = {
        "source": URL,
        "archive_bytes": expected,
        "file_count": sum(not entry.is_dir() for entry in entries),
        "uncompressed_bytes": sum(entry.file_size for entry in entries),
        "prefixes": dict(Counter("/".join(entry.filename.split("/")[:3]) for entry in entries)),
        "files": [{"name": entry.filename, "bytes": entry.file_size} for entry in entries],
    }
    (archives / "inventory.json").write_text(json.dumps(inventory, indent=2), encoding="utf-8")
    print("ARCHIVE_INVENTORY", json.dumps({
        key: value for key, value in inventory.items() if key != "files"
    }), flush=True)
    print("ARCHIVE_SAMPLE_NAMES", [entry.filename for entry in entries[:20]], flush=True)

    if destination.is_file():
        if destination.stat().st_size != expected:
            raise ValueError("The existing archive has an unexpected size")
        print("ARCHIVE_ALREADY_PRESENT", destination, flush=True)
        return
    for attempt in range(6):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset > expected:
            raise ValueError("Partial download exceeds the official archive size")
        if offset == expected:
            os.replace(partial, destination)
            break
        headers = {"Accept-Encoding": "identity"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        try:
            with urlopen(Request(URL, headers=headers), timeout=35) as response:
                if offset and response.status != 206:
                    raise RuntimeError("The server did not honor a resumed download")
                if offset and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                    raise RuntimeError("Invalid resume byte range")
                print("DOWNLOAD_ATTEMPT", attempt + 1, "offset", offset, flush=True)
                downloaded = offset
                last_report = time.monotonic()
                with partial.open("ab" if offset else "wb") as stream:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        stream.write(chunk)
                        downloaded += len(chunk)
                        if time.monotonic() - last_report >= 10:
                            print("DOWNLOAD_PROGRESS", downloaded, expected, flush=True)
                            last_report = time.monotonic()
                    stream.flush()
                    os.fsync(stream.fileno())
            if partial.stat().st_size != expected:
                raise IOError("The archive download is incomplete")
            os.replace(partial, destination)
            break
        except Exception as error:
            print("DOWNLOAD_RETRY", attempt + 1, type(error).__name__, str(error), flush=True)
            if attempt == 5:
                raise
            time.sleep(min(2 ** attempt, 8))
    digest = hashlib.sha256()
    with destination.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    print("PREDATOR_ARCHIVE_READY", destination, "bytes", destination.stat().st_size, "sha256", digest.hexdigest(), flush=True)


if __name__ == "__main__":
    main()
