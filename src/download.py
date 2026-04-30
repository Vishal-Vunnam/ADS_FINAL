# get Gutenberg data and save it in data/raw
import csv
import ssl
import time
import urllib.error
import urllib.request
from pathlib import Path

import certifi


ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data" / "manifest.csv"
RAW_DIR = ROOT / "data" / "raw"

USER_AGENT = "ADS_FINAL-research/0.1 (vishalvunnam@gmail.com)"
REQUEST_DELAY_SEC = 2
TIMEOUT_SEC = 30

SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())


def load_manifest():
    with MANIFEST.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return rows


def raw_path_for(gutenberg_id):
    return RAW_DIR / f"{gutenberg_id}.txt"


def download_one(url, dest):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})

    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_SEC, context=SSL_CONTEXT) as response:
            data = response.read()
            dest.write_bytes(data)
        return True

    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as e:
        print(f"  ! failed: {e}")
        return False


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    rows = load_manifest()

    downloaded = 0
    skipped = 0
    failed = 0

    for row in rows:
        gutenberg_id = row["gutenberg_id"].strip()
        url = row["url"].strip()

        if not gutenberg_id or not url:
            print(f"Skipping row with missing gutenberg_id or url: {row}")
            continue

        dest = raw_path_for(gutenberg_id)
        if dest.exists():
            print(f"skip {gutenberg_id} -- cached")
            skipped += 1
            continue

        print(f"fetching {row['philosopher']} -- {row['work']} (id={gutenberg_id})")
        worked = download_one(url, dest)

        if worked:
            downloaded += 1
        else:
            failed += 1

        time.sleep(REQUEST_DELAY_SEC)

    print(f"\ndone: {downloaded} downloaded, {skipped} skipped, {failed} failed")


if __name__ == "__main__":
    main()
