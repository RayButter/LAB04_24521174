import csv
import hashlib
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

from PIL import Image

REPO = "RayButter/DS012.R11.CNVN"
COMMIT = "12a1e14ae345ad21df8b0822c7f608329a92f203"
SOURCE_PATH = "LAB02/Bài 1/tai_nguyen_Bai1/data/web_digits/"
BASE = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/" + quote(SOURCE_PATH)
OUTPUT = Path(__file__).resolve().parent / "data" / "web_digits"


def download(url):
    for attempt in range(3):
        try:
            request = Request(url, headers={"User-Agent": "LAB04-coursework-data-reuse"})
            with urlopen(request, timeout=30) as response:
                return response.read()
        except (OSError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def prepare_data():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "images").mkdir(exist_ok=True)
    manifest = download(BASE + "manifest.csv")
    splits = download(BASE + "splits.csv")
    rows = [row for row in csv.DictReader(io.StringIO(manifest.decode("utf-8-sig"))) if row["label"] in {"0", "1"}]
    split_rows = [row for row in csv.DictReader(io.StringIO(splits.decode("utf-8-sig"))) if row["label"] in {"0", "1"}]

    if len(rows) != 200 or {row["image"] for row in rows} != {row["image"] for row in split_rows}:
        raise ValueError("Unexpected LAB02 data catalog.")

    catalog = {row["image"]: row for row in rows}

    if len(catalog) != 200 or len({row["sha256_pixels"] for row in rows}) != 200:
        raise ValueError("Duplicate images in LAB02 data.")

    for row in split_rows:
        original = catalog[row["image"]]
        if row["label"] != original["label"] or row["sha256_pixels"] != original["sha256_pixels"]:
            raise ValueError("LAB02 labels or split metadata do not match.")

    for label in ["0", "1"]:
        for split, count in [("train", 80), ("test", 20)]:
            if sum(row["label"] == label and row["split"] == split for row in split_rows) != count:
                raise ValueError("Unexpected LAB02 train/test counts.")

    def fetch(row):
        target = OUTPUT / row["image"]
        raw = target.read_bytes() if target.exists() else download(BASE + quote(row["image"]))

        if hashlib.sha256(raw).hexdigest() != row["sha256_file"]:
            raise ValueError(f"Image checksum mismatch: {target.name}")

        with Image.open(io.BytesIO(raw)) as image:
            if image.size != (28, 28):
                raise ValueError(f"Unexpected original image size: {target.name}")

        target.write_bytes(raw)

    with ThreadPoolExecutor(max_workers=4) as workers:
        list(workers.map(fetch, rows))

    for name, entries in [("manifest.csv", rows), ("splits.csv", split_rows)]:
        with (OUTPUT / name).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(entries[0]))
            writer.writeheader()
            writer.writerows(entries)

    for remote, local in [
        ("collection_report.json", "collection_report_LAB02.json"),
        ("LICENSE_UPSTREAM.txt", "LICENSE_UPSTREAM.txt")
    ]:
        (OUTPUT / local).write_bytes(download(BASE + remote))

    report = {
        "reuse_from": f"https://github.com/{REPO}/tree/{COMMIT}/" + quote(SOURCE_PATH),
        "upstream_repository": "https://github.com/niklashenning/hwd-1000-dataset",
        "digits": [0, 1],
        "images": len(rows),
        "train": sum(row["split"] == "train" for row in split_rows),
        "test": sum(row["split"] == "test" for row in split_rows),
        "split_policy": "Preserve LAB02 splits; no new crawl or random split.",
        "label_mapping": {"0": -1, "1": 1},
        "training_image_size": [512, 512]
    }
    (OUTPUT / "reuse_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    source_dir = OUTPUT.parent.parent / "nguon_LAB02"
    source_dir.mkdir(exist_ok=True)
    crawler_url = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/" + quote("LAB02/Bài 1/tai_nguyen_Bai1/crawl_data.py")
    (source_dir / "crawl_data.py").write_bytes(download(crawler_url))


if __name__ == "__main__":
    prepare_data()
