"""Download Nutrition5k overhead RGB images and official metadata from Google Cloud.

The downloader uses only the standard library, validates each object against its
official byte count and MD5 digest, and safely resumes completed files.
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.parse
import urllib.request

BUCKET = "nutrition5k_dataset"
PREFIX = "nutrition5k_dataset/"
LIST_URL = "https://storage.googleapis.com/storage/v1/b/" + BUCKET + "/o?"
OBJECT_URL = "https://storage.googleapis.com/" + BUCKET + "/"
DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "data" / BUCKET


def retry(fetch):
    for attempt in range(6):
        try:
            return fetch()
        except (OSError, ValueError) as exc:
            if attempt == 5:
                raise
            time.sleep(min(10, 2**attempt))


def list_objects(folder, glob=None):
    args = {"prefix": PREFIX + folder, "fields": "items(name,size,md5Hash),nextPageToken", "maxResults": 1000}
    if glob:
        args["matchGlob"] = PREFIX + folder + glob
    entries = []
    while True:
        url = LIST_URL + urllib.parse.urlencode(args)
        def page():
            with urllib.request.urlopen(url, timeout=45) as response:
                return json.load(response)
        batch = retry(page)
        entries.extend(item for item in batch.get("items", []) if not item["name"].endswith("/"))
        if "nextPageToken" not in batch:
            return entries
        args["pageToken"] = batch["nextPageToken"]


def valid(data, obj):
    return (len(data) == int(obj["size"]) and
            base64.b64encode(hashlib.md5(data).digest()).decode("ascii") == obj["md5Hash"])


def fetch_object(root, obj):
    target = root / obj["name"].removeprefix(PREFIX)
    if target.is_file() and valid(target.read_bytes(), obj):
        return
    url = OBJECT_URL + urllib.parse.quote(obj["name"], safe="/")
    def download():
        with urllib.request.urlopen(url, timeout=45) as response:
            data = response.read()
        if not valid(data, obj):
            raise ValueError("GCS integrity mismatch: " + str(target))
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_name(target.name + "." + str(os.getpid()) + ".part")
        try:
            temp.write_bytes(data)
            os.replace(temp, target)
        finally:
            temp.unlink(missing_ok=True)
    retry(download)


def download_group(root, objects, workers):
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        pending = [pool.submit(fetch_object, root, obj) for obj in objects]
        for i, result in enumerate(concurrent.futures.as_completed(pending), 1):
            result.result()
            if i % 250 == 0 or i == len(pending):
                print(f"Validated {i}/{len(pending)} objects", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    objects = list_objects("metadata/") + list_objects("dish_ids/splits/")
    if not objects:
        raise RuntimeError("Empty metadata listing")
    download_group(args.root, objects, args.workers)
    print("Metadata and official split lists ready:", args.root, flush=True)
    images = list_objects("imagery/realsense_overhead/", "**/rgb.png")
    if not images:
        raise RuntimeError("Empty image listing")
    print("Overhead images:", len(images), "Total bytes:", sum(int(o["size"]) for o in images), flush=True)
    download_group(args.root, images, args.workers)


if __name__ == "__main__":
    main()
