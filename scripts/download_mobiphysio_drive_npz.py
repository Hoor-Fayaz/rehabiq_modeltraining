"""
Resumable, rate-limit-safe downloader for all 992 processed MobiPhysio pose NPZ files
from Google Drive (`MobiPhysio_temporal_fullrecord_144_v1`).
Downloads scored recordings (550) first, followed by unscored Phase-2 recordings (442).
"""

import csv
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

BASE_DIR = r"D:\Hoor\FYP\RehabIQ_training\data\mobiphysio_v2"
OUT_ROOT = os.path.join(BASE_DIR, "npz")
MANIFEST_PATH = os.path.join(BASE_DIR, "MobiPhysio_992_Score_Matched_Manifest.csv")
GDRIVE_BIN = shutil.which("gdrive") or "gdrive.cmd"


def load_scored_stems() -> set:
    scored = set()
    if os.path.exists(MANIFEST_PATH):
        with open(MANIFEST_PATH, "r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if str(row.get("score_matched", "")).strip().lower() == "true":
                    scored.add(row["filename"].strip())
    return scored


def download_one(item):
    ex, fid, name = item
    out_dir = os.path.join(OUT_ROOT, ex)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, name)
    if os.path.exists(out_path) and os.path.getsize(out_path) > 1000:
        return ("skipped", ex, name)

    for attempt in range(8):
        res = subprocess.run(
            [GDRIVE_BIN, "readonly", "download", fid, "--out", out_path],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0 and os.path.exists(out_path) and os.path.getsize(out_path) > 1000:
            return ("ok", ex, name)
        wait = min(30.0, 3.0 * (1.7 ** attempt))
        time.sleep(wait)
    return ("failed", ex, name)


def main():
    scored_set = load_scored_stems()
    scored_tasks = []
    unscored_tasks = []
    for p in sorted(glob.glob(os.path.join(BASE_DIR, "ls_*.json"))):
        ex = os.path.basename(p)[3:-5]
        raw = open(p, "rb").read()
        txt = raw.decode("utf-16") if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else raw.decode("utf-8-sig")
        data = json.loads(txt.strip())
        items = data if isinstance(data, list) else data.get("files", data.get("items", []))
        for x in items:
            name = str(x.get("name", ""))
            if name.endswith(".npz"):
                entry = (ex, x["id"], name)
                if name in scored_set:
                    scored_tasks.append(entry)
                else:
                    unscored_tasks.append(entry)

    all_tasks = scored_tasks + unscored_tasks
    print(f"Queued {len(all_tasks)} NPZ files ({len(scored_tasks)} scored + {len(unscored_tasks)} unscored)", flush=True)

    counts = {"ok": 0, "skipped": 0, "failed": 0}
    failed_list = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(download_one, t) for t in all_tasks]
        for idx, fut in enumerate(as_completed(futs), 1):
            status, ex, name = fut.result()
            counts[status] += 1
            if status == "failed":
                failed_list.append((ex, name))
            if idx % 25 == 0 or idx == len(all_tasks):
                elapsed = time.time() - t0
                print(
                    f"Progress {idx}/{len(all_tasks)} | ok={counts['ok']} skip={counts['skipped']} fail={counts['failed']} | {elapsed:.1f}s",
                    flush=True,
                )

    if failed_list:
        print("Failed files:", failed_list[:20], flush=True)
        sys.exit(1)
    print("ALL NPZ DOWNLOADS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
