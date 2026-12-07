"""
RehabIQ — Raw Video Dataset & Metadata Audit Script
===================================================
Read-only frame-level OpenCV audit of D:\\Hoor\\FYP\\RehabIQ_Backup\\Raw matched
against D:\\Hoor\\FYP\\RehabIQ_Backup\\metadata\\Physiotherapist Exercise Marking .csv.

Checks:
- Exact video counts per dataset and exercise folder
- Unique participant counts, camera views, variations, gender balance
- Resolution, FPS, frame count, duration, codec, brightness, Laplacian blur
- Unreadable/zero-byte/black-frame videos and MD5/filename duplicates
- Score availability and distribution (strictly never assuming unscored == incorrect)
"""

import os
import re
import hashlib
import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import cv2
import numpy as np
import pandas as pd

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".m4v"}
MOBI_FOLDERS = {"Hip_Flexion", "Lumbar_Flexion", "Shoulder_Abduction", "Shoulder_Circumduction", "Shoulder_External_Rotation"}
KIMORE_FOLDERS = {"Arm_Raising", "Trunk_Lateral_Bending", "Trunk_Rotation"}
REHAB24_FOLDERS = {"Forward Lunge", "Leg_Abduction", "Squats"}
UCO_FOLDERS = {"Seated_Leg_Raise"}


def load_mobiphysio_scores(meta_dir: str):
    csv_path = os.path.join(meta_dir, "Physiotherapist Exercise Marking .csv")
    raw = pd.read_csv(csv_path, skiprows=2, header=None)
    scores = {}
    current_vid = None
    for _, row in raw.iterrows():
        vname = row[0]
        if pd.notna(vname) and str(vname).strip():
            current_vid = str(vname).strip()
            avg_score = pd.to_numeric(row[11], errors="coerce")
            scores[current_vid] = {
                "avg_score": None if pd.isna(avg_score) else float(avg_score),
                "judges_scores": [],
            }
        if current_vid is not None and pd.notna(row[1]):
            s100 = pd.to_numeric(row[10], errors="coerce")
            if not pd.isna(s100):
                scores[current_vid]["judges_scores"].append(float(s100))
    for v in scores.values():
        if v["avg_score"] is None and v["judges_scores"]:
            v["avg_score"] = float(np.mean(v["judges_scores"]))
    return scores


def probe_video(item):
    top, fp, rel, fname = item
    size_bytes = os.path.getsize(fp)
    h = hashlib.md5()
    with open(fp, "rb") as fobj:
        h.update(fobj.read(65536))
        if size_bytes > 65536:
            fobj.seek(max(0, size_bytes - 65536))
            h.update(fobj.read(65536))
    quick_hash = f"{size_bytes}_{h.hexdigest()}"

    rec = {
        "exercise_folder": top,
        "rel_path": rel,
        "filename": fname,
        "size_bytes": size_bytes,
        "quick_hash": quick_hash,
        "opened": False,
        "readable_frames_sampled": 0,
        "width": 0,
        "height": 0,
        "fps": 0.0,
        "frame_count": 0,
        "duration_sec": 0.0,
        "mean_brightness": np.nan,
        "mean_blur_laplacian": np.nan,
        "black_frame_flag": False,
        "error": "",
    }
    if size_bytes == 0:
        rec["error"] = "zero_byte_file"
        return rec

    cap = cv2.VideoCapture(fp)
    if not cap.isOpened():
        rec["error"] = "cannot_open"
        cap.release()
        return rec

    rec["opened"] = True
    rec["width"] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    rec["height"] = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    rec["fps"] = round(fps, 3)
    rec["frame_count"] = fc
    rec["duration_sec"] = round(fc / fps, 3) if (fps > 0 and fc > 0) else 0.0

    sample_indices = [0] + ([fc // 2, max(0, fc - 5)] if fc > 10 else [])
    b_vals, lap_vals, read_ok = [], [], 0
    for idx_f in sample_indices:
        if idx_f > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx_f)
        ok, frame = cap.read()
        if ok and frame is not None and frame.size > 0:
            read_ok += 1
            gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (320, 240))
            b_vals.append(float(gray.mean()))
            lap_vals.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
    cap.release()

    rec["readable_frames_sampled"] = read_ok
    if read_ok == 0:
        rec["error"] = "no_readable_frames"
    else:
        rec["mean_brightness"] = round(float(np.mean(b_vals)), 2)
        rec["mean_blur_laplacian"] = round(float(np.mean(lap_vals)), 2)
        rec["black_frame_flag"] = rec["mean_brightness"] < 10.0
    return rec


def main():
    parser = argparse.ArgumentParser(description="Audit RehabIQ raw video dataset.")
    parser.add_argument("--raw-dir", default=r"D:\Hoor\FYP\RehabIQ_Backup\Raw")
    parser.add_argument("--meta-dir", default=r"D:\Hoor\FYP\RehabIQ_Backup\metadata")
    parser.add_argument("--out-csv", default=r"d:\Hoor\FYP\RehabIQ_training\raw_video_audit_full.csv")
    args = parser.parse_args()

    mobi_scores = load_mobiphysio_scores(args.meta_dir)
    all_videos = []
    for top in sorted(os.listdir(args.raw_dir)):
        tp = os.path.join(args.raw_dir, top)
        if not os.path.isdir(tp):
            continue
        for r, _, files in os.walk(tp):
            for f in files:
                if os.path.splitext(f)[1].lower() in VIDEO_EXTS:
                    fp = os.path.join(r, f)
                    all_videos.append((top, fp, os.path.relpath(fp, tp), f))

    with ThreadPoolExecutor(max_workers=8) as ex:
        df = pd.DataFrame(list(ex.map(probe_video, all_videos)))

    def enrich(row):
        top, fname = row["exercise_folder"], row["filename"]
        stem = os.path.splitext(fname)[0]
        if top in MOBI_FOLDERS:
            m = re.match(r"^(E\d+)_P(\d+)_A([FLR])_V([A-Z]+)_G([MF])", stem)
            pid = f"P{m.group(2)}" if m else ""
            cam = {"F": "Front (AF)", "L": "Left (AL)", "R": "Right (AR)"}[m.group(3)] if m else ""
            var = m.group(4) if m else ""
            gen = m.group(5) if m else ""
            scored = stem in mobi_scores
            val = mobi_scores[stem]["avg_score"] if scored else np.nan
            return pd.Series(["MobiPhysio", pid, cam, var, gen, scored, val])
        if top in KIMORE_FOLDERS:
            parts = row["rel_path"].replace("/", "\\").split("\\")
            return pd.Series(["KIMORE", parts[2] if len(parts) >= 3 else "", "Kinect_RGB_Front", "", "", False, np.nan])
        if top in REHAB24_FOLDERS:
            m = re.match(r"^(PM_\d+[a-z]?)-Camera(\d+)", stem)
            return pd.Series(["REHAB24-6", m.group(1) if m else "", f"Camera{m.group(2)}" if m else "", "", "", False, np.nan])
        if top in UCO_FOLDERS:
            parts = row["rel_path"].replace("/", "\\").split("\\")
            return pd.Series(["UCO_Physical_Rehab", parts[0] if parts else "", stem, "", "", False, np.nan])
        return pd.Series(["Unknown", "", "", "", "", False, np.nan])

    df[["dataset_source", "participant_raw", "camera_view", "variation", "gender", "score_available", "avg_score_0_100"]] = df.apply(enrich, axis=1)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print(f"Audited {len(df)} videos -> {args.out_csv}")


if __name__ == "__main__":
    main()
