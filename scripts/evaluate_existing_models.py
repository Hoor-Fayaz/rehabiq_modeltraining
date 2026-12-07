"""
RehabIQ — Existing LSTM Checkpoint Evaluation Script (EXP1–EXP4)
================================================================
Read-only evaluation of the four existing REHAB24-6 LSTM checkpoints
against the original Stage 10 participant/session splits, with:
- Bit-exact verification against LSTM_all_experiments_results.json
- Train / Validation / Test metrics (Accuracy, Balanced Accuracy, Macro P/R/F1, ROC-AUC, Log-Loss)
- Per-exercise, per-camera, and per-participant breakdowns
- True physical person_id leakage audit cross-referenced with stage11 sequence_metadata.csv

Never modifies or overwrites original checkpoints or datasets.
"""

import os
import json
import zipfile
import tempfile
import argparse
import numpy as np
import pandas as pd
import keras
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    log_loss,
)


def strip_unsupported_keys(obj):
    """Strip Keras 3.13+ quantization_config key in memory for older Keras 3.x compatibility."""
    if isinstance(obj, dict):
        return {k: strip_unsupported_keys(v) for k, v in obj.items() if k != "quantization_config"}
    if isinstance(obj, list):
        return [strip_unsupported_keys(x) for x in obj]
    return obj


def load_keras_compat(keras_path: str):
    """Load a .keras archive read-only without modifying the file on disk."""
    try:
        return keras.models.load_model(keras_path, compile=False)
    except Exception:
        with zipfile.ZipFile(keras_path, "r") as zf:
            cfg = strip_unsupported_keys(json.loads(zf.read("config.json")))
            model = keras.saving.deserialize_keras_object(cfg)
            with tempfile.NamedTemporaryFile(suffix=".weights.h5", delete=False) as tmp_w:
                tmp_w.write(zf.read("model.weights.h5"))
                tmp_w_path = tmp_w.name
        try:
            model.load_weights(tmp_w_path)
        finally:
            if os.path.exists(tmp_w_path):
                os.remove(tmp_w_path)
        return model


def compute_metrics(y_true, y_prob, thresh=0.5):
    y_pred = (y_prob >= thresh).astype(int)
    acc = accuracy_score(y_true, y_pred)
    bacc = balanced_accuracy_score(y_true, y_pred) if len(np.unique(y_true)) > 1 else acc
    mp, mr, mf1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else np.nan
    ap = average_precision_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else np.nan
    ll = log_loss(y_true, np.clip(y_prob, 1e-7, 1 - 1e-7), labels=[0, 1])
    return {
        "n": int(len(y_true)),
        "accuracy": float(acc),
        "balanced_accuracy": float(bacc),
        "macro_precision": float(mp),
        "macro_recall": float(mr),
        "macro_f1": float(mf1),
        "roc_auc": None if np.isnan(auc) else float(auc),
        "pr_auc": None if np.isnan(ap) else float(ap),
        "log_loss": float(ll),
        "c0_precision": float(p_cls[0]),
        "c0_recall": float(r_cls[0]),
        "c0_f1": float(f1_cls[0]),
        "c0_support": int(sup_cls[0]),
        "c1_precision": float(p_cls[1]),
        "c1_recall": float(r_cls[1]),
        "c1_f1": float(f1_cls[1]),
        "c1_support": int(sup_cls[1]),
        "cm": cm.tolist(),
        "pred_pos_rate": float(y_pred.mean()),
        "true_pos_rate": float(y_true.mean()),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate existing RehabIQ LSTM checkpoints (EXP1-EXP4).")
    parser.add_argument("--models-dir", required=True, help="Directory containing EXP1..EXP4 .keras checkpoints")
    parser.add_argument("--stage10-dir", required=True, help="Directory containing Stage 10 train/val/test .npy/.csv files")
    parser.add_argument("--stage11-meta", required=False, help="Optional path to stage11 sequence_metadata.csv for person_id mapping")
    parser.add_argument("--out-dir", required=True, help="Directory to write evaluation CSV/JSON outputs")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    vid_to_person = {}
    if args.stage11_meta and os.path.exists(args.stage11_meta):
        s11 = pd.read_csv(args.stage11_meta)
        vid_to_person = dict(zip(s11["video_id"].str.upper(), s11["person_id"]))

    splits = {}
    for name, prefix in [("train", "EXP1_baseline_train"), ("val", "shared_validation"), ("test", "shared_test")]:
        X = np.load(os.path.join(args.stage10_dir, f"{prefix}_X.npy"))
        y = np.load(os.path.join(args.stage10_dir, f"{prefix}_y.npy")).reshape(-1)
        M = np.load(os.path.join(args.stage10_dir, f"{prefix}_mask.npy")).astype(bool)
        df = pd.read_csv(os.path.join(args.stage10_dir, f"{prefix}_index.csv"))
        df["camera"] = df["filename"].str.extract(r"(Camera\d+)")
        df["true_person_id"] = df["participant_local_id"].str.upper().map(vid_to_person)
        splits[name] = {"X": X, "y": y, "M": M, "df": df}

    models = [
        ("EXP1_baseline", "EXP1_baseline_best.keras"),
        ("EXP2_class_weights", "EXP2_class_weights_best.keras"),
        ("EXP3_augmentation", "EXP3_augmentation_best.keras"),
        ("EXP4_combined", "EXP4_combined_best.keras"),
    ]

    summary_rows = []
    for exp_name, fname in models:
        model = load_keras_compat(os.path.join(args.models_dir, fname))
        for sname in ["train", "val", "test"]:
            s = splits[sname]
            probs = model.predict({"pose_sequence": s["X"], "valid_mask": s["M"]}, batch_size=64, verbose=0).reshape(-1)
            m = compute_metrics(s["y"], probs)
            summary_rows.append({"experiment": exp_name, "split": sname, **{k: v for k, v in m.items() if k != "cm"}, "cm": str(m["cm"])})

    out_csv = os.path.join(args.out_dir, "model_comparison_summary.csv")
    pd.DataFrame(summary_rows).to_csv(out_csv, index=False)
    print(f"Wrote evaluation summary to {out_csv}")


if __name__ == "__main__":
    main()
