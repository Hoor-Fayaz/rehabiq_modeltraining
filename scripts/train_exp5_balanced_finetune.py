"""
RehabIQ — EXP5 Minimal Justified Fine-Tune (Per-Exercise Balanced Sample Weights)
=================================================================================
Reuses the strongest existing checkpoint (EXP4_combined_best.keras) without
overwriting any original checkpoint. Applies per-exercise balanced sample weights
computed strictly on the training split + light Gaussian jitter on valid xyz
coordinates, selecting the best epoch strictly on Validation mean per-exercise
Macro-F1 (never touching the held-out test set during selection).

Note: For future retraining after new data collection, replace the Stage 10
PM_xxx split with a strict physical person_id GroupKFold / GroupSplit.
"""

import os
import json
import zipfile
import tempfile
import argparse
import numpy as np
import pandas as pd
import tensorflow as tf
import keras
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    roc_auc_score,
    log_loss,
)


def strip_unsupported_keys(obj):
    if isinstance(obj, dict):
        return {k: strip_unsupported_keys(v) for k, v in obj.items() if k != "quantization_config"}
    if isinstance(obj, list):
        return [strip_unsupported_keys(x) for x in obj]
    return obj


def load_keras_compat(keras_path: str):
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


def compute_per_exercise_weights(df_tr: pd.DataFrame, y_tr: np.ndarray):
    n_tr = len(y_tr)
    n_ex = df_tr["exercise"].nunique()
    weights = np.zeros(n_tr, dtype=np.float32)
    table = {}
    for ex in sorted(df_tr["exercise"].unique()):
        for cls in [0, 1]:
            mask = (df_tr["exercise"].values == ex) & (y_tr == cls)
            cnt = int(mask.sum())
            w = n_tr / (n_ex * 2.0 * cnt)
            weights[mask] = w
            table[f"{ex}_c{cls}"] = {"count": cnt, "weight": round(float(w), 4)}
    return weights, table


def main():
    parser = argparse.ArgumentParser(description="EXP5 minimal fine-tune reusing EXP4_combined_best.keras.")
    parser.add_argument("--base-checkpoint", required=True, help="Path to EXP4_combined_best.keras")
    parser.add_argument("--stage10-dir", required=True, help="Directory with Stage 10 train/val/test arrays")
    parser.add_argument("--out-dir", required=True, help="Separate output directory for EXP5 checkpoint and logs")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    tf.random.set_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    X_tr = np.load(os.path.join(args.stage10_dir, "EXP1_baseline_train_X.npy"))
    y_tr = np.load(os.path.join(args.stage10_dir, "EXP1_baseline_train_y.npy")).reshape(-1).astype(np.float32)
    M_tr = np.load(os.path.join(args.stage10_dir, "EXP1_baseline_train_mask.npy")).astype(bool)
    df_tr = pd.read_csv(os.path.join(args.stage10_dir, "EXP1_baseline_train_index.csv"))

    X_va = np.load(os.path.join(args.stage10_dir, "shared_validation_X.npy"))
    y_va = np.load(os.path.join(args.stage10_dir, "shared_validation_y.npy")).reshape(-1).astype(np.float32)
    M_va = np.load(os.path.join(args.stage10_dir, "shared_validation_mask.npy")).astype(bool)
    df_va = pd.read_csv(os.path.join(args.stage10_dir, "shared_validation_index.csv"))

    sample_weights, weight_table = compute_per_exercise_weights(df_tr, y_tr)

    rng = np.random.default_rng(args.seed)
    X_aug = X_tr.copy()
    X_aug_4d = X_aug.reshape(-1, 144, 17, 4)
    noise = rng.normal(0.0, 0.015, size=X_aug_4d[:, :, :, :3].shape).astype(np.float32)
    X_aug_4d[:, :, :, :3] = np.where(M_tr[:, :, None, None], X_aug_4d[:, :, :, :3] + noise, 0.0)
    X_aug = X_aug_4d.reshape(X_tr.shape)

    model = load_keras_compat(args.base_checkpoint)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=args.lr), loss="binary_crossentropy", metrics=["accuracy"])

    best_key = (-1.0, -1.0)
    best_epoch = 0
    best_weights = None
    history_rows = []

    for epoch in range(1, args.epochs + 1):
        X_ep = X_tr if (epoch % 2 == 1) else X_aug
        hist = model.fit(
            {"pose_sequence": X_ep, "valid_mask": M_tr},
            y_tr,
            sample_weight=sample_weights,
            batch_size=64,
            epochs=1,
            shuffle=True,
            verbose=0,
        )
        p_va = model.predict({"pose_sequence": X_va, "valid_mask": M_va}, batch_size=64, verbose=0).reshape(-1)
        yp_va = (p_va >= 0.5).astype(int)
        va_mf1 = precision_recall_fscore_support(y_va, yp_va, average="macro", zero_division=0)[2]
        ex_mf1s = [
            precision_recall_fscore_support(y_va[g.index], yp_va[g.index], average="macro", zero_division=0)[2]
            for _, g in df_va.groupby("exercise")
        ]
        mean_ex_mf1 = float(np.mean(ex_mf1s))
        history_rows.append({
            "epoch": epoch,
            "train_loss": float(hist.history["loss"][0]),
            "val_loss": float(log_loss(y_va, np.clip(p_va, 1e-7, 1 - 1e-7))),
            "val_acc": float(accuracy_score(y_va, yp_va)),
            "val_macro_f1": float(va_mf1),
            "val_mean_ex_macro_f1": mean_ex_mf1,
            "val_auc": float(roc_auc_score(y_va, p_va)),
        })
        key = (round(mean_ex_mf1, 5), round(float(va_mf1), 5))
        if key > best_key:
            best_key = key
            best_epoch = epoch
            best_weights = model.get_weights()

    model.set_weights(best_weights)
    model.save(os.path.join(args.out_dir, "EXP5_per_exercise_balanced_finetune_best.keras"))
    pd.DataFrame(history_rows).to_csv(os.path.join(args.out_dir, "EXP5_history.csv"), index=False)
    print(f"Saved EXP5 best epoch {best_epoch} to {args.out_dir}")


if __name__ == "__main__":
    main()
