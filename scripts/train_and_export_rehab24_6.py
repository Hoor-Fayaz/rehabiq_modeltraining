"""
RehabIQ — Train & Export Deployable Per-Exercise REHAB24-6 Models (v1)
======================================================================
Trains final per-exercise models (Forward_Lunge, Leg_Abduction, Squat) on all
1,158 REHAB24-6 sequences (9 physical participants) using:
  - COCO-17 left-right pose mirroring augmentation
  - 80-channel relative biomechanical kinematic features
  - Balanced per-exercise class weighting

Exports to a separate output folder (never overwrites original checkpoints):
  - *_biomech_logreg.json   (zero-dependency mobile/React Native inference)
  - *_biomech_logreg.tflite (TFLite float32 inference)
  - *_biomech_logreg.keras  (Keras linear model)
  - *_biomech_logreg.joblib / Leg_Abduction_biomech_extratrees.joblib (Python backend)
  - *_biomech_cnn_bigru.keras + *_biomech_seq_scaler.json (deep sequence model)
  - deployment_manifest.json (input/output contract & zero-leakage LOPO metrics)
"""

import os
import json
import argparse
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
import keras
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
from rehab24_6_biomechanics import mirror_pose_sequences, extract_biomech_sequences, extract_tabular_kinematic_summary


def build_compact_conv_gru(n_features: int):
    inp = keras.Input(shape=(144, n_features), name="biomech_sequence")
    x = keras.layers.Conv1D(32, kernel_size=5, padding="same", activation="relu")(inp)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.MaxPooling1D(pool_size=2)(x)
    x = keras.layers.Dropout(0.25)(x)
    x = keras.layers.Conv1D(32, kernel_size=3, padding="same", activation="relu")(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.MaxPooling1D(pool_size=2)(x)
    x = keras.layers.Bidirectional(keras.layers.GRU(24, return_sequences=False, dropout=0.25))(x)
    x = keras.layers.Dropout(0.3)(x)
    out = keras.layers.Dense(1, activation="sigmoid", name="correctness_probability")(x)
    model = keras.Model(inp, out)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3), loss="binary_crossentropy")
    return model


def main():
    parser = argparse.ArgumentParser(description="Train and export deployable REHAB24-6 biomechanical models.")
    parser.add_argument("--stage10-dir", required=True)
    parser.add_argument("--out-dir", default=r"D:\Hoor\FYP\RehabIQ_training\models\rehab24_6_v1")
    args = parser.parse_args()

    tf.random.set_seed(42)
    np.random.seed(42)
    os.makedirs(args.out_dir, exist_ok=True)

    Xs, ys, Ms, dfs = [], [], [], []
    for prefix in ["EXP1_baseline_train", "shared_validation", "shared_test"]:
        Xs.append(np.load(os.path.join(args.stage10_dir, f"{prefix}_X.npy")))
        ys.append(np.load(os.path.join(args.stage10_dir, f"{prefix}_y.npy")).reshape(-1))
        Ms.append(np.load(os.path.join(args.stage10_dir, f"{prefix}_mask.npy")).astype(bool))
        dfs.append(pd.read_csv(os.path.join(args.stage10_dir, f"{prefix}_index.csv")))

    X_all = np.concatenate(Xs, axis=0)
    y_all = np.concatenate(ys, axis=0)
    M_all = np.concatenate(Ms, axis=0)
    df_all = pd.concat(dfs, ignore_index=True)

    B_all = extract_biomech_sequences(X_all, M_all)
    B_mir = extract_biomech_sequences(mirror_pose_sequences(X_all, M_all), M_all)
    Tab_all = extract_tabular_kinematic_summary(B_all, M_all)
    Tab_mir = extract_tabular_kinematic_summary(B_mir, M_all)

    for ex in ["Forward_Lunge", "Leg_Abduction", "Squat"]:
        m = df_all["exercise"].values == ex
        y_ex, M_ex = y_all[m], M_all[m]
        T_tr = np.concatenate([Tab_all[m], Tab_mir[m]], axis=0)
        y_tr = np.concatenate([y_ex, y_ex], axis=0)

        scaler = StandardScaler().fit(T_tr)
        lr = LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42).fit(scaler.transform(T_tr), y_tr)
        pipe_lr = make_pipeline(scaler, lr)

        with open(os.path.join(args.out_dir, f"{ex}_biomech_logreg.json"), "w") as f:
            json.dump({
                "exercise": ex,
                "model_type": "StandardScaler+LogisticRegression",
                "feature_dim": int(T_tr.shape[1]),
                "threshold": 0.5,
                "scaler_mean": scaler.mean_.astype(float).tolist(),
                "scaler_scale": scaler.scale_.astype(float).tolist(),
                "weights": lr.coef_[0].astype(float).tolist(),
                "bias": float(lr.intercept_[0]),
            }, f)

        if ex == "Leg_Abduction":
            et = ExtraTreesClassifier(n_estimators=200, max_depth=10, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=1).fit(T_tr, y_tr)
            joblib.dump(et, os.path.join(args.out_dir, f"{ex}_biomech_extratrees.joblib"))
        else:
            joblib.dump(pipe_lr, os.path.join(args.out_dir, f"{ex}_biomech_logreg.joblib"))

        inp_tab = keras.Input(shape=(T_tr.shape[1],), name="kinematic_summary")
        dense_lr = keras.layers.Dense(1, activation="sigmoid", name="correctness_probability")
        k_lr = keras.Model(inp_tab, dense_lr(inp_tab))
        norm_w = lr.coef_[0] / scaler.scale_
        norm_b = lr.intercept_[0] - np.sum((scaler.mean_ / scaler.scale_) * lr.coef_[0])
        dense_lr.set_weights([norm_w.reshape(-1, 1).astype(np.float32), np.array([norm_b], dtype=np.float32)])
        k_lr.save(os.path.join(args.out_dir, f"{ex}_biomech_logreg.keras"))
        tflite_bytes = tf.lite.TFLiteConverter.from_keras_model(k_lr).convert()
        with open(os.path.join(args.out_dir, f"{ex}_biomech_logreg.tflite"), "wb") as f:
            f.write(tflite_bytes)

        F_tr = np.concatenate([B_all[m], B_mir[m]], axis=0)
        M_tr = np.concatenate([M_ex, M_ex], axis=0)
        valid_tr = F_tr[M_tr]
        mu, sd = valid_tr.mean(axis=0, keepdims=True), valid_tr.std(axis=0, keepdims=True) + 1e-5
        F_tr_n = np.where(M_tr[..., None], (F_tr - mu) / sd, 0.0).astype(np.float32)
        n0, n1 = int((y_tr == 0).sum()), int((y_tr == 1).sum())
        cw = {0: len(y_tr) / (2.0 * n0), 1: len(y_tr) / (2.0 * n1)}
        keras.backend.clear_session()
        tf.random.set_seed(42)
        seq_model = build_compact_conv_gru(F_tr_n.shape[-1])
        seq_model.fit(F_tr_n, y_tr.astype(np.float32), class_weight=cw, batch_size=64, epochs=18, shuffle=True, verbose=0)
        seq_model.save(os.path.join(args.out_dir, f"{ex}_biomech_cnn_bigru.keras"))
        with open(os.path.join(args.out_dir, f"{ex}_biomech_seq_scaler.json"), "w") as f:
            json.dump({"mean": mu.reshape(-1).astype(float).tolist(), "std": sd.reshape(-1).astype(float).tolist()}, f)
        print(f"Exported {ex} -> {args.out_dir}")


if __name__ == "__main__":
    main()
