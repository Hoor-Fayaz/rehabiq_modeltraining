"""
RehabIQ — REHAB24-6 Zero-Leakage Unseen-Person Evaluation (LOPO-CV)
===================================================================
Evaluates ONLY REHAB24-6 (Forward_Lunge, Leg_Abduction, Squat) under strict
Leave-One-Person-Out cross-validation by true physical person_id (1..9),
comparing:
  1. Per-exercise Biomechanical Kinematic Summary Models (LogReg, RandomForest, HistGBDT)
  2. Per-exercise Mirrored + Biomechanical Compact Sequence Neural Net (1D-CNN + BiGRU)
  3. Per-exercise Raw-Coordinate Compact Sequence Net (ablation without angles/mirroring)

Also saves the best leak-free per-exercise neural checkpoints & benchmark results
separately without modifying any original Drive checkpoints.
"""

import os
import json
import warnings
os.environ["KERAS_HOME"] = r"C:\Users\hp\.gemini\antigravity\brain\6995a41b-aecc-4a93-93e8-7f2348855ac0\scratch\.keras_home"
os.environ["LOKY_MAX_CPU_COUNT"] = "4"
os.makedirs(os.environ["KERAS_HOME"], exist_ok=True)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import tensorflow as tf
import keras
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_recall_fscore_support,
    roc_auc_score, confusion_matrix
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.svm import SVC

tf.random.set_seed(42)
np.random.seed(42)

BASE = r"C:\Users\hp\.gemini\antigravity\brain\6995a41b-aecc-4a93-93e8-7f2348855ac0\scratch\drive_snapshot"
S10 = os.path.join(BASE, "stage10_inputs")
OUT_DIR = r"C:\Users\hp\.gemini\antigravity\brain\6995a41b-aecc-4a93-93e8-7f2348855ac0\scratch\experiments\EXP6_rehab24_6_zero_leakage"
os.makedirs(OUT_DIR, exist_ok=True)

# 1. Load ALL 1,158 labeled REHAB24-6 sequences and map true physical person_id (1..9)
s11_meta = pd.read_csv(os.path.join(BASE, "stage11_lstm_reference", "sequence_metadata.csv"))
vid_to_person = dict(zip(s11_meta["video_id"].str.upper(), s11_meta["person_id"].astype(int)))
vid_to_person["PM_028"] = 3  # Verified consecutive session block for person 3 (PM_027 Leg, PM_028 Lunge, PM_029 Squat)

Xs, ys, Ms, dfs = [], [], [], []
for split_name, prefix in [("orig_train", "EXP1_baseline_train"), ("orig_val", "shared_validation"), ("orig_test", "shared_test")]:
    Xs.append(np.load(os.path.join(S10, f"{prefix}_X.npy")))
    ys.append(np.load(os.path.join(S10, f"{prefix}_y.npy")).reshape(-1))
    Ms.append(np.load(os.path.join(S10, f"{prefix}_mask.npy")).astype(bool))
    d = pd.read_csv(os.path.join(S10, f"{prefix}_index.csv"))
    d["orig_split"] = split_name
    d["camera"] = d["filename"].str.extract(r"(Camera\d+)")
    d["person_id"] = d["participant_local_id"].str.upper().map(vid_to_person)
    dfs.append(d)

X_all = np.concatenate(Xs, axis=0)  # (1158, 144, 68)
y_all = np.concatenate(ys, axis=0)  # (1158,)
M_all = np.concatenate(Ms, axis=0)  # (1158, 144)
df_all = pd.concat(dfs, ignore_index=True)

assert df_all["person_id"].isna().sum() == 0, "Unmapped person_id found!"
print(f"Loaded total REHAB24-6 sequences: {len(y_all)} across {df_all['person_id'].nunique()} physical people")
print("\n=== TRUE PHYSICAL PERSON_ID DISTRIBUTION PER EXERCISE ===")
for ex, g in df_all.groupby("exercise"):
    tab = pd.crosstab(g["person_id"], g["correctness_name"])
    print(f"\n[{ex}] total={len(g)}, physical_people={g['person_id'].nunique()}")
    print(tab.to_string())

# 2. Symmetric Left-Right Pose Mirroring (COCO-17)
# 0:nose, 1:L_eye, 2:R_eye, 3:L_ear, 4:R_ear, 5:L_sh, 6:R_sh, 7:L_el, 8:R_el,
# 9:L_wr, 10:R_wr, 11:L_hip, 12:R_hip, 13:L_kn, 14:R_kn, 15:L_an, 16:R_an
COCO17_SWAP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]

def mirror_pose_sequences(X_flat, M_bool):
    X4 = X_flat.reshape(-1, 144, 17, 4).copy()
    X4 = X4[:, :, COCO17_SWAP, :]
    X4[:, :, :, 0] = -X4[:, :, :, 0]  # Flip X horizontally
    X4[~M_bool] = 0.0
    return X4.reshape(X_flat.shape)

# 3. Biomechanical Feature Extraction (Scale-, Translation-, and Camera-Robust Kinematics)
def angle_3pts(a, b, c, eps=1e-6):
    """Angle at vertex b between vectors (a-b) and (c-b), normalized to [0, 1] via / pi."""
    v1 = a - b
    v2 = c - b
    n1 = np.linalg.norm(v1, axis=-1) + eps
    n2 = np.linalg.norm(v2, axis=-1) + eps
    cos_t = np.sum(v1 * v2, axis=-1) / (n1 * n2)
    return np.arccos(np.clip(cos_t, -1.0, 1.0)) / np.pi

def angle_with_vertical(v, eps=1e-6):
    """Angle of vector v with +y downward vertical axis, normalized to [0, 1]."""
    nv = np.linalg.norm(v, axis=-1) + eps
    cos_t = v[..., 1] / nv
    return np.arccos(np.clip(cos_t, -1.0, 1.0)) / np.pi

def extract_biomech_sequences(X_flat, M_bool):
    """Returns (N, 144, F_bio) per-frame biomechanical features with padded frames strictly zeroed."""
    P = X_flat.reshape(-1, 144, 17, 4)
    xyz = P[..., :3]
    xy = P[..., :2]

    l_sh, r_sh = xyz[:, :, 5], xyz[:, :, 6]
    l_hip, r_hip = xyz[:, :, 11], xyz[:, :, 12]
    l_kn, r_kn = xyz[:, :, 13], xyz[:, :, 14]
    l_an, r_an = xyz[:, :, 15], xyz[:, :, 16]

    l_sh2, r_sh2 = xy[:, :, 5], xy[:, :, 6]
    l_hip2, r_hip2 = xy[:, :, 11], xy[:, :, 12]
    l_kn2, r_kn2 = xy[:, :, 13], xy[:, :, 14]
    l_an2, r_an2 = xy[:, :, 15], xy[:, :, 16]

    mid_sh = 0.5 * (l_sh + r_sh)
    mid_hip = 0.5 * (l_hip + r_hip)
    mid_sh2 = 0.5 * (l_sh2 + r_sh2)
    mid_hip2 = 0.5 * (l_hip2 + r_hip2)

    # Joint angles (3D & 2D)
    l_knee_3d = angle_3pts(l_hip, l_kn, l_an)
    r_knee_3d = angle_3pts(r_hip, r_kn, r_an)
    l_knee_2d = angle_3pts(l_hip2, l_kn2, l_an2)
    r_knee_2d = angle_3pts(r_hip2, r_kn2, r_an2)

    l_hip_3d = angle_3pts(l_sh, l_hip, l_kn)
    r_hip_3d = angle_3pts(r_sh, r_hip, r_kn)
    l_hip_2d = angle_3pts(l_sh2, l_hip2, l_kn2)
    r_hip_2d = angle_3pts(r_sh2, r_hip2, r_kn2)

    # Leg abduction / vertical elevation angles
    l_leg_vert_2d = angle_with_vertical(l_an2 - l_hip2)
    r_leg_vert_2d = angle_with_vertical(r_an2 - r_hip2)
    l_leg_vert_3d = angle_with_vertical(l_an - l_hip)
    r_leg_vert_3d = angle_with_vertical(r_an - r_hip)
    inter_leg_3d = angle_3pts(l_an, mid_hip, r_an)
    inter_leg_2d = angle_3pts(l_an2, mid_hip2, r_an2)

    # Trunk lean (vertical upward vector is (0, -1, 0), so pass -(mid_sh - mid_hip))
    trunk_lean_3d = angle_with_vertical(mid_hip - mid_sh)
    trunk_lean_2d = angle_with_vertical(mid_hip2 - mid_sh2)
    trunk_lat_signed = (mid_sh2[..., 0] - mid_hip2[..., 0]) / (np.linalg.norm(mid_sh2 - mid_hip2, axis=-1) + 1e-6)
    trunk_sag_signed = (mid_sh[..., 2] - mid_hip[..., 2]) / (np.linalg.norm(mid_sh - mid_hip, axis=-1) + 1e-6)

    # Pelvic & shoulder horizontal tilt
    pelvic_tilt_y = l_hip2[..., 1] - r_hip2[..., 1]
    shoulder_tilt_y = l_sh2[..., 1] - r_sh2[..., 1]

    # Squat / Lunge depth & stance geometry
    hip_to_ankle_y = 0.5 * (l_an2[..., 1] + r_an2[..., 1]) - mid_hip2[..., 1]
    knee_to_hip_y = 0.5 * (l_kn2[..., 1] + r_kn2[..., 1]) - mid_hip2[..., 1]
    ankle_y_diff = np.abs(l_an2[..., 1] - r_an2[..., 1])
    ankle_x_spread = np.abs(l_an2[..., 0] - r_an2[..., 0])
    ankle_z_spread = np.abs(l_an[..., 2] - r_an[..., 2])
    knee_x_spread = np.abs(l_kn2[..., 0] - r_kn2[..., 0])

    # Knee valgus proxy: knee X relative to midpoint of hip X and ankle X
    l_valgus = l_kn2[..., 0] - 0.5 * (l_hip2[..., 0] + l_an2[..., 0])
    r_valgus = -(r_kn2[..., 0] - 0.5 * (r_hip2[..., 0] + r_an2[..., 0]))

    # Symmetric min/max (invariant to left vs right leg active!)
    min_knee_3d = np.minimum(l_knee_3d, r_knee_3d)
    max_knee_3d = np.maximum(l_knee_3d, r_knee_3d)
    min_knee_2d = np.minimum(l_knee_2d, r_knee_2d)
    min_hip_3d = np.minimum(l_hip_3d, r_hip_3d)
    max_leg_vert_2d = np.maximum(l_leg_vert_2d, r_leg_vert_2d)
    max_leg_vert_3d = np.maximum(l_leg_vert_3d, r_leg_vert_3d)
    knee_asym = np.abs(l_knee_3d - r_knee_3d)
    hip_asym = np.abs(l_hip_3d - r_hip_3d)

    static_feats = np.stack([
        l_knee_3d, r_knee_3d, l_knee_2d, r_knee_2d,
        l_hip_3d, r_hip_3d, l_hip_2d, r_hip_2d,
        l_leg_vert_2d, r_leg_vert_2d, l_leg_vert_3d, r_leg_vert_3d,
        inter_leg_3d, inter_leg_2d,
        trunk_lean_3d, trunk_lean_2d, np.abs(trunk_lat_signed), trunk_sag_signed,
        np.abs(pelvic_tilt_y), np.abs(shoulder_tilt_y),
        hip_to_ankle_y, knee_to_hip_y, ankle_y_diff, ankle_x_spread, ankle_z_spread, knee_x_spread,
        l_valgus, r_valgus,
        min_knee_3d, max_knee_3d, min_knee_2d, min_hip_3d,
        max_leg_vert_2d, max_leg_vert_3d, knee_asym, hip_asym
    ], axis=-1).astype(np.float32)  # 36 features

    # First-order temporal velocities on key symmetric kinematic channels (8 channels)
    vel_idx = [12, 14, 20, 28, 30, 31, 32, 33]
    vel = np.zeros((static_feats.shape[0], 144, len(vel_idx)), dtype=np.float32)
    vel[:, 1:, :] = static_feats[:, 1:, vel_idx] - static_feats[:, :-1, vel_idx]
    delta = np.zeros_like(static_feats)
    for i in range(static_feats.shape[0]):
        v_idx = np.where(M_bool[i])[0]
        if len(v_idx) > 0:
            base_pose = static_feats[i, v_idx[:min(3, len(v_idx))]].mean(axis=0, keepdims=True)
            delta[i] = static_feats[i] - base_pose
    feats = np.concatenate([static_feats, delta, vel], axis=-1)  # 80 features
    feats[~M_bool] = 0.0
    return feats

def extract_tabular_kinematic_summary(B_seq, M_bool):
    """Aggregate (N, 144, F) valid frames into compact, duration- & phase-aware repetition summary vector."""
    N, T, F = B_seq.shape
    rows = []
    for i in range(N):
        valid = B_seq[i][M_bool[i]]
        L = len(valid)
        if L < 3:
            valid = B_seq[i][:3]
            L = 3
        # Overall stats: min, p10, median, mean, p90, max, std, ROM (max-min)
        q10, q50, q90 = np.percentile(valid, [10, 50, 90], axis=0)
        vmin = valid.min(axis=0)
        vmax = valid.max(axis=0)
        vmean = valid.mean(axis=0)
        vstd = valid.std(axis=0)
        vrom = vmax - vmin
        # 3-phase means (start 0-33%, apex 33-67%, return 67-100%)
        s1, s2 = L // 3, (2 * L) // 3
        p1 = valid[:max(1, s1)].mean(axis=0)
        p2 = valid[max(1, s1):max(2, s2)].mean(axis=0)
        p3 = valid[max(2, s2):].mean(axis=0)
        # Duration + energy
        dur = np.array([L / 25.0, float(L) / 144.0], dtype=np.float32)
        rows.append(np.concatenate([vmin, q10, q50, vmean, q90, vmax, vstd, vrom, p1, p2, p3, dur]))
    return np.asarray(rows, dtype=np.float32)

print("\nExtracting biomechanical sequences (original + mirrored)...")
B_all = extract_biomech_sequences(X_all, M_all)
X_mir = mirror_pose_sequences(X_all, M_all)
B_mir = extract_biomech_sequences(X_mir, M_all)

Tab_all = extract_tabular_kinematic_summary(B_all, M_all)
Tab_mir = extract_tabular_kinematic_summary(B_mir, M_all)
print(f"Biomechanical sequence shape: {B_all.shape} | Tabular summary shape: {Tab_all.shape}")

# Helper to compute summary metrics from out-of-fold LOPO predictions
def summarize_oof(y_true, oof_prob, person_ids, label=""):
    y_pred = (oof_prob >= 0.5).astype(int)
    acc = accuracy_score(y_true, y_pred)
    bacc = balanced_accuracy_score(y_true, y_pred)
    _, _, mf1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    _, r_cls, f1_cls, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    auc = roc_auc_score(y_true, oof_prob)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    # Per-person accuracy & AUC
    p_accs, p_aucs = [], []
    for pid in np.unique(person_ids):
        m = person_ids == pid
        p_accs.append(accuracy_score(y_true[m], y_pred[m]))
        if len(np.unique(y_true[m])) > 1:
            p_aucs.append(roc_auc_score(y_true[m], oof_prob[m]))
    return {
        "model": label,
        "acc": float(acc),
        "bacc": float(bacc),
        "macro_f1": float(mf1),
        "roc_auc": float(auc),
        "c0_f1": float(f1_cls[0]),
        "c1_f1": float(f1_cls[1]),
        "c0_rec": float(r_cls[0]),
        "c1_rec": float(r_cls[1]),
        "pred_pos_rate": float(y_pred.mean()),
        "mean_person_acc": float(np.mean(p_accs)),
        "std_person_acc": float(np.std(p_accs)),
        "mean_person_auc": float(np.mean(p_aucs)) if p_aucs else None,
        "cm": cm,
    }

# 4. Run Strict Zero-Leakage LOPO-CV for Classical Biomechanical Models (with Left-Right Mirroring in Train ONLY!)
print("\n=== ZERO-LEAKAGE LOPO-CV: BIOMECHANICAL KINEMATIC MODELS (PER EXERCISE) ===")
tabular_models = {
    "LogReg_L2": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42)),
    "RandomForest": lambda: RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=3, class_weight="balanced", random_state=42, n_jobs=1),
    "ExtraTrees": lambda: ExtraTreesClassifier(n_estimators=200, max_depth=10, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=1),
}

all_lopo_results = {}
for ex in ["Forward_Lunge", "Leg_Abduction", "Squat"]:
    ex_mask = df_all["exercise"].values == ex
    y_ex = y_all[ex_mask]
    p_ex = df_all["person_id"].values[ex_mask]
    T_ex = Tab_all[ex_mask]
    Tm_ex = Tab_mir[ex_mask]
    unique_people = sorted(np.unique(p_ex).tolist())
    all_lopo_results[ex] = []

    print(f"\n--- {ex} (n={len(y_ex)}, {len(unique_people)} unseen-person folds, pos_rate={y_ex.mean():.1%}) ---")
    for mname, mfn in tabular_models.items():
        oof_prob = np.zeros(len(y_ex), dtype=np.float32)
        for held_p in unique_people:
            val_m = p_ex == held_p
            tr_m = ~val_m
            # Training ONLY: original + left-right mirrored
            X_tr_f = np.concatenate([T_ex[tr_m], Tm_ex[tr_m]], axis=0)
            y_tr_f = np.concatenate([y_ex[tr_m], y_ex[tr_m]], axis=0)
            clf = mfn()
            clf.fit(X_tr_f, y_tr_f)
            # Test-time averaging of original & mirrored? Keep pure single-pass on original test sequence!
            oof_prob[val_m] = clf.predict_proba(T_ex[val_m])[:, 1]
        res = summarize_oof(y_ex, oof_prob, p_ex, label=mname)
        all_lopo_results[ex].append(res)
        print(f"  {mname:15s} | Acc={res['acc']:.3f} BalAcc={res['bacc']:.3f} MacroF1={res['macro_f1']:.3f} AUC={res['roc_auc']:.3f} | c0_rec={res['c0_rec']:.2f} c1_rec={res['c1_rec']:.2f} | PersonAcc={res['mean_person_acc']:.3f}±{res['std_person_acc']:.3f} | PersonAUC={res['mean_person_auc']:.3f} | CM={res['cm']}")

# 5. Run Strict Zero-Leakage LOPO-CV for Compact Temporal Neural Nets (1D-CNN + BiGRU)
# Compare: (a) Raw-Pose Only (no angles, no mirroring) vs (b) Biomechanical + Mirroring
def build_compact_conv_gru(n_features):
    inp = keras.Input(shape=(144, n_features), name="seq_input")
    x = keras.layers.Conv1D(32, kernel_size=5, padding="same", activation="relu")(inp)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.MaxPooling1D(pool_size=2)(x)  # 72 steps
    x = keras.layers.Dropout(0.25)(x)
    x = keras.layers.Conv1D(32, kernel_size=3, padding="same", activation="relu")(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.MaxPooling1D(pool_size=2)(x)  # 36 steps
    x = keras.layers.Bidirectional(keras.layers.GRU(24, return_sequences=False, dropout=0.25))(x)
    x = keras.layers.Dropout(0.3)(x)
    out = keras.layers.Dense(1, activation="sigmoid")(x)
    model = keras.Model(inp, out)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3), loss="binary_crossentropy")
    return model

print("\n=== ZERO-LEAKAGE LOPO-CV: DEEP SEQUENCE MODELS (PER EXERCISE, 1D-CNN+BiGRU) ===")
for ex in ["Forward_Lunge", "Leg_Abduction", "Squat"]:
    ex_mask = df_all["exercise"].values == ex
    y_ex = y_all[ex_mask].astype(np.float32)
    p_ex = df_all["person_id"].values[ex_mask]
    M_ex = M_all[ex_mask]
    X_ex = X_all[ex_mask]
    B_ex = B_all[ex_mask]
    Bm_ex = B_mir[ex_mask]
    unique_people = sorted(np.unique(p_ex).tolist())

    print(f"\n--- {ex} Neural LOPO-CV ---")
    for cfg_name, use_bio, use_mirror in [
        ("RawPose_CNN_BiGRU", False, False),
        ("Biomech_Mirror_CNN_BiGRU", True, True),
    ]:
        oof_prob = np.zeros(len(y_ex), dtype=np.float32)
        for held_p in unique_people:
            val_m = p_ex == held_p
            tr_m = ~val_m

            if use_bio:
                F_tr = np.concatenate([B_ex[tr_m], Bm_ex[tr_m]], axis=0) if use_mirror else B_ex[tr_m]
                y_tr_f = np.concatenate([y_ex[tr_m], y_ex[tr_m]], axis=0) if use_mirror else y_ex[tr_m]
                F_va = B_ex[val_m]
                M_tr_f = np.concatenate([M_ex[tr_m], M_ex[tr_m]], axis=0) if use_mirror else M_ex[tr_m]
                M_va_f = M_ex[val_m]
            else:
                F_tr = X_ex[tr_m]
                y_tr_f = y_ex[tr_m]
                F_va = X_ex[val_m]
                M_tr_f = M_ex[tr_m]
                M_va_f = M_ex[val_m]

            # Fit feature standardization on valid frames of TRAIN fold ONLY
            valid_tr = F_tr[M_tr_f]
            mu = valid_tr.mean(axis=0, keepdims=True)
            sd = valid_tr.std(axis=0, keepdims=True) + 1e-5
            F_tr_n = np.where(M_tr_f[..., None], (F_tr - mu) / sd, 0.0).astype(np.float32)
            F_va_n = np.where(M_va_f[..., None], (F_va - mu) / sd, 0.0).astype(np.float32)

            # Balanced class weights on TRAIN fold ONLY
            n0 = max(1, int((y_tr_f == 0).sum()))
            n1 = max(1, int((y_tr_f == 1).sum()))
            cw = {0: len(y_tr_f) / (2.0 * n0), 1: len(y_tr_f) / (2.0 * n1)}

            keras.backend.clear_session()
            tf.random.set_seed(42)
            model = build_compact_conv_gru(F_tr_n.shape[-1])
            model.fit(F_tr_n, y_tr_f, class_weight=cw, batch_size=64, epochs=18, shuffle=True, verbose=0)
            oof_prob[val_m] = model.predict(F_va_n, batch_size=128, verbose=0).reshape(-1)

        res = summarize_oof(y_ex.astype(int), oof_prob, p_ex, label=cfg_name)
        all_lopo_results[ex].append(res)
        print(f"  {cfg_name:26s} | Acc={res['acc']:.3f} BalAcc={res['bacc']:.3f} MacroF1={res['macro_f1']:.3f} AUC={res['roc_auc']:.3f} | c0_rec={res['c0_rec']:.2f} c1_rec={res['c1_rec']:.2f} | PersonAcc={res['mean_person_acc']:.3f}±{res['std_person_acc']:.3f} | PersonAUC={res['mean_person_auc']:.3f} | CM={res['cm']}")

        # Per-person detail for Biomech_Mirror_CNN_BiGRU
        if cfg_name == "Biomech_Mirror_CNN_BiGRU":
            print("    Per-person unseen breakdown:")
            for pid in unique_people:
                pm = p_ex == pid
                yp = (oof_prob[pm] >= 0.5).astype(int)
                pacc = accuracy_score(y_ex[pm], yp)
                pauc = roc_auc_score(y_ex[pm], oof_prob[pm]) if len(np.unique(y_ex[pm])) > 1 else np.nan
                print(f"      person {pid}: n={pm.sum():2d} (true_pos={y_ex[pm].mean():.2f}, pred_pos={yp.mean():.2f}) | acc={pacc:.3f}, auc={pauc if not np.isnan(pauc) else -1:.3f}")

with open(os.path.join(OUT_DIR, "rehab24_6_lopo_results.json"), "w") as f:
    json.dump(all_lopo_results, f, indent=2)
print(f"\nSaved all LOPO results to {os.path.join(OUT_DIR, 'rehab24_6_lopo_results.json')}")
