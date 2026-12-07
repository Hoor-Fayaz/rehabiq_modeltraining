"""
RehabIQ — Stage 1 Exercise Recognition Inference Helper
=======================================================
Loads the trained Stage 1 8-class exercise recognizer from
D:\\Hoor\\FYP\\RehabIQ_training\\models\\stage1_exercise_recognition\\
and routes a raw hip-centered COCO-17 pose sequence (T, 17, 4) or (T, 68)
to the predicted exercise and Stage 2 evaluator target.
"""

import os
import json
import numpy as np
import keras


def resample_sequence_uniform_144(seq_xyz: np.ndarray, valid_mask: np.ndarray = None) -> np.ndarray:
    if valid_mask is not None:
        valid_pts = seq_xyz[np.asarray(valid_mask, dtype=bool)]
    else:
        valid_pts = seq_xyz
    L = len(valid_pts)
    if L == 144:
        return valid_pts.astype(np.float32)
    if L < 2:
        return np.repeat(valid_pts[:1], 144, axis=0).astype(np.float32)
    src_t = np.linspace(0.0, 1.0, L)
    dst_t = np.linspace(0.0, 1.0, 144)
    flat = valid_pts.reshape(L, -1)
    out = np.empty((144, flat.shape[1]), dtype=np.float32)
    for c in range(flat.shape[1]):
        out[:, c] = np.interp(dst_t, src_t, flat[:, c])
    return out.reshape(144, 17, 3)


def normalize_torso_scale(xyz_144: np.ndarray) -> np.ndarray:
    P = xyz_144.copy().astype(np.float32)
    mid_hip = 0.5 * (P[:, 11:12, :] + P[:, 12:13, :])
    P = P - mid_hip
    mid_sh = 0.5 * (P[:, 5, :] + P[:, 6, :])
    torso_lens = np.linalg.norm(mid_sh, axis=-1)
    med_len = float(np.median(torso_lens[torso_lens > 1e-4])) if np.any(torso_lens > 1e-4) else 1.0
    P = P / max(med_len, 1e-3)
    return np.clip(P, -4.0, 4.0)


def _angle_3pts(a, b, c, eps=1e-6):
    v1, v2 = a - b, c - b
    n1 = np.linalg.norm(v1, axis=-1) + eps
    n2 = np.linalg.norm(v2, axis=-1) + eps
    return np.arccos(np.clip(np.sum(v1 * v2, axis=-1) / (n1 * n2), -1.0, 1.0)) / np.pi


def build_stage1_features(xyz_batch: np.ndarray) -> np.ndarray:
    P = xyz_batch
    l_sh, r_sh = P[:, :, 5], P[:, :, 6]
    l_el, r_el = P[:, :, 7], P[:, :, 8]
    l_wr, r_wr = P[:, :, 9], P[:, :, 10]
    l_hip, r_hip = P[:, :, 11], P[:, :, 12]
    l_kn, r_kn = P[:, :, 13], P[:, :, 14]
    l_an, r_an = P[:, :, 15], P[:, :, 16]
    mid_sh = 0.5 * (l_sh + r_sh)
    mid_hip = 0.5 * (l_hip + r_hip)
    torso_vec = mid_sh - mid_hip
    torso_norm = np.linalg.norm(torso_vec, axis=-1) + 1e-6

    kin = np.stack([
        _angle_3pts(l_hip, l_sh, l_el),
        _angle_3pts(r_hip, r_sh, r_el),
        _angle_3pts(l_sh, l_el, l_wr),
        _angle_3pts(r_sh, r_el, r_wr),
        _angle_3pts(l_sh, l_hip, l_kn),
        _angle_3pts(r_sh, r_hip, r_kn),
        _angle_3pts(l_hip, l_kn, l_an),
        _angle_3pts(r_hip, r_kn, r_an),
        _angle_3pts(l_an, mid_hip, r_an),
        torso_vec[..., 0] / torso_norm,
        torso_vec[..., 1] / torso_norm,
        l_wr[..., 1] - l_sh[..., 1],
        r_wr[..., 1] - r_sh[..., 1],
        np.linalg.norm(l_wr - r_wr, axis=-1),
        np.linalg.norm(l_an - r_an, axis=-1),
        np.abs(l_kn[..., 1] - r_kn[..., 1]),
    ], axis=-1).astype(np.float32)

    return np.concatenate([P.reshape(P.shape[0], 144, 51).astype(np.float32), kin], axis=-1)


class Stage1ExerciseRecognizer:
    def __init__(self, model_dir: str = r"D:\Hoor\FYP\RehabIQ_training\models\stage1_exercise_recognition"):
        self.model_dir = model_dir
        with open(os.path.join(model_dir, "label_mapping.json")) as f:
            self.label_map = json.load(f)
        with open(os.path.join(model_dir, "model_config_and_scaler.json")) as f:
            self.config = json.load(f)
        self.mu = np.asarray(self.config["scaler_mean"], dtype=np.float32).reshape(1, 1, -1)
        self.sd = np.asarray(self.config["scaler_std"], dtype=np.float32).reshape(1, 1, -1)
        self.model = keras.models.load_model(os.path.join(model_dir, "stage1_exercise_recognition_best.keras"), compile=False)

    def predict(self, pose_seq: np.ndarray, valid_mask: np.ndarray = None) -> dict:
        arr = np.asarray(pose_seq, dtype=np.float32)
        if arr.ndim == 2 and arr.shape[1] == 68:
            arr = arr.reshape(-1, 17, 4)
        xyz = arr[:, :, :3]
        xyz_144 = normalize_torso_scale(resample_sequence_uniform_144(xyz, valid_mask))[None, :, :, :]
        feat = (build_stage1_features(xyz_144) - self.mu) / self.sd
        probs = self.model.predict(feat, verbose=0)[0]
        top_idx = int(np.argmax(probs))
        ex_name = self.label_map["id_to_label"][str(top_idx)]
        return {
            "predicted_exercise": ex_name,
            "class_id": top_idx,
            "confidence": round(float(probs[top_idx]), 4),
            "stage2_target": self.label_map["stage2_routing_targets"][ex_name],
            "all_probabilities": {
                self.label_map["id_to_label"][str(i)]: round(float(probs[i]), 4)
                for i in range(len(probs))
            },
        }
