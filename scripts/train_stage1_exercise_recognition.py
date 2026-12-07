"""
RehabIQ — Stage 1: Harmonized 8-Class Exercise Recognition (LSTM vs. GRU)
=========================================================================
Reproducible training & evaluation script for Stage 1 of RehabIQ's cascaded
AI pipeline (predicting exercise identity across 5 MobiPhysio + 3 REHAB24-6
classes before Stage 2 form assessment).

Never overwrites original checkpoints, manifests, or preprocessed datasets.
"""

import os
import json
import time
import argparse
import numpy as np
import pandas as pd
import tensorflow as tf
import keras
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

CLASSES = [
    "Forward_Lunge",
    "Hip_Flexion",
    "Leg_Abduction",
    "Lumbar_Flexion",
    "Shoulder_Abduction",
    "Shoulder_Circumduction",
    "Shoulder_External_Rotation",
    "Squat",
]
LABEL_TO_ID = {c: i for i, c in enumerate(CLASSES)}
ID_TO_LABEL = {i: c for i, c in enumerate(CLASSES)}
COCO17_SWAP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]

REHAB_PERSON_SPLIT = {
    1: "train", 2: "train", 3: "train", 5: "train", 6: "train",
    4: "validation", 9: "validation",
    7: "test", 8: "test",
}


def resample_sequence_uniform_144(seq_xyz: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    valid_pts = seq_xyz[valid_mask]
    L = len(valid_pts)
    if L == 144:
        return valid_pts.astype(np.float32)
    if L < 2:
        return np.repeat(valid_pts[:1], 144, axis=0).astype(np.float32)
    src_t = np.linspace(0.0, 1.0, L)
    dst_t = np.linspace(0.0, 1.0, 144)
    flat = valid_pts.reshape(L, -1)
    out = np.empty((144, flat.shape[1]), dtype=np.float32)
    for col in range(flat.shape[1]):
        out[:, col] = np.interp(dst_t, src_t, flat[:, col])
    return out.reshape(144, 17, 3)


def normalize_torso_scale(xyz_144: np.ndarray) -> np.ndarray:
    P = xyz_144.copy().astype(np.float32)
    mid_hip = 0.5 * (P[:, 11:12, :] + P[:, 12:13, :])
    P = P - mid_hip
    mid_sh = 0.5 * (P[:, 5, :] + P[:, 6, :])
    torso_lens = np.linalg.norm(mid_sh, axis=-1)
    med_len = float(np.median(torso_lens[torso_lens > 1e-4])) if np.any(torso_lens > 1e-4) else 1.0
    return np.clip(P / max(med_len, 1e-3), -4.0, 4.0)


def angle_3pts(a, b, c, eps=1e-6):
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
        angle_3pts(l_hip, l_sh, l_el),
        angle_3pts(r_hip, r_sh, r_el),
        angle_3pts(l_sh, l_el, l_wr),
        angle_3pts(r_sh, r_el, r_wr),
        angle_3pts(l_sh, l_hip, l_kn),
        angle_3pts(r_sh, r_hip, r_kn),
        angle_3pts(l_hip, l_kn, l_an),
        angle_3pts(r_hip, r_kn, r_an),
        angle_3pts(l_an, mid_hip, r_an),
        torso_vec[..., 0] / torso_norm,
        torso_vec[..., 1] / torso_norm,
        l_wr[..., 1] - l_sh[..., 1],
        r_wr[..., 1] - r_sh[..., 1],
        np.linalg.norm(l_wr - r_wr, axis=-1),
        np.linalg.norm(l_an - r_an, axis=-1),
        np.abs(l_kn[..., 1] - r_kn[..., 1]),
    ], axis=-1).astype(np.float32)

    return np.concatenate([P.reshape(P.shape[0], 144, 51).astype(np.float32), kin], axis=-1)


def build_stage1_model(rnn_type: str, input_dim: int, num_classes: int = 8):
    inp = keras.Input(shape=(144, input_dim), name="pose_kinematic_sequence")
    x = keras.layers.SpatialDropout1D(0.15)(inp)
    x = keras.layers.Conv1D(48, kernel_size=5, strides=2, padding="same", activation="relu", name="temporal_conv")(x)
    x = keras.layers.BatchNormalization(name="conv_bn")(x)
    if rnn_type == "LSTM":
        x = keras.layers.Bidirectional(keras.layers.LSTM(48, return_sequences=True, dropout=0.25), name="bilstm_1")(x)
        x = keras.layers.LSTM(32, return_sequences=False, dropout=0.25, name="lstm_2")(x)
    else:
        x = keras.layers.Bidirectional(keras.layers.GRU(48, return_sequences=True, dropout=0.25), name="bigru_1")(x)
        x = keras.layers.GRU(32, return_sequences=False, dropout=0.25, name="gru_2")(x)
    x = keras.layers.Dense(32, activation="relu", name="fc_hidden")(x)
    x = keras.layers.Dropout(0.30, name="fc_dropout")(x)
    out = keras.layers.Dense(num_classes, activation="softmax", name="exercise_probabilities")(x)
    model = keras.Model(inp, out, name=f"Stage1_ExerciseRec_{rnn_type}")
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model
