"""
RehabIQ — Reusable REHAB24-6 Biomechanical Feature & Mirroring Module
=====================================================================
Provides:
  - COCO-17 symmetric left-right pose mirroring (eliminates L/R leg bias)
  - 80-channel scale-, translation-, and baseline-offset-robust kinematic features:
      * 36 static 2D/3D joint angles, trunk lean, pelvic/shoulder tilt, knee valgus proxy,
        stance geometry, and symmetric min/max joint features
      * 36 start-frame-relative delta features (removes static per-person / camera baseline)
      *  8 temporal angular/depth velocity features
  - Repetition-level tabular summary aggregator for lightweight/edge classifiers

Expects hip-centered COCO-17 pose sequences of shape (N, T, 68) = (N, T, 17*4)
with channels [x, y, z, visibility] and boolean valid-frame masks (N, T).
"""

import numpy as np

# COCO-17 left/right swap indices
COCO17_SWAP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]


def mirror_pose_sequences(X_flat: np.ndarray, M_bool: np.ndarray) -> np.ndarray:
    """Horizontally mirror hip-centered COCO-17 pose sequences and swap L/R joints."""
    N, T, _ = X_flat.shape
    X4 = X_flat.reshape(N, T, 17, 4).copy()
    X4 = X4[:, :, COCO17_SWAP, :]
    X4[:, :, :, 0] = -X4[:, :, :, 0]
    X4[~M_bool] = 0.0
    return X4.reshape(N, T, 68)


def _angle_3pts(a: np.ndarray, b: np.ndarray, c: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    v1 = a - b
    v2 = c - b
    n1 = np.linalg.norm(v1, axis=-1) + eps
    n2 = np.linalg.norm(v2, axis=-1) + eps
    return np.arccos(np.clip(np.sum(v1 * v2, axis=-1) / (n1 * n2), -1.0, 1.0)) / np.pi


def _angle_with_vertical(v: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    nv = np.linalg.norm(v, axis=-1) + eps
    return np.arccos(np.clip(v[..., 1] / nv, -1.0, 1.0)) / np.pi


def extract_biomech_sequences(X_flat: np.ndarray, M_bool: np.ndarray) -> np.ndarray:
    """Compute (N, T, 80) biomechanical kinematic sequences with padded frames strictly zeroed."""
    N, T, _ = X_flat.shape
    P = X_flat.reshape(N, T, 17, 4)
    xyz, xy = P[..., :3], P[..., :2]

    l_sh, r_sh = xyz[:, :, 5], xyz[:, :, 6]
    l_hip, r_hip = xyz[:, :, 11], xyz[:, :, 12]
    l_kn, r_kn = xyz[:, :, 13], xyz[:, :, 14]
    l_an, r_an = xyz[:, :, 15], xyz[:, :, 16]

    l_sh2, r_sh2 = xy[:, :, 5], xy[:, :, 6]
    l_hip2, r_hip2 = xy[:, :, 11], xy[:, :, 12]
    l_kn2, r_kn2 = xy[:, :, 13], xy[:, :, 14]
    l_an2, r_an2 = xy[:, :, 15], xy[:, :, 16]

    mid_sh, mid_hip = 0.5 * (l_sh + r_sh), 0.5 * (l_hip + r_hip)
    mid_sh2, mid_hip2 = 0.5 * (l_sh2 + r_sh2), 0.5 * (l_hip2 + r_hip2)

    l_knee_3d = _angle_3pts(l_hip, l_kn, l_an)
    r_knee_3d = _angle_3pts(r_hip, r_kn, r_an)
    l_knee_2d = _angle_3pts(l_hip2, l_kn2, l_an2)
    r_knee_2d = _angle_3pts(r_hip2, r_kn2, r_an2)

    l_hip_3d = _angle_3pts(l_sh, l_hip, l_kn)
    r_hip_3d = _angle_3pts(r_sh, r_hip, r_kn)
    l_hip_2d = _angle_3pts(l_sh2, l_hip2, l_kn2)
    r_hip_2d = _angle_3pts(r_sh2, r_hip2, r_kn2)

    l_leg_vert_2d = _angle_with_vertical(l_an2 - l_hip2)
    r_leg_vert_2d = _angle_with_vertical(r_an2 - r_hip2)
    l_leg_vert_3d = _angle_with_vertical(l_an - l_hip)
    r_leg_vert_3d = _angle_with_vertical(r_an - r_hip)
    inter_leg_3d = _angle_3pts(l_an, mid_hip, r_an)
    inter_leg_2d = _angle_3pts(l_an2, mid_hip2, r_an2)

    trunk_lean_3d = _angle_with_vertical(mid_hip - mid_sh)
    trunk_lean_2d = _angle_with_vertical(mid_hip2 - mid_sh2)
    trunk_lat_signed = (mid_sh2[..., 0] - mid_hip2[..., 0]) / (np.linalg.norm(mid_sh2 - mid_hip2, axis=-1) + 1e-6)
    trunk_sag_signed = (mid_sh[..., 2] - mid_hip[..., 2]) / (np.linalg.norm(mid_sh - mid_hip, axis=-1) + 1e-6)
    pelvic_tilt_y = l_hip2[..., 1] - r_hip2[..., 1]
    shoulder_tilt_y = l_sh2[..., 1] - r_sh2[..., 1]

    hip_to_ankle_y = 0.5 * (l_an2[..., 1] + r_an2[..., 1]) - mid_hip2[..., 1]
    knee_to_hip_y = 0.5 * (l_kn2[..., 1] + r_kn2[..., 1]) - mid_hip2[..., 1]
    ankle_y_diff = np.abs(l_an2[..., 1] - r_an2[..., 1])
    ankle_x_spread = np.abs(l_an2[..., 0] - r_an2[..., 0])
    ankle_z_spread = np.abs(l_an[..., 2] - r_an[..., 2])
    knee_x_spread = np.abs(l_kn2[..., 0] - r_kn2[..., 0])
    l_valgus = l_kn2[..., 0] - 0.5 * (l_hip2[..., 0] + l_an2[..., 0])
    r_valgus = -(r_kn2[..., 0] - 0.5 * (r_hip2[..., 0] + r_an2[..., 0]))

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
        max_leg_vert_2d, max_leg_vert_3d, knee_asym, hip_asym,
    ], axis=-1).astype(np.float32)

    vel_idx = [12, 14, 20, 28, 30, 31, 32, 33]
    vel = np.zeros((N, T, len(vel_idx)), dtype=np.float32)
    vel[:, 1:, :] = static_feats[:, 1:, vel_idx] - static_feats[:, :-1, vel_idx]

    delta = np.zeros_like(static_feats)
    for i in range(N):
        v_idx = np.where(M_bool[i])[0]
        if len(v_idx) > 0:
            base_pose = static_feats[i, v_idx[:min(3, len(v_idx))]].mean(axis=0, keepdims=True)
            delta[i] = static_feats[i] - base_pose

    feats = np.concatenate([static_feats, delta, vel], axis=-1)
    feats[~M_bool] = 0.0
    return feats


def extract_tabular_kinematic_summary(B_seq: np.ndarray, M_bool: np.ndarray) -> np.ndarray:
    """Aggregate (N, T, F) valid frames into phase-aware repetition kinematics vector."""
    rows = []
    for i in range(len(B_seq)):
        valid = B_seq[i][M_bool[i]]
        L = len(valid)
        if L < 3:
            valid = B_seq[i][:3]
            L = 3
        q10, q50, q90 = np.percentile(valid, [10, 50, 90], axis=0)
        vmin, vmax = valid.min(axis=0), valid.max(axis=0)
        vmean, vstd, vrom = valid.mean(axis=0), valid.std(axis=0), vmax - vmin
        s1, s2 = L // 3, (2 * L) // 3
        p1 = valid[:max(1, s1)].mean(axis=0)
        p2 = valid[max(1, s1):max(2, s2)].mean(axis=0)
        p3 = valid[max(2, s2):].mean(axis=0)
        dur = np.array([L / 25.0, float(L) / float(B_seq.shape[1])], dtype=np.float32)
        rows.append(np.concatenate([vmin, q10, q50, vmean, q90, vmax, vstd, vrom, p1, p2, p3, dur]))
    return np.asarray(rows, dtype=np.float32)
