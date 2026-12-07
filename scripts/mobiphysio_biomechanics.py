"""
RehabIQ — MobiPhysio v2 EAAQ-Aligned Biomechanical Feature Extraction Module
============================================================================
Pure 2D (x, y) + visibility + real-timestamp kinematic feature extractor for the
five MobiPhysio AROM physiotherapy exercises:
  - E01: Shoulder_Abduction
  - E03: Shoulder_External_Rotation
  - E05: Shoulder_Circumduction
  - E07: Hip_Flexion (supine)
  - E08: Lumbar_Flexion / Both Leg Flexion (supine)

Design principles:
  1. Zero 3D Z-depth dependency -> bit-exact parity across MediaPipe, YOLO26n, and mobile cameras.
  2. Restores true temporal dynamics (set duration, angular velocity in rad/s, jerk/smoothness,
     repetition count, rep tempo consistency, peak ROM consistency, hold ratio) from `timestamps_ms`.
  3. Supine body-axis projection makes E07/E08 invariant to left-vs-right lying orientation.
  4. Left-right symmetric pose mirroring augmentation for standing exercises + horizontal flip
     invariance for supine exercises.
"""

import numpy as np

# COCO-17 left/right swap indices
COCO17_SWAP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]

MOBIPHYSIO_EXERCISES = [
    "Hip_Flexion",
    "Lumbar_Flexion",
    "Shoulder_Abduction",
    "Shoulder_Circumduction",
    "Shoulder_External_Rotation",
]

EXERCISE_CODE_MAP = {
    "Shoulder_Abduction": "E01",
    "Shoulder_External_Rotation": "E03",
    "Shoulder_Circumduction": "E05",
    "Hip_Flexion": "E07",
    "Lumbar_Flexion": "E08",
}

SUPINE_EXERCISES = {"Hip_Flexion", "Lumbar_Flexion"}


def mirror_pose_sequence(pose_144x17x4: np.ndarray) -> np.ndarray:
    """Horizontally mirror a single (T, 17, 4) normalized COCO-17 pose sequence and swap L/R joints."""
    out = pose_144x17x4[:, COCO17_SWAP, :].copy()
    out[:, :, 0] = -out[:, :, 0]
    return out


def _angle_3pts_2d(a: np.ndarray, b: np.ndarray, c: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Angle ABC in [0, 1] (radians / pi) computed strictly in 2D."""
    v1 = a - b
    v2 = c - b
    n1 = np.linalg.norm(v1, axis=-1) + eps
    n2 = np.linalg.norm(v2, axis=-1) + eps
    cos_val = np.clip(np.sum(v1 * v2, axis=-1) / (n1 * n2), -1.0, 1.0)
    return (np.arccos(cos_val) / np.pi).astype(np.float32)


def _angle_with_vertical_2d(v: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Angle between 2D vector v and +y (downward vertical) in [0, 1]."""
    nv = np.linalg.norm(v, axis=-1) + eps
    return (np.arccos(np.clip(v[..., 1] / nv, -1.0, 1.0)) / np.pi).astype(np.float32)


def _smooth_1d(sig: np.ndarray, win: int = 5) -> np.ndarray:
    if len(sig) < win or win < 3:
        return sig.astype(np.float32)
    kernel = np.ones(win, dtype=np.float32) / float(win)
    pad = win // 2
    padded = np.pad(sig.astype(np.float32), (pad, pad), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _detect_rep_metrics(sig: np.ndarray, times_sec: np.ndarray, invert: bool = False) -> np.ndarray:
    """
    Detect repetitions, tempo regularity, peak ROM consistency, hold fraction,
    and spectral periodicity on a primary 1D kinematic signal.
    Returns 12 scalar features.
    """
    s = _smooth_1d(-sig if invert else sig, win=5)
    T = len(s)
    dur = float(max(times_sec[-1] - times_sec[0], 1e-3))
    s_min = float(np.percentile(s, 5))
    s_max = float(np.percentile(s, 95))
    amp = max(s_max - s_min, 1e-4)

    # Dynamic prominence-based local peak finder (zero scipy dependency -> easy JS port!)
    thresh_high = s_min + 0.55 * amp
    thresh_low = s_min + 0.30 * amp
    min_sep_frames = max(3, int(round(0.7 * T / max(dur, 1.0))))  # >= ~0.7s between reps

    peaks = []
    in_peak = False
    cur_best_idx = -1
    cur_best_val = -1e9
    for t in range(1, T - 1):
        val = float(s[t])
        if not in_peak:
            if val >= thresh_high:
                in_peak = True
                cur_best_idx = t
                cur_best_val = val
        else:
            if val > cur_best_val:
                cur_best_idx = t
                cur_best_val = val
            if val <= thresh_low:
                if not peaks or (cur_best_idx - peaks[-1]) >= min_sep_frames:
                    peaks.append(cur_best_idx)
                in_peak = False
                cur_best_idx = -1
                cur_best_val = -1e9
    if in_peak and cur_best_idx >= 0:
        if not peaks or (cur_best_idx - peaks[-1]) >= min_sep_frames:
            peaks.append(cur_best_idx)

    n_reps = float(len(peaks))
    reps_per_min = n_reps / (dur / 60.0) if dur > 0.5 else 0.0

    if len(peaks) >= 2:
        peak_times = times_sec[peaks]
        intervals = np.diff(peak_times)
        mean_rep_dur = float(np.mean(intervals))
        std_rep_dur = float(np.std(intervals))
        cv_rep_dur = std_rep_dur / (mean_rep_dur + 1e-4)
    elif len(peaks) == 1:
        mean_rep_dur = dur
        std_rep_dur = 0.0
        cv_rep_dur = 0.0
    else:
        mean_rep_dur = dur
        std_rep_dur = 0.0
        cv_rep_dur = 1.0

    if len(peaks) >= 1:
        peak_vals = s[peaks]
        mean_peak = float(np.mean(peak_vals))
        min_peak = float(np.min(peak_vals))
        std_peak = float(np.std(peak_vals))
        # Fatigue trend: last half peaks minus first half peaks
        mid_k = max(1, len(peak_vals) // 2)
        fatigue_drop = float(np.mean(peak_vals[mid_k:]) - np.mean(peak_vals[:mid_k]))
    else:
        mean_peak = s_max
        min_peak = s_min
        std_peak = 0.0
        fatigue_drop = 0.0

    # Fraction of time spent near peak ROM (hold control) and near rest
    hold_frac = float(np.mean(s >= (s_min + 0.75 * amp)))
    active_frac = float(np.mean(s >= (s_min + 0.25 * amp)))

    # Periodicity via normalized FFT peak energy (excluding DC)
    centered = s - float(np.mean(s))
    fft_mag = np.abs(np.fft.rfft(centered))
    if len(fft_mag) > 2:
        ac_energy = float(np.sum(fft_mag[1:] ** 2)) + 1e-8
        peak_power_ratio = float(np.max(fft_mag[1:] ** 2) / ac_energy)
    else:
        peak_power_ratio = 0.0

    return np.array([
        n_reps,
        reps_per_min,
        mean_rep_dur,
        std_rep_dur,
        cv_rep_dur,
        mean_peak,
        min_peak,
        std_peak,
        fatigue_drop,
        hold_frac,
        active_frac,
        peak_power_ratio,
    ], dtype=np.float32)


def extract_frame_kinematics(pose_tx17x4: np.ndarray, timestamps_ms: np.ndarray) -> np.ndarray:
    """
    Extract (T, 56) pure-2D biomechanical sequence channels from a single (T, 17, 4) pose sequence.
    Channels:
      - 42 static 2D angles, elevations, posture/alignment, symmetry, and supine-axis projections
      - 14 real-time angular/positional velocity channels (units per second using timestamps_ms)
    """
    P = np.asarray(pose_tx17x4, dtype=np.float32)
    T = P.shape[0]
    xy = P[:, :, :2]
    conf = P[:, :, 3]

    nose = xy[:, 0]
    l_ear, r_ear = xy[:, 3], xy[:, 4]
    l_sh, r_sh = xy[:, 5], xy[:, 6]
    l_el, r_el = xy[:, 7], xy[:, 8]
    l_wr, r_wr = xy[:, 9], xy[:, 10]
    l_hip, r_hip = xy[:, 11], xy[:, 12]
    l_kn, r_kn = xy[:, 13], xy[:, 14]
    l_an, r_an = xy[:, 15], xy[:, 16]

    mid_sh = 0.5 * (l_sh + r_sh)
    mid_hip = 0.5 * (l_hip + r_hip)
    mid_ear = 0.5 * (l_ear + r_ear)

    torso_vec = mid_sh - mid_hip  # hip -> shoulder
    torso_len = np.linalg.norm(torso_vec, axis=-1, keepdims=True) + 1e-6
    torso_u = torso_vec / torso_len
    # Perpendicular normal to torso axis (pointing "up" toward anterior/ceiling for supine)
    # Choose sign consistently so normal points toward negative y (screen up) when supine
    perp_u = np.stack([-torso_u[:, 1], torso_u[:, 0]], axis=-1)
    if float(np.median(perp_u[:, 1])) > 0:
        perp_u = -perp_u

    # --- Upper-body joint angles (E01, E03, E05) ---
    l_sh_abd = _angle_3pts_2d(l_hip, l_sh, l_el)
    r_sh_abd = _angle_3pts_2d(r_hip, r_sh, r_el)
    l_arm_elev = _angle_3pts_2d(l_hip, l_sh, l_wr)
    r_arm_elev = _angle_3pts_2d(r_hip, r_sh, r_wr)
    l_elbow = _angle_3pts_2d(l_sh, l_el, l_wr)
    r_elbow = _angle_3pts_2d(r_sh, r_el, r_wr)

    # Shoulder-to-wrist radius & relative coords (crucial for E03 external rotation & E05 circumduction)
    l_wr_rel = (l_wr - l_sh) / torso_len
    r_wr_rel = (r_wr - r_sh) / torso_len
    l_wr_rad = np.linalg.norm(l_wr_rel, axis=-1)
    r_wr_rad = np.linalg.norm(r_wr_rel, axis=-1)

    # Forearm horizontal excursion relative to elbow (specifically measures E03 external rotation!)
    l_forearm_dx = np.abs(l_wr[:, 0] - l_el[:, 0]) / (torso_len[:, 0])
    r_forearm_dx = np.abs(r_wr[:, 0] - r_el[:, 0]) / (torso_len[:, 0])
    l_forearm_dy = (l_el[:, 1] - l_wr[:, 1]) / (torso_len[:, 0])
    r_forearm_dy = (r_el[:, 1] - r_wr[:, 1]) / (torso_len[:, 0])
    # Elbow tuck distance to torso (E03 Control Factor: elbow must stay near ribcage!)
    l_el_tuck = np.abs(l_el[:, 0] - l_sh[:, 0]) / (torso_len[:, 0])
    r_el_tuck = np.abs(r_el[:, 0] - r_sh[:, 0]) / (torso_len[:, 0])

    # Active vs passive arm (invariant to left/right side choice)
    max_sh_abd = np.maximum(l_sh_abd, r_sh_abd)
    min_sh_abd = np.minimum(l_sh_abd, r_sh_abd)
    max_arm_elev = np.maximum(l_arm_elev, r_arm_elev)
    arm_abd_asym = np.abs(l_sh_abd - r_sh_abd)
    elbow_asym = np.abs(l_elbow - r_elbow)
    max_forearm_dx = np.maximum(l_forearm_dx, r_forearm_dx)
    max_wr_y_above_sh = np.maximum(-l_wr_rel[:, 1], -r_wr_rel[:, 1])
    max_wr_rad = np.maximum(l_wr_rad, r_wr_rad)

    # --- Lower-body & supine kinematics (E07, E08) ---
    l_hip_ang = _angle_3pts_2d(l_sh, l_hip, l_kn)
    r_hip_ang = _angle_3pts_2d(r_sh, r_hip, r_kn)
    l_leg_ang = _angle_3pts_2d(l_sh, l_hip, l_an)
    r_leg_ang = _angle_3pts_2d(r_sh, r_hip, r_an)
    l_knee_ang = _angle_3pts_2d(l_hip, l_kn, l_an)
    r_knee_ang = _angle_3pts_2d(r_hip, r_kn, r_an)

    min_hip_ang = np.minimum(l_hip_ang, r_hip_ang)  # deepest hip flexion
    max_hip_ang = np.maximum(l_hip_ang, r_hip_ang)  # resting leg extension
    min_knee_ang = np.minimum(l_knee_ang, r_knee_ang)
    max_knee_ang = np.maximum(l_knee_ang, r_knee_ang)
    hip_asym = np.abs(l_hip_ang - r_hip_ang)
    knee_asym = np.abs(l_knee_ang - r_knee_ang)

    # Projection of knees and ankles perpendicular to supine torso axis (orientation invariant!)
    l_kn_lift = np.sum((l_kn - mid_hip) * perp_u, axis=-1) / (torso_len[:, 0])
    r_kn_lift = np.sum((r_kn - mid_hip) * perp_u, axis=-1) / (torso_len[:, 0])
    l_an_lift = np.sum((l_an - mid_hip) * perp_u, axis=-1) / (torso_len[:, 0])
    r_an_lift = np.sum((r_an - mid_hip) * perp_u, axis=-1) / (torso_len[:, 0])
    max_kn_lift = np.maximum(l_kn_lift, r_kn_lift)
    min_kn_lift = np.minimum(l_kn_lift, r_kn_lift)
    max_an_lift = np.maximum(l_an_lift, r_an_lift)
    min_an_lift = np.minimum(l_an_lift, r_an_lift)

    # --- Trunk, posture & compensation control (CF1-CF3) ---
    trunk_vert = _angle_with_vertical_2d(mid_hip - mid_sh)
    trunk_lat_lean = np.abs(torso_u[:, 0])
    shoulder_tilt = np.abs(l_sh[:, 1] - r_sh[:, 1]) / (torso_len[:, 0])
    hip_tilt = np.abs(l_hip[:, 1] - r_hip[:, 1]) / (torso_len[:, 0])
    neck_compress = np.linalg.norm(mid_ear - mid_sh, axis=-1) / (torso_len[:, 0])
    head_offset_x = np.abs(nose[:, 0] - mid_sh[:, 0]) / (torso_len[:, 0])
    mean_conf = np.mean(conf, axis=-1)

    static_42 = np.stack([
        l_sh_abd, r_sh_abd, l_arm_elev, r_arm_elev, l_elbow, r_elbow,          # 0..5
        l_wr_rad, r_wr_rad, l_forearm_dx, r_forearm_dx, l_forearm_dy, r_forearm_dy,  # 6..11
        l_el_tuck, r_el_tuck, max_sh_abd, min_sh_abd, max_arm_elev, arm_abd_asym,    # 12..17
        elbow_asym, max_forearm_dx, max_wr_y_above_sh, max_wr_rad,             # 18..21
        l_hip_ang, r_hip_ang, l_leg_ang, r_leg_ang, l_knee_ang, r_knee_ang,    # 22..27
        min_hip_ang, max_hip_ang, min_knee_ang, max_knee_ang, hip_asym, knee_asym,   # 28..33
        max_kn_lift, min_kn_lift, max_an_lift, min_an_lift,                    # 34..37
        trunk_vert, trunk_lat_lean, shoulder_tilt, hip_tilt,                   # 38..41
    ], axis=-1).astype(np.float32)

    # Extra 4 posture/confidence signals appended via velocity/context -> let's include them cleanly:
    posture_4 = np.stack([neck_compress, head_offset_x, mean_conf, np.abs(l_wr_rel[:, 0] - r_wr_rel[:, 0])], axis=-1).astype(np.float32)
    static_46 = np.concatenate([static_42, posture_4], axis=-1)

    # Real-time derivatives (per second using timestamps_ms)
    times_sec = np.asarray(timestamps_ms, dtype=np.float64) / 1000.0
    dt = np.diff(times_sec)
    med_dt = float(np.median(dt[dt > 1e-4])) if np.any(dt > 1e-4) else (1.0 / 30.0)
    dt_safe = np.where(dt > 1e-4, dt, med_dt).astype(np.float32)[:, None]

    # Key channels for real-time velocity (10 channels)
    vel_idx = [14, 16, 4, 5, 19, 20, 28, 30, 34, 38]
    vel = np.zeros((T, len(vel_idx)), dtype=np.float32)
    vel[1:, :] = (static_46[1:, vel_idx] - static_46[:-1, vel_idx]) / dt_safe
    vel = np.clip(vel, -20.0, 20.0)

    return np.concatenate([static_46, vel], axis=-1).astype(np.float32)  # (T, 56)


def _circumduction_trajectory_features(pose_tx17x4: np.ndarray) -> np.ndarray:
    """
    2D wrist orbit / circularity features relative to each shoulder (for E05 Circumduction
    and arm-path control in E01/E03). Returns 8 scalar features.
    """
    xy = pose_tx17x4[:, :, :2].astype(np.float32)
    mid_sh = 0.5 * (xy[:, 5] + xy[:, 6])
    mid_hip = 0.5 * (xy[:, 11] + xy[:, 12])
    tlen = float(np.median(np.linalg.norm(mid_sh - mid_hip, axis=-1))) + 1e-6

    feats = []
    for sh_i, wr_i in [(5, 9), (6, 10)]:
        rel = (xy[:, wr_i] - xy[:, sh_i]) / tlen
        dx = rel[:, 0] - np.mean(rel[:, 0])
        dy = rel[:, 1] - np.mean(rel[:, 1])
        r = np.sqrt(dx * dx + dy * dy)
        r_mean = float(np.mean(r))
        r_cv = float(np.std(r) / (r_mean + 1e-4))
        # Path length and total swept angle around orbit center
        step_d = np.sqrt(np.diff(rel[:, 0]) ** 2 + np.diff(rel[:, 1]) ** 2)
        path_len = float(np.sum(step_d))
        ang = np.unwrap(np.arctan2(dy, dx))
        swept_turns = float(abs(ang[-1] - ang[0]) / (2.0 * np.pi))
        feats.append((r_mean, r_cv, path_len, swept_turns))

    # Active side (larger path length) and passive side
    if feats[0][2] >= feats[1][2]:
        active, passive = feats[0], feats[1]
    else:
        active, passive = feats[1], feats[0]
    return np.array(list(active) + list(passive), dtype=np.float32)


def extract_eaaq_tabular_features(
    pose_tx17x4: np.ndarray,
    timestamps_ms: np.ndarray,
    exercise: str,
    valid_ratio: float = 1.0,
) -> np.ndarray:
    """
    Extract a rich, exercise-aware EAAQ tabular feature vector for a single recording:
      - Frame kinematics summary (56 channels x 7 stats = 392)
      - Start-relative delta ROM summary (16 key channels x 3 stats = 48)
      - Primary movement rep-count, tempo, peak consistency, hold & periodicity (12)
      - Secondary movement rep/control metrics (12)
      - Real-time smoothness / jerk & angular velocity summary (8)
      - Wrist circularity / orbit geometry (8)
      - Temporal & capture context (6: duration, log_dur, valid_ratio, conf_mean, conf_min, conf_std)
    Total = 486 float32 features.
    """
    P = np.asarray(pose_tx17x4, dtype=np.float32)
    T = P.shape[0]
    times_sec = np.asarray(timestamps_ms, dtype=np.float64) / 1000.0
    if len(times_sec) != T:
        times_sec = np.linspace(0.0, float(times_sec[-1] if len(times_sec) else T / 30.0), T)
    dur = float(max(times_sec[-1] - times_sec[0], 1e-3))

    seq = extract_frame_kinematics(P, timestamps_ms)  # (T, 56)

    # 1) Distribution stats across the recording (56 x 7 = 392)
    q10, q50, q90 = np.percentile(seq, [10, 50, 90], axis=0)
    vmin = np.min(seq, axis=0)
    vmax = np.max(seq, axis=0)
    vmean = np.mean(seq, axis=0)
    vstd = np.std(seq, axis=0)
    dist_feats = np.concatenate([vmin, q10, q50, vmean, q90, vmax, vstd]).astype(np.float32)

    # 2) Baseline-removed delta features on 16 core channels (16 x 3 = 48)
    core16 = [14, 15, 16, 4, 5, 12, 13, 19, 20, 28, 29, 30, 34, 36, 38, 40]
    base_pose = np.mean(seq[:min(5, T), core16], axis=0, keepdims=True)
    delta = seq[:, core16] - base_pose
    delta_feats = np.concatenate([
        np.percentile(delta, 95, axis=0) - np.percentile(delta, 5, axis=0),
        np.mean(np.abs(delta), axis=0),
        np.std(delta, axis=0),
    ]).astype(np.float32)

    # 3) Exercise-specific primary & secondary repetition / tempo features (12 + 12 = 24)
    if exercise == "Shoulder_Abduction":
        rep_primary = _detect_rep_metrics(seq[:, 14], times_sec, invert=False)   # max shoulder abduction
        rep_secondary = _detect_rep_metrics(seq[:, 20], times_sec, invert=False) # wrist elevation above shoulder
    elif exercise == "Shoulder_External_Rotation":
        rep_primary = _detect_rep_metrics(seq[:, 19], times_sec, invert=False)   # max forearm horizontal sweep
        rep_secondary = _detect_rep_metrics(seq[:, 14], times_sec, invert=False) # shoulder abduction
    elif exercise == "Shoulder_Circumduction":
        rep_primary = _detect_rep_metrics(seq[:, 20], times_sec, invert=False)   # vertical wrist cycle
        rep_secondary = _detect_rep_metrics(seq[:, 14], times_sec, invert=False) # shoulder abduction cycle
    elif exercise == "Hip_Flexion":
        rep_primary = _detect_rep_metrics(seq[:, 36], times_sec, invert=False)   # max ankle lift (supine SLR/hip flex)
        rep_secondary = _detect_rep_metrics(seq[:, 28], times_sec, invert=True)  # min hip angle (deepest flexion)
    else:  # Lumbar_Flexion (Both Leg Flexion)
        rep_primary = _detect_rep_metrics(seq[:, 34], times_sec, invert=False)   # max knee lift toward chest
        rep_secondary = _detect_rep_metrics(seq[:, 30], times_sec, invert=True)  # min knee angle (deepest knee flex)

    # 4) Smoothness / jerk & speed summary (8)
    vel_block = seq[:, 46:56]  # 10 real-time velocity channels
    speed_mag = np.linalg.norm(vel_block, axis=-1)
    dt = np.diff(times_sec)
    med_dt = float(np.median(dt[dt > 1e-4])) if np.any(dt > 1e-4) else (1.0 / 30.0)
    dt_safe = np.where(dt > 1e-4, dt, med_dt).astype(np.float32)
    acc = np.diff(speed_mag) / dt_safe
    jerk = np.diff(acc) / dt_safe[1:] if len(acc) > 1 else np.zeros(1, dtype=np.float32)
    smooth_feats = np.array([
        float(np.mean(speed_mag)),
        float(np.percentile(speed_mag, 90)),
        float(np.std(speed_mag)),
        float(np.mean(np.abs(acc))),
        float(np.percentile(np.abs(acc), 90)),
        float(np.mean(np.abs(jerk))),
        float(np.log1p(np.mean(jerk ** 2))),
        float(np.mean(speed_mag > 0.25)),  # active motion ratio
    ], dtype=np.float32)

    # 5) Wrist circularity / orbit geometry (8)
    circ_feats = _circumduction_trajectory_features(P)

    # 6) Temporal & capture quality context (6)
    conf = P[:, :, 3]
    ctx_feats = np.array([
        dur,
        float(np.log1p(dur)),
        float(valid_ratio),
        float(np.mean(conf)),
        float(np.min(conf)),
        float(np.std(conf)),
    ], dtype=np.float32)

    out = np.concatenate([
        dist_feats,     # 392
        delta_feats,    # 48
        rep_primary,    # 12
        rep_secondary,  # 12
        smooth_feats,   # 8
        circ_feats,     # 8
        ctx_feats,      # 6
    ]).astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
