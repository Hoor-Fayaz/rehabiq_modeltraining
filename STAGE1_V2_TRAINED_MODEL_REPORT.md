# RehabIQ — Retrained Stage 1 v2 Exercise Recognition Model Report (`Stage1_GRU_v2`)

**Model Name:** `RehabIQ Stage 1 Exercise Recognition (Stage1_GRU_v2 Pure-2D Multi-Window)`  
**Version:** `2.0.0` (Retrained `2026-12-06 23:27`)  
**Training Script:** `D:\Hoor\FYP\RehabIQ_training\scripts\train_and_export_stage1_v2_2d.py`  
**Framework & Runtime:** Trained in PyTorch (`stage1_exercise_gru_v2.pt`), exported as zero-dependency float32 JSON (`stage1_exercise_gru_weights.json`, `303 KB`, **`2.38e-7`** max abs diff vs. PyTorch) deployed across both the React Native mobile app and FastAPI backend.

---

## 1. Executive Summary & v1 → v2 Upgrade Comparison

Stage 1 v2 was retrained to eliminate every live mobile camera failure mode found in Stage 1 v1 (missing 3D `Z` depth on iOS Apple Vision / Android ML Kit, short 1.5–5 s live buffers, 9:16 portrait aspect compression, camera tilt, and clipped lower-body joints during upper-body exercises).

| Metric / Property | Stage 1 v1 (`Stage1_GRU` Keras) | **Stage 1 v2 (`Stage1_GRU_v2` Pure-2D)** | Improvement |
|---|---|---|---|
| **Input Channels** | `67` (`51` 3D XYZ + `16` kinematics) — needed `Z` | **`62` (`34` Pure-2D XY + `28` 2D kinematics)** — **zero `Z` required** | 100% iOS/Android 2D parity |
| **Trainable Parameters** | `58,344` | **`57,048`** (`231 KB` `.pt` / `303 KB` `.json`) | Lighter & faster |
| **Held-Out Test Accuracy (`n = 407`, 10 unseen people)** | `97.54%` (`397 / 407`) | **`98.77%` (`402 / 407`)** | **`+1.23%`** *(errors halved: 10 → 5)* |
| **Held-Out Test Macro F1** | `0.9678` | **`0.9832`** | **`+0.0154`** |
| **Classes at `1.000` Test F1** | 3 / 8 | **5 / 8** (`Forward_Lunge`, `Hip_Flexion`, `Leg_Abduction`, `Lumbar_Flexion`, `Squat`) | `+2` perfect classes |
| **9:16 Portrait (`0.56×`) Stress Test** | `96.80%` *(Val)* | **`97.30%` Acc / `0.9745` Macro F1** *(Untouched Test)* | Verified on unseen test users |
| **16:9 Landscape (`1.50×`) Stress Test** | `98.03%` *(Val)* | **`98.77%` Acc / `0.9830` Macro F1** *(Untouched Test)* | Zero degradation |
| **Live Short-Window (`40%`) + Portrait Stress Test** | Not evaluated | **`95.82%` Acc / `0.9529` Macro F1** *(Untouched Test)* | Ready for 2–4 s live camera windows |
| **Confidence Gate** | `0.75` (`2` consecutive windows) | **`0.72`** (`2` consecutive windows, min `45` live frames) | Calibrated for live mobile |

---

## 2. Dataset & Zero-Leakage Participant Split (67 Independent People)

Exact same zero-leakage participant-independent split (`0` participant overlap across Train / Validation / Test):
- **Total Sequences:** `2,150` across **8 harmonized exercise classes** (`5` MobiPhysio + `3` REHAB24-6).
- **Split:** `46` Train participants (`1,337` seqs) / `11` Validation participants (`406` seqs) / `10` Held-Out Test participants (`407` seqs).
  - **REHAB24-6 true physical `person_id` split:** Train = `{P1, P2, P3, P5, P6}`, Val = `{P4, P9}`, Test = `{P7, P8}`.
  - **MobiPhysio split:** Official participant-independent split (`41 / 9 / 8` participants).

### Supported 8-Class Mapping & Stage 2 Routing Table

| Class ID | Canonical Exercise Name | App `exercise_id` (`FIXED_12`) | Source Dataset | Stage 2 Target Model | Test Support (`n=407`) |
|---:|---|---:|---|---|---:|
| `0` | `Forward_Lunge` | `9` | REHAB24-6 | `rehab24_6_v1` | 90 |
| `1` | `Hip_Flexion` | `5` | MobiPhysio | `mobiphysio_v2` | 12 |
| `2` | `Leg_Abduction` | `6` | REHAB24-6 | `rehab24_6_v1` | 86 |
| `3` | `Lumbar_Flexion` | `10` | MobiPhysio | `mobiphysio_v2` | 25 |
| `4` | `Shoulder_Abduction` | `1` | MobiPhysio | `mobiphysio_v2` | 39 |
| `5` | `Shoulder_Circumduction` | `3` | MobiPhysio | `mobiphysio_v2` | 34 |
| `6` | `Shoulder_External_Rotation` | `2` | MobiPhysio | `mobiphysio_v2` | 37 |
| `7` | `Squat` | `7` | REHAB24-6 | `rehab24_6_v1` | 84 |

---

## 3. Pure-2D Feature Engineering (`62` Channels) & Mobile Augmentation

### 3.1 Input Normalization & 62-Channel Pure-2D Feature Vector
1. **Temporal Resampling:** Uniform linear interpolation of valid frames to `144` frames (`0` zero-padding).
2. **2D Body Normalization (`34` channels):** Mid-hip centering (`(left_hip + right_hip) / 2`) + sequence median 2D torso-length scaling (`||mid_shoulder - mid_hip||`), clipped to `[-4.0, 4.0]`. **`Z` is dropped completely.**
3. **28 Pure-2D Biomechanical & Velocity Features:**
   - `9` 2D joint & inter-leg angles: L/R shoulder abduction, L/R elbow, L/R hip, L/R knee, inter-leg angle.
   - `2` trunk orientation cosines (`trunk_dir_x`, `trunk_dir_y` — cleanly separates supine mat vs. standing exercises).
   - `6` shoulder/wrist geometry channels: L/R wrist height vs. shoulder, L/R wrist X-sweep vs. shoulder, L/R shoulder-to-wrist 2D radius.
   - `3` limb spread/split channels: wrist-to-wrist spread, ankle-to-ankle spread, vertical knee split (`|y_lkn - y_rkn|`, separates Lunge vs. Squat).
   - `4` lower-body drop channels: L/R knee-to-hip Y offset, L/R ankle-to-hip Y offset (separates `Forward_Lunge` vs. `Leg_Abduction` purely in 2D).
   - `4` scaled frame-to-frame 2D wrist velocity channels (`dx_lw, dy_lw, dx_rw, dy_rw`, separating circular `Shoulder_Circumduction` from planar `Shoulder_Abduction`).

### 3.2 Train-Only Mobile Camera Augmentation
- COCO-17 left-right mirroring (`p = 0.5`).
- Multi-duration sub-window cropping (`p = 0.60`: `22%–72%` on MobiPhysio, `55%–98%` on REHAB24-6) simulating live `1.5–5 s` mobile buffers.
- Aspect-ratio distortion `U[0.48, 1.85]` + uniform scale `U[0.88, 1.12]`.
- Handheld camera roll rotation `U[-7.5°, +7.5°]` (`p = 0.5`).
- Simulated lower-body anatomical fallback on upper-body exercises (`p = 0.15`) for when knees/ankles exit a phone frame.
- Gaussian keypoint noise (`σ = 0.015`).

### 3.3 Model Architecture (`57,048` Params, Best Epoch `25`)
`Input(144, 62)` → `Conv1D(48, k=5, stride=2, padding='same', ReLU)` → `BatchNorm(48)` (`72` steps) → `BiGRU(48, return_sequences=True)` (`72 × 96`) → `GRU(32, return_sequences=False)` (`32`) → `Dense(32, ReLU)` → `Dense(8, softmax)`.

---

## 4. Held-Out Test Evaluation Across All 4 Stress Suites (`n = 407`, 10 Unseen People)

### 4.1 Summary Across All 4 Test Suites

| Test Suite | Accuracy | Macro F1 | Correct / Total | Key Takeaway |
|---|---:|---:|---:|---|
| **`test_2d_full_1.00x`** *(Standard 2D Test)* | **98.77%** | **0.9832** | **402 / 407** | Only **5 errors** total; **0** cross-dataset errors; **5/8 classes at 1.000 F1** |
| **`test_2d_landscape_1.50x`** *(Wide Landscape)* | **98.77%** | **0.9830** | **402 / 407** | Completely invariant to landscape stretch |
| **`test_2d_portrait_0.56x`** *(9:16 Phone Portrait)* | **97.30%** | **0.9745** | **396 / 407** | High accuracy under severe smartphone portrait aspect ratio |
| **`test_2d_live_short40pct_portrait`** *(40% Short Crop + Portrait)* | **95.82%** | **0.9529** | **390 / 407** | Strong real-time accuracy even on short 2–4 s portrait windows |

### 4.2 Per-Class Held-Out Test F1 Comparison Across Stress Suites

| Exercise Class | Support | Full 2D (`1.00×`) F1 | Portrait (`0.56×`) F1 | Landscape (`1.50×`) F1 | Live Short `40%` + Portrait F1 |
|---|---:|---:|---:|---:|---:|
| `Forward_Lunge` | 90 | **1.0000** | 0.9655 | **1.0000** | 0.9659 |
| `Hip_Flexion` | 12 | **1.0000** | **1.0000** | **1.0000** | **1.0000** |
| `Leg_Abduction` | 86 | **1.0000** | 0.9663 | **1.0000** | 0.9718 |
| `Lumbar_Flexion` | 25 | **1.0000** | **1.0000** | **1.0000** | **1.0000** |
| `Shoulder_Abduction` | 39 | **0.9367** | 0.9367 | 0.9351 | 0.8533 |
| `Shoulder_Circumduction` | 34 | **0.9565** | 0.9412 | 0.9429 | 0.8732 |
| `Shoulder_External_Rotation` | 37 | **0.9722** | 0.9863 | 0.9863 | 0.9589 |
| `Squat` | 84 | **1.0000** | **1.0000** | **1.0000** | **1.0000** |

### 4.3 Standard Pure-2D Held-Out Test Confusion Matrix (`402 / 407 = 98.77%`)

| True \ Pred | Lunge | HipFlex | LegAbd | LumbFlex | ShAbd | ShCirc | ShExtRot | Squat |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Forward_Lunge** | **90** | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **Hip_Flexion** | 0 | **12** | 0 | 0 | 0 | 0 | 0 | 0 |
| **Leg_Abduction** | 0 | 0 | **86** | 0 | 0 | 0 | 0 | 0 |
| **Lumbar_Flexion** | 0 | 0 | 0 | **25** | 0 | 0 | 0 | 0 |
| **Shoulder_Abduction** | 0 | 0 | 0 | 0 | **37** | 2 | 0 | 0 |
| **Shoulder_Circumduction** | 0 | 0 | 0 | 0 | 1 | **33** | 0 | 0 |
| **Shoulder_External_Rotation** | 0 | 0 | 0 | 0 | 2 | 0 | **35** | 0 |
| **Squat** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **84** |

- **Zero cross-dataset errors** (`0 / 407`) and **100% accuracy** on all 3 REHAB24-6 exercises (`260 / 260`) plus both MobiPhysio trunk/hip exercises (`37 / 37`)!

---

## 5. Exact Saved Model Locations (All Synchronized)

### Training Workspace (`D:\Hoor\FYP\RehabIQ_training\models\stage1_exercise_recognition\`)
- `stage1_exercise_gru_v2.pt` (`231 KB`) — Retrained PyTorch v2 checkpoint
- `stage1_exercise_gru_weights.json` (`303 KB`) — Zero-dependency float32 JSON weights (`2.38e-7` parity vs. PyTorch)
- `deployment_manifest.json` — Model contract, guardrails, and verified test metrics
- `stage1_v2_eval_report.json` — Full 4-suite evaluation JSON with confusion matrices
- `Stage1_Exercise_Parity_Fixtures.json` — 8 real unseen-participant parity test fixtures

### Deployed in Patient Mobile App (`D:\Hoor\FYP\rehabiq-patient-app\`)
- **Mobile Assets:** `src\assets\models\stage1_exercise_recognition\` (`stage1_exercise_gru_weights.json`, `deployment_manifest.json`, `Stage1_Exercise_Parity_Fixtures.json`)
- **Backend Models:** `model\stage1_exercise_recognition\` (`stage1_exercise_gru_weights.json`, `deployment_manifest.json`, `Stage1_Exercise_Parity_Fixtures.json`)
- **FastAPI Endpoints:** `GET /api/v1/ai/stage1/manifest` and `POST /api/v1/ai/stage1/predict`
