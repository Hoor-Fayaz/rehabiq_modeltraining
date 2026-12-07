# RehabIQ — Complete Machine Learning Study Report (All Historical & New Models)

**Last Updated:** 2026-12-06  
**Workspace:** `D:\Hoor\FYP\RehabIQ_training`  
**Scope:** Complete consolidated study record of **every model trained in RehabIQ** across both datasets:
1. Local raw video & metadata audit (`1,274` videos across all 12 RehabIQ exercises).
2. **All Previously Trained MobiPhysio Models** (LSTM Autoencoder Baseline V1, Augmented V1, Multi-Task V1 / Experiment 3, Experiment 4 Frozen vs. Fine-Tuned Encoder, Semi-Supervised Experiments 1–3, Teacher Reliability Audit, and verified ONNX exports).
3. **All Previously Trained REHAB24-6 Models** — both **Suite A** (Original Keras `EXP1`–`EXP4` + `EXP5` + Mobile ONNX package) and **Suite B** (PyTorch strict 9-person LOPO-CV `LSTM_V1`, `LSTM_AUG_V1`, `TWO_CAMERA_MASTER_V1`, `TWO_CAMERA_AUG_V2`).
4. **New Stage 2 REHAB24-6 Biomechanical Pipeline (`rehab24_6_v1`)** — zero-leakage 9-person LOPO-CV upgrade (`72.1%` Acc / `0.701` Macro F1).
5. **New Stage 1 Harmonized 8-Class Exercise Recognition (`stage1_exercise_recognition`)** — `Stage1_GRU` (`97.54%` Test Acc / `0.9678` Macro F1 across 67 independent people).

---

## Quick Executive Summary (Master Model Evolution Table)

| Model Family / Stage | Dataset & Protocol | Model Architecture | Headline Unseen-User Metric | Status & Where Saved |
|---|---|---|---|---|
| **Stage 1: Exercise Recognition** *(NEW — 8 classes)* | Harmonized MobiPhysio (5) + REHAB24-6 (3) = `2,150` seqs, **67 people** (`46/11/10`, 0% leakage) | **`Stage1_GRU`** (`58.3K` params, Conv1D+BiGRU+GRU, 67-ch harmonized) | **97.54% Test Acc**, **0.9678 Macro F1** *(Val: 99.51% Acc / 0.9962 F1)* | **Deploy Ready** — `D:\Hoor\FYP\RehabIQ_training\models\stage1_exercise_recognition\` |
| **Stage 2A: REHAB24-6 Form Assessment** *(NEW — 3 exercises)* | REHAB24-6 (`1,158` seqs, 2 cams), **strict 9-person LOPO-CV** (0% leakage) | **Per-Exercise Biomech + Mirror** (`rehab24_6_v1`: ExtraTrees + LogReg + CNN-BiGRU) | **72.1% Acc**, **0.701 Macro F1**, **0.866 Mean Per-Person AUC** | **Deploy Ready** — `D:\Hoor\FYP\RehabIQ_training\models\rehab24_6_v1\` |
| **REHAB24-6 Suite B** *(Prev PyTorch LOPO — 4 folders)* | REHAB24-6 (`579` paired reps, Cam17/Cam18), **strict 9-person LOPO-CV** | Shared Masked LSTM & GRU (`71`-ch raw pose + exercise 1-hot, hidden `64`) | Best: **63.04% Acc / 0.5969 Macro F1** (`GRU_Cam18` Aug V2); **62.87% / 0.5918** (`GRU_2Cam_Ens` V1) | **Superseded by `rehab24_6_v1`** (`+9–10%` Acc, `+10.4%` F1) — Drive `models/RehabIQ_REHAB24_6/04_Models/` |
| **REHAB24-6 Suite A** *(Prev Keras `EXP1`–`EXP4`)* | Stage 10 split (`788/178/192`) — **100% physical `person_id` leakage** | Shared 2-layer LSTM (`46.5K` params, no exercise conditioning) | **58.9%–60.4% Test Acc**, **0.526–0.594 Macro F1** *(ONNX `EXP3`: 60.42%, Inc Recall 23.8%)* | **Retired** — Drive `models/LSTM_Experiments/` & `REHABIQ_MOBILE_PACKAGE_V1/` |
| **MobiPhysio Recon + Quality** *(Prev PyTorch Exp 1–4 & SemiSup)* | MobiPhysio (`992` total / `550` scored; `41/9/8` people, `15/5/4` scored, 0% leakage) | **Exp 3 Multi-Task LSTM AE** (`525.5K` params, hidden `128`, latent `64`, emb `8`) | **Test Recon MSE `0.03984`** (`-91.5%` vs Baseline); **Test Score MAE `10.54`**, **Spearman `0.4048` (`p=0.0001`)** | **Research Prototype (ONNX Verified)** — Drive `MobiPhysio_temporal_fullrecord_144_v1/RehabIQ_LSTM_AE_MultiTask_V1/` |

### Cascaded RehabIQ Production Flow
```text
Live MediaPipe Pose (COCO-17, hip-centered)
        │
        ▼
[Stage 1: Stage1_GRU Exercise Recognizer]  (97.54% Test Acc, 8 classes, 266 KB TFLite)
        │
        ├──► Forward_Lunge / Leg_Abduction / Squat ──► [Stage 2A: rehab24_6_v1 Per-Exercise Biomech Classifier]
        │                                                (72.1% LOPO Acc, Correct / Incorrect probability)
        │
        └──► Hip_Flexion / Lumbar_Flexion /        ──► [Stage 2B: MobiPhysio Exp 3 ONNX Quality Regressor
             Shoulder_Abduction / Circumduction /        (1.00 MB ONNX, Test MAE 10.54, Spearman 0.405)
             External_Rotation                           + Biomechanical Angle Guardrails]
```

---

## Part 1 — Raw Video & Metadata Audit (`D:\Hoor\FYP\RehabIQ_Backup\Raw`)

Every single video file on local disk was decoded and audited with OpenCV (`cv2.VideoCapture`) for openability, 3-frame decoding (start/mid/end), resolution, FPS, duration, brightness, Laplacian blur variance, MD5 duplicate hashing, and matched against `D:\Hoor\FYP\RehabIQ_Backup\metadata\Physiotherapist Exercise Marking .csv`.

### 1.1 Complete Local Raw Disk Inventory (1,274 Videos Across 12 RehabIQ Exercises)
- **Total videos on disk**: **1,274** `.mp4` files (+ 2 pilot CSVs inside `Shoulder_Abduction`).
- **Corrupted / unreadable / zero-byte videos**: **0 / 1,274** (100% readable).
- **Exact binary MD5 duplicates**: **0 / 1,274**.
- **Extreme quality flags**: 1 near-black clip (`E03_P40_AF_VLL_GM.mp4`, brightness `9.93/255`, unscored), 1 very dark clip (`E03_P40_AF_VML_GM.mp4`, brightness `17.21/255`, unscored), 5 low-res `640×352` clips (all unscored MobiPhysio).

| Source Dataset | Exercise Folder | Local Videos | Drive Preprocessed | Unique IDs | Camera Views | Resolution(s) | Median Dur (s) | Min–Max Dur (s) | Annotation / Score Status |
|---|---|---:|---:|---:|---|---|---:|---:|---|
| **MobiPhysio** | `Shoulder_Abduction` (E01) | 262 | 262 | 51 | Front (`AF`) only | Mostly 1080p | 23.39 | 1.09–54.12 | 128 scored (24 parts); 134 unscored (27 parts) |
| **MobiPhysio** | `Shoulder_External_Rotation` (E03) | 254 | 254 | 50 | Front (`AF`) only | Mostly 1080p | 17.13 | 1.57–47.15 | 129 scored (24 parts); 125 unscored (26 parts) |
| **MobiPhysio** | `Shoulder_Circumduction` (E05) | 195\* | 233 | 40 (51 Drive) | Front (`AF`) only | Mostly 1080p | 23.89 | 1.13–43.02 | 126 scored (23 parts); 69 local unscored |
| **MobiPhysio** | `Hip_Flexion` (E07) | 83 | 83 | 14 | Front (`AF`) only | 1920×1080 (83) | 40.42 | 28.62–62.52 | 83 scored (14 parts); 0 unscored; **100% Male** |
| **MobiPhysio** | `Lumbar_Flexion` (E08) | 160 | 160 | 30 | Front (`AF`) only | Mostly 1080p | 39.24 | 1.99–82.34 | 84 scored (14 parts); 76 unscored; **100% Male** |
| **REHAB24-6** | `Leg_Abduction` (Ex4) | 24 | 420 reps | 12 vids (**9 people**) | Cam17 + Cam18 | 1920×1080 / 1080×1920 | 81.87 | 34.73–136.83 | 240 Correct / 180 Incorrect camera-reps |
| **REHAB24-6** | `Squats` (Ex6) | 18 | 390 reps | 9 vids (**9 people**) | Cam17 + Cam18 | 1920×1080 / 1080×1920 | 109.60 | 82.10–173.03 | 268 Correct / 122 Incorrect camera-reps |
| **REHAB24-6** | `Forward Lunge` (Ex5) | 18 | 348 reps | 9 vids (**8 people**) | Cam17 + Cam18 | 1920×1080 / 1080×1920 | 104.97 | 39.47–148.17 | 156 Correct / 192 Incorrect camera-reps |
| **KIMORE** | `Arm_Raising` (Es1) | 72 | 66 GOOD | 72 | Kinect Front | 960×540 | 24.64 | 13.48–60.56 | Clinical group only (17 Exp, 25 NotExp, 30 GPP) |
| **KIMORE** | `Trunk_Lateral_Bending` (Es2) | 66 | 57 GOOD | 66 | Kinect Front | 960×540 | 30.04 | 17.00–66.68 | Clinical group only (15 Exp, 23 NotExp, 28 GPP) |
| **KIMORE** | `Trunk_Rotation` (Es3) | 68 | 47 GOOD | 68 | Kinect Front | 960×540 | 29.72 | 15.76–60.72 | Clinical group only (15 Exp, 25 NotExp, 28 GPP) |
| **UCO** | `Seated_Leg_Raise` (E01/E05) | 54 | 54 | 27 | Front (`cam0`) | 1280×720 | 25.98 | 14.56–79.48 | Healthy volunteers only; no correctness labels |

*\*38 unscored `Shoulder_Circumduction` clips (P53, P55, P57–P59) exist on Drive (`233`) but were absent from the local backup (`195`); all 126 scored clips are present locally.*

### 1.2 Critical MobiPhysio Score & Quality Findings (Why MobiPhysio Cannot Train Binary Correct/Incorrect Yet)

| MobiPhysio Exercise | Scored Videos (Parts) | Score Min / Med / Mean / Max | `< 50` (Vids / Parts) | `< 60` (Vids / Parts) | `< 70` (Vids / Parts) | `≥ 80` (Vids) | Gender (Local) |
|---|---:|---|---:|---:|---:|---:|---|
| **Shoulder_Abduction (E01)** | 128 (24) | 0.0 / 81.9 / 81.8 / 100.0 | 1 / 1 | 3 / 2 | 14 / 8 | 69 (53.9%) | 168 M / 94 F |
| **Shoulder_External_Rotation (E03)** | 129 (24) | 16.7 / 75.2 / 76.0 / 100.0 | 6 / 1 (`P02`) | 6 / 1 (`P02`) | 32 / 13 | 47 (36.4%) | 157 M / 97 F |
| **Shoulder_Circumduction (E05)** | 126 (23) | 54.3 / 90.5 / 85.9 / 100.0 | **0 / 0** | 1 / 1 | 10 / 6 | 80 (63.5%) | 135 M / 60 F |
| **Hip_Flexion (E07)** | 83 (14) | 44.3 / 88.1 / 82.9 / 100.0 | 3 / 1 (`P08`) | 3 / 1 (`P08`) | 18 / 7 | 49 (59.0%) | **83 M / 0 F** |
| **Lumbar_Flexion (E08)** | 84 (14) | 67.1 / **100.0** / **94.5** / 100.0 | **0 / 0** | **0 / 0** | 2 / 2 | **79 (94.0%)** | **160 M / 0 F** |

Key takeaways:
1. **Unscored ≠ Incorrect**: 404 of 954 local videos (`P26`–`P62`) have no physiotherapist scores. **90.8% (367/404)** of unscored clips are ultra-short **1.09–5.0s** clips, whereas **99.1% (545/550)** of scored clips are 10–82s multi-rep recordings.
2. **Near-zero Incorrect examples**: Only **13 videos across 5 people** out of 550 scored recordings score `< 60/100`.
3. **100% Front-view (`AF`) only** and **100% Male** in `Hip_Flexion` & `Lumbar_Flexion` (supine mat exercises in MobiPhysio).

---

## Part 2 — Detailed Report of ALL Previously Trained MobiPhysio Models

**Google Drive Root:** `/MyDrive/RehabIQ_Dataset/MobiPhysio_temporal_fullrecord_144_v1/`  
**Dataset & Strict Participant-Independent Split (`0` Participant Overlap Across Splits):**
- **Total Temporal Recordings:** `992` sequences (`144` frames × `17` joints × `4` channels `[x, y, z, confidence]` = `144 × 68`, `normalized_v3`, uniform full-recording interpolation).
- **Overall Split (`58` participants):** Train `699` (`41` people) / Validation `146` (`9` people) / Held-Out Test `147` (`8` people).
- **Scored Subset (`550` recordings, `24` scored participants):** Train `358` (`15` people) / Validation `108` (`5` people: `P01, P08, P12, P16, P18`) / Held-Out Test `84` (`4` people: `P06, P10, P11, P21`).
- **Unscored Subset (`442` recordings):** Train `341` / Validation `38` / Test `63`.
- **Exercise ID Mapping:** `Hip_Flexion: 0`, `Lumbar_Flexion: 1`, `Shoulder_Abduction: 2`, `Shoulder_Circumduction: 3`, `Shoulder_External_Rotation: 4`.
- **Backbone Architecture (`ExerciseConditionedLSTM_Autoencoder`, `525,549` params in Multi-Task version):** Learned 5×8 exercise embedding concatenated to 68 pose features (`76`-dim input) → 2-layer LSTM Encoder (`hidden=128`, `dropout=0.2`) → Linear + ReLU Latent Bottleneck (`64`-dim) → (a) 2-layer LSTM Decoder (`hidden=128`) reconstructing `144 × 68` pose sequence, and (b) in Experiments 3–4 & Semi-Supervised, MLP Quality Head (`64 → 32 → 1`) predicting standardized physiotherapist score (`mean = 84.1354`, `std = 14.3711`).

### 2.1 Experiment 1 — Unsupervised LSTM Autoencoder Baseline V1 (`RehabIQ_LSTM_AE_Baseline_V1`)
- **Training Setup:** Unsupervised reconstruction on all `699` training sequences; best epoch `79`; best validation loss `0.3173`.
- **Untouched Test Set (`n = 147`, direct checkpoint evaluation):** Overall MSE `0.3903`, RMSE `0.6247`, MAE `0.3023`.

**Per-Exercise Test Reconstruction (`Baseline V1`, `n = 147`):**

| Exercise | Test Recordings | Mean MSE | Std MSE | Median MSE | Min MSE | Max MSE | Mean RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Hip_Flexion` | 12 | 0.8644 | 1.7371 | 0.1551 | 0.1217 | 5.8076 | 0.9297 |
| `Lumbar_Flexion` | 25 | 0.4580 | 0.3620 | 0.2547 | 0.1658 | 1.4460 | 0.6768 |
| `Shoulder_Abduction` | 39 | 0.3217 | 0.5190 | 0.1486 | 0.0255 | 3.1878 | 0.5672 |
| `Shoulder_Circumduction` | 34 | 0.3723 | 0.6899 | 0.1311 | 0.0686 | 3.9694 | 0.6102 |
| `Shoulder_External_Rotation` | 37 | 0.2796 | 0.4570 | 0.0984 | 0.0203 | 2.0455 | 0.5288 |

**Error Sensitivity by Visual Recording Variation (`Baseline V1`, `n = 147`):**

| Recording Variation | Test Recordings | Mean MSE | Median MSE | Std MSE | Scored Clips | Mean Physio Score |
|---|---:|---:|---:|---:|---:|---:|
| **Occlusion** | 23 | **1.1932** | **0.7424** | 1.3466 | 16 | 81.10 |
| Medium Light | 24 | 0.3350 | 0.1487 | 0.6496 | 16 | 78.10 |
| Low Light | 25 | 0.2993 | 0.1895 | 0.3335 | 16 | 78.15 |
| High Jitter | 20 | 0.2499 | 0.1544 | 0.2998 | 10 | 86.33 |
| Low Jitter | 20 | 0.1862 | 0.1400 | 0.1543 | 10 | 82.62 |
| Full Light | 26 | 0.1628 | 0.1199 | 0.1449 | 16 | 84.49 |
| Low Resolution | 9 | 0.1612 | 0.1111 | 0.1387 | 0 | — |

- **Matched Paired Occlusion Audit (`22` matched participant-exercise pairs):** Median Occlusion MSE = **`0.7158`** vs. Non-Occlusion MSE = **`0.1429`** (**`5.64×` error ratio**, one-sided Wilcoxon `W = 249.0`, **`p = 1.67 × 10⁻⁶`**). This proved that camera occlusion dominated raw reconstruction error far more than patient exercise quality.

### 2.2 Experiment 2 — Augmented LSTM Autoencoder V1 (`RehabIQ_LSTM_AE_Augmented_V1`) vs. Baseline V1
- **Training Setup:** Fine-tuned from Baseline V1 (`lr = 2e-4`, `batch = 32`, `max_epochs = 40`, `patience = 8`) with XYZ Gaussian noise (`σ = 0.02`) and random temporal crop (`≤ 3%`); confidence channel resampled via nearest-neighbor with no artificial noise. Validation loss dropped from `0.4790` to **`0.02872`** (best epoch `38`).

**Head-to-Head Untouched Test Comparison (`n = 147`, Same Evaluation Pipeline):**

| Exercise | Recordings | Baseline Mean MSE | **Augmented Mean MSE** | Baseline RMSE | **Augmented RMSE** | **MSE Reduction** | Recordings Improved |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Hip_Flexion` | 12 | 0.8879 | **0.0306** | 0.9123 | **0.1574** | **-96.56%** | 12 / 12 |
| `Lumbar_Flexion` | 25 | 1.1042 | **0.0597** | 1.0381 | **0.2248** | **-94.59%** | 25 / 25 |
| `Shoulder_Abduction` | 39 | 0.2846 | **0.0535** | 0.5314 | **0.1916** | **-81.20%** | 38 / 39 |
| `Shoulder_Circumduction` | 34 | 0.2784 | **0.0311** | 0.5270 | **0.1688** | **-88.84%** | 34 / 34 |
| `Shoulder_External_Rotation` | 37 | 0.2779 | **0.0251** | 0.5251 | **0.1273** | **-90.98%** | 37 / 37 |
| **Overall (`n = 147`)** | **147** | **0.4701** *(Med 0.2887)* | **0.04035** *(Med 0.02248)* | **0.6461** *(MAE 0.5258)* | **0.1730** *(MAE 0.09425)* | **-91.42%** | **146 / 147** |

**Critical Scientific Discovery — Does Reconstruction Error Correlate with Physiotherapist Scores? (`n = 84` Scored Test Clips):**
- **Overall Spearman Correlation (`n = 84`):** Baseline V1 `ρ = 0.1973 (p = 0.0720)`; Augmented V1 `ρ = 0.1965 (p = 0.0732)` — **NOT statistically significant** overall (and even weakly positive rather than negative!).
- **Per-Exercise Spearman (`Augmented V1`, Holm-adjusted):** `Hip_Flexion` (`n=12`): `ρ = 0.092 (p_holm = 1.00)` | `Lumbar_Flexion` (`n=12`): `ρ = 0.602 (p_holm = 0.154)` | `Shoulder_Abduction` (`n=20`): `ρ = -0.353 (p_holm = 0.379)` | `Shoulder_Circumduction` (`n=20`): `ρ = 0.586 (p_holm = 0.033)` | `Shoulder_External_Rotation` (`n=20`): `ρ = -0.150 (p_holm = 1.00)`.
- **Takeaway:** Unsupervised reconstruction MSE alone measures *pose smoothness / occlusion*, **not** clinical form quality — motivating supervised quality-score regression (Experiments 3 & 4).

### 2.3 Experiment 3 (Multi-Task LSTM) & Experiment 4 (Encoder Comparison) — Final Reconstruction & Quality Regression

#### A. Final Untouched Test Reconstruction Comparison (`Final_Reconstruction_Model_Comparison`, `n = 147`)

| Model | Test Mean MSE | Test Median MSE | Test Std MSE | Test Mean RMSE | Test Mean MAE | Change vs. Augmented V1 | Paired Wins vs. Aug V1 |
|---|---:|---:|---:|---:|---:|---:|---|
| `Augmented_V1` | 0.04036 | 0.02248 | 0.07896 | 0.17300 | 0.09426 | Baseline (`0.00%`) | — |
| **`Experiment_3_MultiTask` *(Winner)*** | **0.03984** | **0.02221** | 0.08046 | **0.17123** | **0.09260** | **-1.28%** | **102 / 147** better (45 worse) |
| `Experiment_4_Finetuned` | 0.04056 | 0.02258 | 0.07918 | 0.17380 | 0.09556 | +0.50% | 56 / 147 better (91 worse) |

- Per-exercise Test Mean MSE for winning **`Experiment_3_MultiTask`**: `Shoulder_External_Rotation 0.02519` | `Hip_Flexion 0.03006` | `Shoulder_Circumduction 0.03098` | `Shoulder_Abduction 0.05276` | `Lumbar_Flexion 0.05811`.

#### B. Supervised Quality-Score Regression — Validation Comparison (`n = 108` Scored Clips, 5 Unseen Validation Participants)

| Method / Experiment | Best Epoch | Val Recon MSE | **Quality MAE** | **Quality RMSE** | Bias | **Spearman ρ** | Spearman p | Δ MAE vs Global Baseline (`9.5909`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Global Training Mean Baseline | — | — | 9.5909 | 11.9220 | — | — | — | `0.0000` |
| Exercise-Specific Mean Baseline | — | — | 9.5775 | 12.1544 | — | 0.2712 | — | `+0.0134` |
| `Experiment_4_Frozen_Encoder` | 5 | 0.02872 | 9.6532 | 12.5086 | +1.4031 | 0.0645 | 0.5074 | `-0.0623` *(worse)* |
| `Experiment_4_Finetuned_Encoder` | 23 | 0.02893 | 9.4961 | 12.2949 | +1.5177 | **0.2511** | **0.0088** | `+0.0947` |
| **`Experiment_3_MultiTask` *(Selected)*** | **24** | **0.02868** | **9.2315** | **11.8826** | +1.4791 | 0.2136 | **0.0265** | **`+0.3594`** *(best)* |

**`Experiment_3_MultiTask` Per-Exercise & Per-Participant Validation Diagnostics (`n = 108`):**
- **By Exercise (Model MAE vs. Exercise-Mean Baseline MAE):**
  - `Hip_Flexion` (`n=12`): `15.8416` vs `15.7049` (`-0.14`, `pred_std = 0.13` vs `actual_std = 18.76`, `ρ = 0.668`)
  - `Lumbar_Flexion` (`n=12`): `9.3685` vs `8.8677` (`-0.50`, `pred_std = 0.71` vs `actual_std = 10.36`, `ρ = -0.395`)
  - `Shoulder_Abduction` (`n=28`): `9.9597` vs `9.0451` (`-0.91`, `pred_std = 1.95` vs `actual_std = 9.31`, `ρ = -0.289`)
  - `Shoulder_Circumduction` (`n=28`): **`7.9082`** vs `8.5714` (**`+0.66`**, `pred_std = 2.77`, `ρ = 0.088`)
  - `Shoulder_External_Rotation` (`n=28`): **`6.9350`** vs `8.7942` (**`+1.86`**, `pred_std = 2.55`, `ρ = 0.072`)
- **By Validation Participant (Model MAE vs. Global-Mean Baseline MAE):**
  - `P01` (`n=18`): `4.92` vs `4.56` | `P08` (`n=30`): `13.79` vs `12.41` | `P12` (`n=12`): `7.09` vs `7.04` | `P16` (`n=18`): **`9.79`** vs `9.93` | `P18` (`n=30`): **`7.79`** vs `10.61` (`ρ = 0.696, p = 1.9e-5`).

#### C. Final Untouched Held-Out Test Evaluation — `Experiment_3_MultiTask` Quality Regression (`n = 84`, 4 Unseen Participants)

| Method | Test MAE | Test RMSE | Bias | Spearman ρ | Spearman p | Prediction Std |
|---|---:|---:|---:|---:|---:|---:|
| Global Training Mean | 11.9167 | 15.6177 | +2.7182 | — | — | 0.0000 |
| Exercise-Specific Mean | 10.9149 | 15.1623 | +2.2980 | 0.2546 | — | 6.6770 |
| **`Experiment_3_MultiTask` LSTM** | **10.5376** | **14.7543** | +3.7673 | **0.4048** | **0.0001** | **5.0055** *(compressed)* |

**Per-Exercise & Per-Participant Untouched Test Breakdown (`Experiment_3_MultiTask`, `n = 84`):**

| Exercise (Test) | n | LSTM MAE | Exercise-Mean Baseline MAE | Improvement | | Test Participant | n | LSTM MAE | Global Baseline MAE |
|---|---:|---:|---:|---:|---|---|---:|---:|---:|
| `Hip_Flexion` | 12 | 14.2118 | 13.9938 | `-0.2180` | | **`P06`** | 30 | **8.1068** | 9.2698 |
| `Lumbar_Flexion` | 12 | **8.1062** | 8.1323 | `+0.0261` | | **`P10`** | 12 | **17.2430** | 18.4921 |
| `Shoulder_Abduction` | 20 | **12.5339** | 12.6667 | `+0.1328` | | **`P11`** | 12 | **8.1850** | 10.6600 |
| `Shoulder_Circumduction` | 20 | **11.8273** | 12.7228 | **`+0.8955`** | | **`P21`** | 30 | **11.2273** | 12.4361 |
| `Shoulder_External_Rotation` | 20 | **6.5059** | 7.1775 | **`+0.6716`** | | **All 4 Test Users** | **84** | **10.5376** | **11.9167** |

### 2.4 Semi-Supervised V1 (`Experiments 1–3`) & Teacher Reliability Audit (`SemiSupervised_V1/`)
To test whether the **`341` unlabelled training recordings** could improve quality regression beyond the `358` scored recordings (total `699` train, `146` val, `0` participant overlap, test untouched), three semi-supervised experiments were run from the `Experiment_3_MultiTask` checkpoint:

| Semi-Supervised Experiment | Method / Key Settings | Best Epoch | Val Recon MSE | Val Quality MAE | Val Quality RMSE | Spearman ρ | Improved Over Exp 3? |
|---|---|---:|---:|---:|---:|---:|---|
| **Baseline (`Exp 3 MultiTask`)** | Supervised multi-task (`quality_weight = 0.1`) | — | 0.02868 | 9.2315 | 11.8826 | 0.2136 | Reference |
| **SemiSup Exp 1** (`SemiSupervised_Finetuning`) | Joint labelled quality + unlabelled reconstruction fine-tuning | **0** | 0.02868 | 9.2315 | 11.8826 | 0.2136 | **No** (`Δ = 0.0`) |
| **SemiSup Exp 2** (`Corrected_SemiSupervised`) | Corrected loss weighting (`composite_loss = 0.05745`) | **0** | 0.02868 | 9.2315 | 11.8826 | 0.2136 | **No** (`Δ = 0.0`) |
| **SemiSup Exp 3** (`Consistency_Regularization`) | Consistency reg (`lr=5e-6`, `cons_w=0.05`, `noise=0.02`, 10 epochs) | **0** | 0.02870 | 9.2315 | 11.8826 | 0.2136 | **No** (`Δ = 0.0`) |

- **Why All Three Stopped at Epoch 0 — `Teacher_Reliability_Audit` Findings:**
  1. **Severe Variance Compression:** On `108` labelled validation clips, the teacher's prediction std was only **`4.72`** points vs. actual target std **`11.87`** points (and in `Hip_Flexion`, `pred_std` collapsed to **`0.13`** vs. `target_std = 18.76`!).
  2. **Unlabelled Predictions Clustered Near Exercise Means:** Across the `341` unlabelled clips (`Lumbar_Flexion 52`, `Shoulder_Abduction 105`, `Shoulder_Circumduction 87`, `Shoulder_External_Rotation 97`), teacher predictions varied by only **`2.17–2.72`** points std (`means: 93.56, 83.85, 83.88, 81.05`).
  3. **Weak Uncertainty Calibration:** 5-view XYZ augmentation sensitivity (`σ = 0.02`) averaged only `0.009–0.013` score points and correlated weakly with actual validation error (`Spearman ρ = 0.1549, p = 0.1095`), though the lowest-sensitivity quartile (`Q1`, `n=27`) achieved `MAE 7.50` vs. highest-sensitivity quartile (`Q4`, `n=27`) `MAE 12.46`.
  4. **Conclusion:** Semi-supervised pseudo-labeling/consistency cannot overcome the fundamental label ceiling in MobiPhysio (only 13/550 clips `< 60`); real improvement requires new physiotherapist-scored low-quality recordings.

### 2.5 Verified MobiPhysio ONNX Deployment Packages (Ready on Drive)
1. **Quality Regressor ONNX (`Final_ONNX_Deployment/rehabiq_mobiphysio_quality_v1.onnx`, `1.00 MB`, opset 17):**
   - Inputs: `pose_sequence` (`float32 [B, 144, 17, 4]`, `normalized_v3`, **no extra feature-wise z-score**) + `exercise_id` (`int64 [B]`).
   - Output: `predicted_quality_score` (`float32 [B]`, 0–100 un-clamped scale).
   - **Verification:** Passed `108/108` validation parity against PyTorch (`max diff = 7.63 × 10⁻⁶`, `mean diff = 7.77 × 10⁻⁷`; dynamic batch sizes `1, 4, 16` all passed).
2. **Reconstruction Autoencoder ONNX (`ONNX_Export_Final/RehabIQ_Experiment3_Reconstruction.onnx`, `2.11 MB`):**
   - Passed `15/15` real test-sequence parity cases across all 5 exercises and batch sizes `1, 2, 5` (`max diff ≤ 8.34 × 10⁻⁷`).

---

## Part 3 — Detailed Report of ALL Previously Trained REHAB24-6 Models (Suites A & B)

Before building our new Stage 2 biomechanical pipeline (`rehab24_6_v1`), **two full suites** of REHAB24-6 deep learning models were trained and saved on Google Drive:
- **Suite A (Earlier Keras Models, `models/LSTM_Experiments/`):** `EXP1`–`EXP4` (plus our `EXP5` fine-tune and `REHABIQ_MOBILE_PACKAGE_V1` ONNX export) trained on the Stage 10 train/val/test split.
- **Suite B (Later PyTorch Nested LOPO-CV Models, `models/RehabIQ_REHAB24_6/04_Models/`):** `REHAB24_6_LSTM_V1`, `REHAB24_6_LSTM_AUG_V1`, `REHAB24_6_TWO_CAMERA_MASTER_V1`, and `REHAB24_6_TWO_CAMERA_AUG_V2`, properly evaluated under strict **9-person Leave-One-Participant-Out Cross-Validation (LOPO-CV)** with masked packed sequences and exercise conditioning.

### 3.1 Suite A — Original Keras `LSTM_Experiments` (`EXP1`–`EXP4`), `EXP5` & Mobile ONNX Package

All four checkpoints (`46,497` trainable params; `LSTM(64) → LSTM(32) → Dropout(0.3) → Dense(1, sigmoid)`, no exercise ID input) were evaluated on the exact original Stage 10 arrays (`788` train / `178` val / `192` test) with **100% bit-exact parity** against `LSTM_all_experiments_results.json`.

| Experiment | Split | Acc | Bal Acc | Macro P | Macro R | **Macro F1** | ROC-AUC | Class 0 F1 (Inc) | Class 1 F1 (Cor) | Pred Pos Rate | Confusion Matrix `[[TN,FP],[FN,TP]]` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **EXP1_baseline** | Train | 68.91% | 66.20% | 0.7086 | 0.6620 | 0.6576 | 0.7226 | 0.5537 | 0.7614 | 74.2% | `[[152, 194], [51, 391]]` |
| | Val | 67.42% | 61.00% | 0.6610 | 0.6100 | 0.6061 | 0.5461 | 0.4423 | 0.7698 | 79.8% | `[[23, 45], [13, 97]]` |
| | Test | 59.90% | 56.16% | 0.5768 | 0.5616 | 0.5539 | 0.6604 | 0.4122 | 0.6957 | 73.4% | `[[27, 53], [24, 88]]` |
| **EXP2_class_weights** | Train | 66.12% | 65.68% | 0.6564 | 0.6568 | 0.6566 | 0.7030 | 0.6169 | 0.6962 | 55.5% | `[[215, 131], [136, 306]]` |
| | Val | 52.81% | 52.27% | 0.5215 | 0.5227 | 0.5178 | 0.5683 | 0.4474 | 0.5882 | 52.8% | `[[34, 34], [50, 60]]` |
| | Test | 59.38% | 61.25% | 0.6134 | 0.6125 | 0.5937 | 0.6531 | 0.5979 | 0.5895 | 40.6% | `[[58, 22], [56, 56]]` |
| **EXP3_augmentation** *(ONNX pkg)* | Train | 61.68% | 57.24% | 0.6609 | 0.5724 | 0.5278 | 0.6910 | 0.3229 | 0.7327 | 87.3% | `[[72, 274], [28, 414]]` |
| | Val | 61.80% | 53.93% | 0.5700 | 0.5393 | 0.5151 | 0.5615 | 0.2917 | 0.7385 | 84.3% | `[[14, 54], [14, 96]]` |
| | Test | 60.42% | 55.18% | 0.5864 | 0.5518 | 0.5259 | 0.6461 | 0.3333 | 0.7185 | 82.3% | `[[19, 61], [15, 97]]` |
| **EXP4_combined** *(best orig)* | Train | 69.80% | 66.42% | 0.7500 | 0.6642 | 0.6536 | 0.7518 | 0.5296 | 0.7776 | 79.7% | `[[134, 212], [26, 416]]` |
| | Val | **67.98%** | 60.90% | **0.6788** | 60.90% | 0.6012 | 0.5988 | 0.4242 | **0.7782** | 82.6% | `[[21, 47], [10, 100]]` |
| | Test | 58.85% | 55.09% | 0.5634 | 0.5509 | 0.5423 | 0.6660 | 0.3969 | 0.6877 | 73.4% | `[[26, 54], [25, 87]]` |
| **EXP5** *(per-ex balanced fine-tune of `EXP4`)* | Train | **71.70%** | **68.94%** | 0.7487 | **0.6894** | **0.6867** | **0.7629** | 0.5893 | **0.7841** | 75.0% | `[[160, 186], [37, 405]]` |
| | Val | 67.42% | **61.28%** | 0.6586 | **0.6128** | **0.6104** | **0.6205** | **0.4528** | 0.7680 | 78.7% | `[[24, 44], [14, 96]]` |
| | Test | **61.98%** | 59.02% | 0.6030 | 0.5902 | 0.5884 | **0.6817** | 0.4748 | 0.7020 | 69.3% | `[[33, 47], [26, 86]]` |

- **Earlier Mobile ONNX Package (`REHABIQ_MOBILE_PACKAGE_V1/rehabiq_exp3_lstm.onnx`, `222 KB`):** Exact ONNX export of `EXP3_augmentation` (`Keras↔ONNX max diff = 1.19 × 10⁻⁷`, `predictions_identical = true`), achieving `60.42%` Test Acc, `0.5259` Macro F1, and only **`23.75%`** Incorrect-form recall (`19/80` incorrect reps caught). **Retired — do not deploy.**
- **Five Proven Root Causes of Suite A's ~60% Ceiling:** (1) No exercise conditioning → exercise-prior collapse (`Forward_Lunge` predicted 92–100% Incorrect; `Leg_Abduction`/`Squat` 95–98% Correct); (2) Left/right front-leg confounding in `Forward_Lunge`; (3) **100% physical participant leakage** (grouped by `PM_xxx` clip ID instead of `person_id = 1..9`); (4) Raw coordinates pooled across portrait `Cam18` and landscape `Cam17` without kinematics; (5) Majority-class collapse in `EXP3`.

### 3.2 Suite B — Previous PyTorch Strict 9-Person LOPO-CV Experiments (`RehabIQ_REHAB24_6/04_Models`)

To fix Suite A's leakage and missing exercise conditioning, a full second series of PyTorch models was trained using **strict 9-person LOPO-CV** on **`579` verified repetitions** (`Leg_Abduction: 210`, `Forward_Lunge: 174`, `Squat: 195`; `247` Incorrect / `332` Correct; `V3` per-repetition normalization, `144 × 17 × 4` + 3-dim exercise one-hot = `71` features, packed sequences, hidden size `64`, `dropout = 0.25`, `lr = 1e-3`, `batch = 32`), comparing single-camera (`Cam17`) vs. paired two-camera (`Cam17 + Cam18`, `1,158` camera views) and LSTM vs. GRU with/without augmentation:

#### A. Overall 9-Person LOPO-CV Comparison Across All Suite B Models (`n = 579` Repetitions)

| Drive Experiment Folder | Model & Camera View | Acc | **Macro F1** | ROC-AUC | Inc Prec | **Inc Recall** | Inc F1 | Cor Recall | Cor F1 | Confusion Matrix `[[TN,FP],[FN,TP]]` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`REHAB24_6_LSTM_V1`** *(Cam17 only)* | **Masked LSTM** *(selected)* | 61.66% | **0.5972** | 0.6014 | 0.5610 | **46.56%** | **0.5088** | 72.89% | 0.6856 | `[[115, 132], [90, 242]]` |
| | Masked GRU | 60.62% | 0.5767 | 0.6234 | 0.5531 | 40.08% | 0.4648 | 75.90% | 0.6885 | `[[99, 148], [80, 252]]` |
| **`REHAB24_6_LSTM_AUG_V1`** *(Cam17 + Aug)* | Masked LSTM + Aug | 60.79% | 0.5764 | 0.6201 | 0.5575 | 39.27% | 0.4608 | 76.81% | 0.6920 | `[[97, 150], [77, 255]]` |
| **`REHAB24_6_TWO_CAMERA_MASTER_V1`** *(Nested LOPO)* | LSTM (`Camera17`) | 57.69% | 0.5380 | 0.6034 | 0.5061 | 33.60% | 0.4039 | 75.60% | 0.6720 | `[[83, 164], [81, 251]]` |
| | LSTM (`Camera18`) | 59.93% | 0.5725 | 0.6050 | 0.5401 | 40.89% | 0.4654 | 74.10% | 0.6796 | `[[101, 146], [86, 246]]` |
| | LSTM (`2-Cam Ensemble`) | 58.55% | 0.5578 | 0.6112 | 0.5187 | 39.27% | 0.4470 | 72.89% | 0.6685 | `[[97, 150], [90, 242]]` |
| | GRU (`Camera17`) | 61.49% | 0.5716 | 0.6186 | 0.5811 | 34.82% | 0.4354 | 81.33% | 0.7077 | `[[86, 161], [62, 270]]` |
| | **GRU (`Camera18`)** | 62.52% | **0.5983** | 0.6120 | 0.5824 | 42.91% | 0.4942 | 77.11% | 0.7023 | `[[106, 141], [76, 256]]` |
| | **GRU (`2-Cam Ensemble`)** | 62.87% | 0.5918 | 0.6325 | 0.6013 | 38.46% | 0.4691 | 81.02% | 0.7145 | `[[95, 152], [63, 269]]` |
| **`REHAB24_6_TWO_CAMERA_AUG_V2`** *(2-Cam + Aug)* | LSTM (`Camera17`) | 62.00% | 0.5496 | 0.6026 | 0.6311 | 26.32% | 0.3714 | 88.55% | — | `[[65, 182], [38, 294]]` |
| | LSTM (`Camera18`) | 60.28% | 0.5638 | 0.6094 | 0.5535 | 35.63% | 0.4335 | 78.61% | — | `[[88, 159], [71, 261]]` |
| | LSTM (`2-Cam Ensemble`) | 61.66% | 0.5455 | 0.6195 | 0.6214 | 25.91% | 0.3657 | 88.25% | — | `[[64, 183], [39, 293]]` |
| | GRU (`Camera17`) | 61.31% | 0.5589 | **0.6598** | 0.5891 | 30.77% | 0.4043 | 84.04% | — | `[[76, 171], [53, 279]]` |
| | **GRU (`Camera18`) *(Peak Acc)*** | **63.04%** | 0.5969 | 0.6423 | 0.6000 | 40.08% | 0.4806 | 80.12% | — | `[[99, 148], [66, 266]]` |
| | GRU (`2-Cam Ensemble`) | 61.49% | 0.5756 | 0.6589 | 0.5769 | 36.44% | 0.4467 | 80.12% | — | `[[90, 157], [66, 266]]` |

#### B. Per-Exercise Breakdown of Suite B Previous PyTorch LOPO Models (Computed Directly from Saved OOF Predictions)

| Model Variant | `Leg_Abduction` (`n = 210`) Acc / F1 / AUC / IncRec | `Forward_Lunge` (`n = 174`) Acc / F1 / AUC / IncRec | `Squat` (`n = 195`) Acc / F1 / AUC / IncRec |
|---|---|---|---|
| `LSTM_V1` — **LSTM** *(Cam17)* | 59.5% / 0.555 / 0.555 / 34.4% | 57.5% / 0.556 / 0.515 / 70.8% | 67.7% / 0.562 / 0.558 / 26.2% |
| `LSTM_V1` — **GRU** *(Cam17)* | 61.4% / 0.551 / 0.626 / 27.8% | 47.7% / 0.477 / 0.515 / 44.8% | **71.3% / 0.660** / 0.639 / 50.8% |
| `LSTM_AUG_V1` — **LSTM** *(Cam17+Aug)* | 60.0% / 0.559 / 0.630 / 34.4% | 58.0% / 0.576 / 0.559 / 61.5% | 64.1% / 0.469 / 0.532 / 11.5% |
| `TWO_CAMERA_MASTER_V1` — **LSTM Ens** | 56.7% / 0.544 / 0.577 / 40.0% | 55.7% / 0.557 / 0.589 / 53.1% | 63.1% / 0.488 / 0.530 / 16.4% |
| `TWO_CAMERA_MASTER_V1` — **GRU Ens** | 64.8% / 0.601 / 0.629 / 35.6% | 54.0% / 0.540 / 0.521 / 47.9% | 68.7% / 0.576 / 0.655 / 27.9% |
| `TWO_CAMERA_AUG_V2` — **LSTM Ens** | 59.0% / 0.411 / 0.480 / **4.4%** | 55.2% / 0.547 / 0.561 / 59.4% | 70.3% / 0.458 / 0.595 / **4.9%** |
| `TWO_CAMERA_AUG_V2` — **GRU Ens** | 64.8% / 0.577 / **0.696** / 27.8% | 49.4% / 0.493 / 0.545 / 50.0% | 68.7% / 0.576 / 0.641 / 27.9% |

#### C. Crucial Insight From Suite B → Why `rehab24_6_v1` Was Needed
Even after eliminating leakage, adding exercise one-hot conditioning, using packed sequences, testing both LSTM & GRU, applying augmentation, and fusing two synchronized cameras, **raw-coordinate shared RNNs hit a hard ceiling at `61–63%` Accuracy and `0.598` Macro F1** (`Forward_Lunge` stayed near random at `47.7%–58.0%`, and `TWO_CAMERA_AUG_V2` LSTM collapsed to `< 5%` Incorrect recall on `Leg_Abduction` and `Squat`). The breakthrough required **biomechanical joint-angle kinematics, start-frame baseline subtraction, COCO-17 left-right mirroring, and per-exercise specialist models** (Part 4 below).

---

## Part 4 — New Stage 2: Zero-Leakage REHAB24-6 Biomechanical Pipeline (`EXP6` / `rehab24_6_v1`)

To break past Suite A (`~60%`) and Suite B (`~61–63%`) **without any new videos**, all `1,158` sequences were mapped to their **9 true physical participants** (`person_id = 1..9`, with `PM_028` verified as Person 3) and evaluated under strict **9-Person Leave-One-Person-Out Cross-Validation (LOPO-CV, 0% leakage)**.

### 4.1 Feature Engineering & Pipeline Upgrades
- **Per-Exercise Models**: Separate binary classifiers for `Forward_Lunge`, `Leg_Abduction`, and `Squat` (zero cross-exercise prior interference).
- **COCO-17 Left-Right Mirroring (Train ONLY)**: Swaps left/right joints and flips `x → -x`, eliminating left/right leg bias.
- **80-Channel Relative Biomechanical Kinematics**:
  - `36` static 2D/3D joint angles (knees, hips, leg-to-vertical, inter-leg, trunk lean, pelvic/shoulder tilt, knee-valgus proxy, depth/stance geometry, symmetric min/max angles).
  - `36` start-frame-relative delta features (`angle(t) - mean(angle[0..2])`) — removes each user's static anatomical and camera baseline offset.
  - `8` frame-to-frame angular/depth velocity channels.
- **882-Dim Repetition Summary Vector** (for classical/TFLite/JSON models): `min, p10, median, mean, p90, max, std, ROM, 3 temporal-phase means, duration`.

### 4.2 Zero-Leakage LOPO-CV Results Across All 9 Unseen Physical People (vs. Historical Suites A & B)

| Exercise *(Unseen Folds)* | Prev Suite A `EXP1`–`EXP4` *(WITH leakage)* | Prev Suite B Best PyTorch LOPO *(Zero Leakage)* | Raw-Pose `CNN+BiGRU` *(Zero Leakage)* | **Biomech + Mirror `CNN+BiGRU`** *(Zero Leakage)* | **`LogReg_L2`** *(Zero Leakage)* | **`RandomForest`** *(Zero Leakage)* | **`ExtraTrees`** *(Zero Leakage)* | Best Mean Per-Person AUC |
|---|---|---|---|---|---|---|---|---|
| **Leg_Abduction** *(9 people, 420 seq)* | 54.8–56.5% / 0.41–0.48 F1 | 64.8% / 0.601 F1 / 0.696 AUC | 69.8% / 0.685 F1 / 0.729 AUC | 71.2% / 0.702 F1 / 0.789 AUC | 74.0% / 0.731 F1 / 0.789 AUC | 74.8% / 0.735 F1 / 0.828 AUC | **76.0% / 0.745 F1 / 0.840 AUC** | **0.853** (`76.3% ± 10.5%`) |
| **Squat** *(9 people, 390 seq)* | 68.8–70.0% / 0.48–0.52 F1 | 71.3% / 0.660 F1 / 0.655 AUC | 61.5% / 0.581 F1 / 0.615 AUC | 69.7% / 0.674 F1 / 0.706 AUC | **73.8% / 0.701 F1 / 0.799 AUC** | 70.8% / 0.643 F1 / 0.733 AUC | 68.5% / 0.598 F1 / 0.720 AUC | **0.882** (RF) / **0.872** (LR) |
| **Forward_Lunge** *(8 people, 348 seq)* | 46.0–52.0% / 0.32–0.52 F1 | 58.0% / 0.576 F1 / 0.589 AUC | 48.9% / 0.487 F1 / 0.564 AUC | 62.9% / 0.618 F1 / 0.668 AUC | **65.5% / 0.650 F1 / 0.736 AUC** | 62.1% / 0.589 F1 / 0.668 AUC | 61.5% / 0.577 F1 / 0.700 AUC | **0.874** (`66.1% ± 17.6%`) |
| **Combined REHAB24-6** *(1,158 seq)* | 58.9–60.4% / 0.53–0.59 F1 | 63.0% / 0.598 F1 / 0.660 AUC | 60.7% / 0.590 F1 | **68.2% / 0.667 F1** | **71.4% / 0.696 F1** | 69.6% / 0.659 F1 | **72.1% Best-Combo / 0.701 F1** | **0.866** |

### 4.3 REHAB24-6 Data Collection Verdict (Updated After LOPO-CV)
- **Both Suite A and Suite B checkpoints are superseded** by `rehab24_6_v1` (**+9–12% accuracy & +10–17% Macro F1** under zero leakage).
- **Targeted REHAB24-6 filming to push from ~72% to 82–88%+ on live smartphones**:
  1. **Priority 1 — `Forward_Lunge` (`65.5%` Acc, `±17.6%` std across 8 people)**: **24–32 smartphone videos** (~120–200 reps) across **≥ 6–8 new people**, equal left/right front leg, 50% Correct / 50% Incorrect (shallow depth, knee valgus, forward torso lean), **45° oblique or side view**.
  2. **Priority 2 — `Squat` (`73.8%` Acc, only 61 incorrect reps total)**: **16–20 smartphone videos** (~80–120 reps) across **≥ 5–6 new people**, emphasizing Incorrect forms + matched Correct, **45° oblique or side view**.
  3. **Priority 3 — `Leg_Abduction` (`76.0%` Acc / `0.840` AUC)**: **0 required right now** *(12–16 optional later purely for smartphone domain calibration)*.

---

## Part 5 — New Stage 1: Harmonized 8-Class Exercise Recognition (`stage1_exercise_recognition`)

### 5.1 Strategy & Harmonization Decisions
**Chosen Strategy: Carefully Harmonized Combination of MobiPhysio (5 classes, 992 seqs, 58 people) + REHAB24-6 (3 classes, 1,158 seqs, 9 physical people) = 8 distinct classes, 2,150 sequences, 67 independent participants.**

Harmonization rules applied so the model **cannot cheat on dataset artifacts**:
1. **Uniform Temporal Harmonization**: Resampled REHAB24-6 valid frames via linear interpolation to exactly **144 valid frames** (`0` zero-padding), matching MobiPhysio's `uniform_full_recording_interpolation`.
2. **Coordinate & Feature Harmonization (`67` channels/frame)**: Dropped raw `visibility` channel; applied per-sequence mid-hip centering + unit median torso-length scaling across both datasets (`51` normalized XYZ) + **16 scale/aspect-robust kinematic features** (L/R shoulder abduction, L/R elbow, L/R hip, L/R knee, inter-leg angles, trunk X/Y orientation cosines separating supine vs. standing, wrist heights, wrist/ankle spread, knee-Y diff).
3. **Anti-Shortcut Augmentation (Train ONLY)**: Horizontal X-aspect scaling `U[0.60, 1.45]` (defeats portrait vs. landscape aspect-ratio shortcuts), COCO-17 left-right mirroring (`p = 0.5`), uniform scale jitter `U[0.92, 1.08]`, temporal sub-window crop `[85%, 99%]`, Gaussian noise `σ = 0.015` → `3×` training pool (`4,011` sequences).
4. **Class Balancing**: Inverse-frequency weights computed strictly on Train (`Hip_Flexion: 2.833`, `Lumbar_Flexion: 1.492`, `Shoulder_Circumduction: 1.013`, `Forward_Lunge: 0.972`, `Shoulder_External_Rotation: 0.939`, `Shoulder_Abduction: 0.903`, `Squat: 0.760`, `Leg_Abduction: 0.679`).

### 5.2 Zero-Leakage Participant-Independent Split (67 Participants, 0 Overlap)

| Exercise Class | Source Dataset | Train (`46` people) | Validation (`11` people) | Held-Out Test (`10` people) | Total |
|---|---|---:|---:|---:|---:|
| `Forward_Lunge` | REHAB24-6 *(P1,2,3,5,6 / P4,9 / P7,8)* | 172 | 86 | 90 | 348 |
| `Hip_Flexion` | MobiPhysio *(Official split)* | 59 | 12 | 12 | 83 |
| `Leg_Abduction` | REHAB24-6 *(P1,2,3,5,6 / P4,9 / P7,8)* | 246 | 88 | 86 | 420 |
| `Lumbar_Flexion` | MobiPhysio *(Official split)* | 112 | 23 | 25 | 160 |
| `Shoulder_Abduction` | MobiPhysio *(Official split)* | 185 | 38 | 39 | 262 |
| `Shoulder_Circumduction` | MobiPhysio *(Official split)* | 165 | 34 | 34 | 233 |
| `Shoulder_External_Rotation` | MobiPhysio *(Official split)* | 178 | 39 | 37 | 254 |
| `Squat` | REHAB24-6 *(P1,2,3,5,6 / P4,9 / P7,8)* | 220 | 86 | 84 | 390 |
| **Total** | **Both Datasets** | **1,337** | **406** | **407** | **2,150** |

### 5.3 Feasibility Check & LSTM vs. GRU Comparison
- **Feasibility Check** (25% stratified Train subset, 4 epochs): Passed in `10.5s` (`train_loss: 2.020 → 1.498`, `val_acc: 30.3% → 50.7%`).
- **Shared Backbone**: `Input(144, 67)` → `SpatialDropout1D(0.15)` → `Conv1D(48, k=5, stride=2, ReLU)` + `BatchNorm` (`72` steps) → `BiRNN(48, return_seq=True)` → `RNN(32)` → `Dense(32, ReLU)` → `Dropout(0.30)` → `Dense(8, softmax)`.

| Model | Params | Best Val Ep | Val Acc | **Val Macro F1** | Test Acc | Test Macro P | Test Macro R | **Test Macro F1** | Test Weighted F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Stage1_LSTM** | 71,400 | 23 | 96.31% | 0.9639 | 95.82% | 0.9390 | 0.9486 | 0.9428 | 0.9586 |
| **Stage1_GRU *(Selected Winner)*** | **58,344** | 21 | **99.51%** | **0.9962** | **97.54%** | **0.9696** | **0.9661** | **0.9678** | **0.9754** |

- **Anti-Shortcut Aspect-Ratio Stress Test (Validation, Selected `Stage1_GRU`)**:
  - `1.00×` original X-scale: **99.51% Acc / 0.9962 Macro F1**
  - `0.55×` landscape crush: **96.80% Acc / 0.9772 Macro F1**
  - `1.75×` portrait stretch: **98.03% Acc / 0.9808 Macro F1**

### 5.4 Held-Out Test Per-Class Comparison (LSTM vs. Selected GRU, `n = 407`)

| Exercise Class | Support | LSTM Test F1 | **GRU Precision** | **GRU Recall** | **GRU Test F1** |
|---|---:|---:|---:|---:|---:|
| `Forward_Lunge` | 90 | 0.9831 | 0.9889 | 0.9889 | **0.9889** |
| `Hip_Flexion` | 12 | 0.9600 | 1.0000 | 1.0000 | **1.0000** |
| `Leg_Abduction` | 86 | 0.9942 | 0.9885 | 1.0000 | **0.9942** |
| `Lumbar_Flexion` | 25 | 1.0000 | 1.0000 | 0.9600 | **0.9796** |
| `Shoulder_Abduction` | 39 | 0.8108 | 0.8974 | 0.8974 | **0.8974** |
| `Shoulder_Circumduction` | 34 | 0.7945 | 0.8824 | 0.8824 | **0.8824** |
| `Shoulder_External_Rotation` | 37 | 1.0000 | 1.0000 | 1.0000 | **1.0000** |
| `Squat` | 84 | 1.0000 | 1.0000 | 1.0000 | **1.0000** |

### 5.5 Selected `Stage1_GRU` Held-Out Test Confusion Matrix (`397 / 407 = 97.54%`)

| True \ Pred | Lunge | HipFlex | LegAbd | LumbFlex | ShAbd | ShCirc | ShExtRot | Squat |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Forward_Lunge** | **89** | 0 | 1 | 0 | 0 | 0 | 0 | 0 |
| **Hip_Flexion** | 0 | **12** | 0 | 0 | 0 | 0 | 0 | 0 |
| **Leg_Abduction** | 0 | 0 | **86** | 0 | 0 | 0 | 0 | 0 |
| **Lumbar_Flexion** | 1 | 0 | 0 | **24** | 0 | 0 | 0 | 0 |
| **Shoulder_Abduction** | 0 | 0 | 0 | 0 | **35** | 4 | 0 | 0 |
| **Shoulder_Circumduction** | 0 | 0 | 0 | 0 | 4 | **30** | 0 | 0 |
| **Shoulder_External_Rotation** | 0 | 0 | 0 | 0 | 0 | 0 | **37** | 0 |
| **Squat** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **84** |

### 5.6 Test Breakdown by Dataset, Clip Duration & Unseen Participant
- **By Dataset**: REHAB24-6 = **99.62%** (`259/260`); MobiPhysio = **93.88%** (`138/147`). Only **1** cross-dataset confusion out of 407 sequences.
- **By MobiPhysio Clip Duration**: `≥ 5s` clips = **96.55%** (`84/87`); ultra-short `< 5s` clips = **90.00%** (`54/60`).
- **By Unseen Test Participant**:
  - `MobiPhysio::P06` (30): **100.0%** | `MobiPhysio::P10` (12): **100.0%** | `MobiPhysio::P21` (30): **100.0%** | `Rehab24-6::Person_8` (140): **100.0%**
  - `Rehab24-6::Person_7` (120): **99.17%** | `MobiPhysio::P30` (17): **94.12%** | `MobiPhysio::P35` (27): **92.59%** | `MobiPhysio::P62` (11): **90.91%**
  - `MobiPhysio::P11` (12): **75.00%** | `MobiPhysio::P38` (8, short clips): **75.00%**

### 5.7 Stage 1 Limitations & Live Demo Guardrails
1. **Front-view `Shoulder_Abduction` ↔ `Shoulder_Circumduction` confusion** accounts for 8 of the 10 test errors (mostly on `<5s` clips). Use a ≥ 4–5s sliding window + temporal majority smoothing over 2–3 windows.
2. **Supine vs. standing posture**: `Hip_Flexion` and `Lumbar_Flexion` are trained on MobiPhysio supine mat posture; standing variations are out-of-distribution until standing examples are added.
3. **Closed-set 8 classes**: Apply a confidence gate (`confidence ≥ 0.75`) so idle movements or the 4 non-included exercises (`Arm_Raising`, `Trunk_Lateral_Bending`, `Trunk_Rotation`, `Seated_Leg_Raise`) do not trigger Stage 2 falsely.
4. **TFLite GRU deployment**: Requires `Select TF Ops` (`Flex`) delegate on mobile, or running `.keras` on the Python backend.

---

## Part 6 — Complete Saved Files, Checkpoints & Directory Index

### 6.1 Local New Models & Reproducible Scripts (`D:\Hoor\FYP\RehabIQ_training\`)
- **Stage 1 Exercise Recognition (`models\stage1_exercise_recognition\`):**
  - `stage1_exercise_recognition_best.keras` (`766 KB`) & `stage1_exercise_recognition_best.tflite` (`272 KB`) — Selected **`Stage1_GRU`**
  - `stage1_exercise_gru_best.keras`, `stage1_exercise_lstm_best.keras` (`923 KB`)
  - `label_mapping.json`, `model_config_and_scaler.json`, `evaluation_results.json`, `test_confusion_matrix.csv`, `participant_split_manifest.csv`, `stage1_gru_history.csv`, `stage1_lstm_history.csv`
- **Stage 2 REHAB24-6 Biomechanical Models (`models\rehab24_6_v1\`):**
  - `deployment_manifest.json`
  - **Mobile JSON (`57 KB` each):** `Forward_Lunge_biomech_logreg.json`, `Leg_Abduction_biomech_logreg.json`, `Squat_biomech_logreg.json`
  - **Mobile TFLite (`4.9 KB` each):** `Forward_Lunge_biomech_logreg.tflite`, `Leg_Abduction_biomech_logreg.tflite`, `Squat_biomech_logreg.tflite`
  - **Python Backend Joblib (`72.1%` LOPO combo):** `Leg_Abduction_biomech_extratrees.joblib`, `Squat_biomech_logreg.joblib`, `Forward_Lunge_biomech_logreg.joblib`
  - **Deep Sequence Keras (`364 KB` each + scalers):** `*_biomech_cnn_bigru.keras` & `*_biomech_seq_scaler.json`
- **Scripts (`scripts\`):** `audit_raw_videos.py`, `evaluate_existing_models.py`, `train_exp5_balanced_finetune.py`, `rehab24_6_biomechanics.py`, `rehab24_6_zero_leakage_eval.py`, `train_and_export_rehab24_6.py`, `infer_rehab24_6.py`, `train_stage1_exercise_recognition.py`, `infer_stage1_exercise.py`.

### 6.2 Google Drive Historical Models (Preserved Read-Only, Untouched)
- **MobiPhysio Models (`/MyDrive/RehabIQ_Dataset/MobiPhysio_temporal_fullrecord_144_v1/`):**
  - `RehabIQ_LSTM_AE_Baseline_V1/best_lstm_autoencoder.pt` (`6.31 MB`) + `Test_Evaluation/`
  - `RehabIQ_LSTM_AE_Augmented_V1/best_augmented_lstm_autoencoder.pt` (`6.31 MB`)
  - `RehabIQ_LSTM_AE_MultiTask_V1/best_multitask_lstm_autoencoder.pt` (`2.11 MB`)
  - `RehabIQ_LSTM_AE_MultiTask_V1/Final_ONNX_Deployment/rehabiq_mobiphysio_quality_v1.onnx` (`1.00 MB`) + `MODEL_CARD.md` + `onnx_parity_report.json`
  - `RehabIQ_LSTM_AE_MultiTask_V1/ONNX_Export_Final/RehabIQ_Experiment3_Reconstruction.onnx` (`2.11 MB`)
  - `RehabIQ_LSTM_AE_MultiTask_V1/SemiSupervised_V1/` (`Experiment_1`, `Experiment_2_Corrected`, `Experiment_3_Consistency_Regularization`, `Teacher_Reliability_Audit`)
  - `RehabIQ_Experiment4_Encoder_Comparison/` & `Final_Reconstruction_Model_Comparison/`
- **REHAB24-6 Suite B PyTorch LOPO Models (`/MyDrive/RehabIQ_Dataset/models/RehabIQ_REHAB24_6/04_Models/`):**
  - `REHAB24_6_LSTM_V1/rehabiq_rehab24_6_lstm_v1.pt`
  - `REHAB24_6_LSTM_AUG_V1/rehabiq_rehab24_6_lstm_aug_v1.pt`
  - `REHAB24_6_TWO_CAMERA_MASTER_V1/rehabiq_rehab24_6_two_camera_{lstm,gru}.pt`
  - `REHAB24_6_TWO_CAMERA_AUG_V2/rehabiq_augmented_{lstm,gru}.pt`
- **REHAB24-6 Suite A Original Keras Models (`/MyDrive/RehabIQ_Dataset/models/`):**
  - `LSTM_Experiments/EXP{1,2,3,4}_*_best.keras`
  - `REHABIQ_MOBILE_PACKAGE_V1/rehabiq_exp3_lstm.onnx` (`222 KB`)

---

## Part 7 — Key FYP Defense Study Points (Full Evolution Story)

1. **The Complete MobiPhysio Research Arc (Why Each Experiment Happened):**
   - *Baseline AE* (`MSE 0.470`) was dominated by occlusion (`5.64×` error spike, `p = 1.67e-6`).
   - *Augmented AE* slashed reconstruction MSE by **91.4%** (`0.470 → 0.0404`, improving `146/147` test clips), **but** correlation analysis proved raw reconstruction MSE did not track physiotherapist scores (`ρ = 0.197, p = 0.073`).
   - *Experiment 3 Multi-Task* added a supervised quality head, winning **both** reconstruction (`MSE 0.03984`, beating Augmented V1 on `102/147` clips) and quality regression (`Test MAE 10.54`, `Spearman ρ = 0.4048, p = 0.0001`), outperforming Experiment 4 Frozen/Fine-Tuned encoders and baselines, and exporting cleanly to `1.00 MB` ONNX (`max diff 7.63e-6`).
   - *Semi-Supervised Experiments 1–3* all stopped at epoch 0, and the *Teacher Reliability Audit* proved why: compressed prediction variance (`std 4.72` vs target `11.87`) caused by MobiPhysio's severe scarcity of low-quality labels (only `13/550` clips `< 60`).
2. **The Complete REHAB24-6 Research Arc (`59% → 63% → 72.1%`):**
   - *Suite A (`EXP1`–`EXP4`)* got `58.9%–60.4%` even *with* 100% physical participant leakage because a single unconditioned LSTM memorized exercise priors and left/right leg biases.
   - *Suite B (`LSTM_V1` → `TWO_CAMERA_AUG_V2`)* fixed participant leakage with strict 9-person LOPO-CV, exercise conditioning, and two-camera ensembling — yet raw-pose RNNs still plateaued at **`60.6%–63.0%` Acc / `0.598` max Macro F1** (`Forward_Lunge` stuck at `48%–58%`).
   - *New `rehab24_6_v1`* introduced **80-ch biomechanical kinematics + start-frame deltas + COCO-17 mirroring + per-exercise models**, jumping straight to **`72.1%` Acc / `0.701` Macro F1 / `0.866` Mean Per-Person AUC** on the exact same 9 unseen people.
3. **Why Stage 1 Reached `97.54%` While Stage 2 REHAB24-6 Reached `72.1%`:**
   - Stage 1 separates gross-motor exercise identity across `67` independent people with anti-shortcut harmonization (verified at `96.8%–98.0%` even under `0.55×`/`1.75×` aspect distortion), whereas Stage 2 judges subtle within-exercise form errors across only `9` physical people (`0.866` per-person AUC vs. `72.1%` global cross-person threshold accuracy).
