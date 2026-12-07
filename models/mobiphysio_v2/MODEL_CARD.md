# RehabIQ MobiPhysio Biomechanical Models (v2)

## Overview
- **Dataset:** MobiPhysio v1.1 (*Data in Brief*, 2026; `doi:10.7910/DVN/XSI0QN`)
- **Training Corpus:** All 992 processed Google Drive recordings (550 physiotherapist-scored `P01-P24` + 442 Phase-2 expert manifold `P26-P62`)
- **Input Contract:** Pure 2D COCO-17 `(x, y, confidence)` + real `timestamps_ms` (zero 3D `z`-depth dependency)
- **Outputs:** Standardized binary correctness classification (`Correct` / `Needs Correction` + probability `0-100%`, matching REHAB24-6) + companion continuous `0-100` EAAQ quality score + 7-item EAAQ (`PF1-PF4`, `CF1-CF3`) breakdown.

## Zero-Leakage Leave-One-Participant-Out (LOPO) Results

| Exercise | Code | Cutoff | Classifier | ROC-AUC | Mean-Person AUC | BAcc | Acc | Reg MAE (vs Base) | Reg Spearman |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| Hip_Flexion | E07 | >=80 | `logreg` | 0.723 | 0.736 | 62.2% | 63.9% | 9.07 (+3.39) | +0.622 |
| Lumbar_Flexion | E08 | >=85 | `logreg` | 0.691 | 0.764 | 63.2% | 73.8% | 6.12 (+1.38) | +0.303 |
| Shoulder_Abduction | E01 | >=80 | `rbf_svm` | 0.668 | 0.674 | 65.9% | 66.4% | 9.27 (+0.33) | +0.177 |
| Shoulder_Circumduction | E05 | >=85 | `logreg` | 0.708 | 0.782 | 62.7% | 62.7% | 9.64 (+1.10) | +0.192 |
| Shoulder_External_Rotation | E03 | >=80 | `rbf_svm` | 0.709 | 0.709 | 68.4% | 73.6% | 9.56 (+0.56) | +0.215 |

- **Overall LOPO Regression (`n=550`):** MAE `8.91` (baseline `10.09`, gain `+1.18`), RMSE `12.46`, R2 `+0.220`, Spearman `+0.528`, Pred Std `8.36` vs Actual `14.11`.
- **Exact Original Drive Validation Split (`n=108`):** MAE **`9.30`** vs Old ONNX `9.23`, RMSE **`11.58`** vs Old ONNX `11.88`, R2 **`+0.047`** vs `0.007`, Spearman **`+0.296`** vs `0.214`.

## Parity Verification
- All 5 mobile JSON classifiers and all 5 mobile JSON regressors passed bit-exact parity checks against scikit-learn (`max_abs_diff < 1e-5` on all 550 scored recordings).
