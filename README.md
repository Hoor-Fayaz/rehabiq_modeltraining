# RehabIQ Training & Audit Workspace (REHAB24-6 Focus)

Reproducible read-only audit and zero-leakage evaluation scripts for RehabIQ's REHAB24-6 exercises (`Forward_Lunge`, `Leg_Abduction`, `Squat`). Original checkpoints in Google Drive and raw videos in `D:\Hoor\FYP\RehabIQ_Backup\Raw` are never modified or overwritten.

## Scripts

- [`scripts/evaluate_existing_models.py`](scripts/evaluate_existing_models.py): Evaluates the four existing Drive checkpoints (`EXP1`–`EXP4`) on the original Stage 10 splits with bit-exact parity verification and physical `person_id` leakage checks.
- [`scripts/audit_raw_videos.py`](scripts/audit_raw_videos.py): Frame-level OpenCV audit of local raw videos matched against `Physiotherapist Exercise Marking .csv`.
- [`scripts/train_exp5_balanced_finetune.py`](scripts/train_exp5_balanced_finetune.py): Minimal fine-tune experiment (`EXP5`) reusing `EXP4_combined_best.keras` with per-exercise balanced sample weights and Validation Macro-F1 selection.
- [`scripts/rehab24_6_biomechanics.py`](scripts/rehab24_6_biomechanics.py): Reusable COCO-17 left-right pose mirroring and 80-channel biomechanical kinematic feature extractor (2D/3D joint angles, trunk lean, knee-valgus proxy, start-frame-relative deltas, and temporal velocities).
- [`scripts/rehab24_6_zero_leakage_eval.py`](scripts/rehab24_6_zero_leakage_eval.py): Strict Leave-One-Person-Out (LOPO-CV) unseen-participant benchmark on REHAB24-6 (`person_id = 1..9`) comparing classical kinematic classifiers against raw-pose vs. mirrored-biomechanical 1D-CNN+BiGRU sequence models.
