r"""
RehabIQ — Standalone Inference Helper for MobiPhysio v2 Exported Models
=======================================================================
Loads zero-dependency mobile JSON artifacts from:
  D:\Hoor\FYP\RehabIQ_training\models\mobiphysio_v2\

Returns unified classification (Correct / Needs Correction + probability),
continuous 0-100 EAAQ quality score, and 7-item EAAQ (PF1-PF4, CF1-CF3) breakdown.
"""

import json
import os
import sys
import numpy as np

from mobiphysio_biomechanics import extract_eaaq_tabular_features
from train_and_export_mobiphysio_v2 import (
    apply_expert_manifold_np,
    predict_json_classifier,
    predict_json_regressor,
)

DEFAULT_MODEL_DIR = r"D:\Hoor\FYP\RehabIQ_training\models\mobiphysio_v2"


def infer_mobiphysio_v2(
    exercise: str,
    pose_tx17x4: np.ndarray,
    timestamps_ms: np.ndarray,
    valid_ratio: float = 1.0,
    model_dir: str = DEFAULT_MODEL_DIR,
) -> dict:
    with open(os.path.join(model_dir, f"{exercise}_biomech_classifier.json"), "r", encoding="utf-8") as f:
        clf_json = json.load(f)
    with open(os.path.join(model_dir, f"{exercise}_eaaq_regressor.json"), "r", encoding="utf-8") as f:
        reg_json = json.load(f)
    with open(os.path.join(model_dir, f"{exercise}_eaaq_7item_ridge.json"), "r", encoding="utf-8") as f:
        sub_json = json.load(f)

    feat = extract_eaaq_tabular_features(pose_tx17x4, timestamps_ms, exercise, valid_ratio=valid_ratio)[None, :]
    prob = float(predict_json_classifier(feat, clf_json)[0])
    score_0_100 = float(np.clip(predict_json_regressor(feat, reg_json)[0], 0.0, 100.0))

    # 7-item EAAQ breakdown
    dom_idx = np.asarray(sub_json["domain_feature_indices"], dtype=int)
    X_in = apply_expert_manifold_np(feat[:, dom_idx], sub_json.get("expert_manifold"))
    mu = np.asarray(sub_json["scaler_mean"], dtype=np.float64)
    sc = np.asarray(sub_json["scaler_scale"], dtype=np.float64)
    Xs = (X_in.astype(np.float64) - mu) / sc
    subscores = {}
    for qname, head in sub_json["item_heads"].items():
        if head["constant"] is not None:
            val = float(head["constant"])
        else:
            val = float(Xs[0] @ np.asarray(head["weights"], dtype=np.float64) + float(head["bias"]))
        subscores[qname] = round(float(np.clip(val, 0.0, 1.0)), 3)

    return {
        "exercise": exercise,
        "exercise_code": clf_json["exercise_code"],
        "correctness_probability": round(prob, 4),
        "predicted_label": "Correct" if prob >= clf_json["threshold"] else "Needs Correction",
        "classification_cutoff_eaaq": clf_json["classification_cutoff_eaaq"],
        "predicted_eaaq_score_0_100": round(score_0_100, 2),
        "eaaq_subscores": subscores,
    }


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python infer_mobiphysio_v2.py <ExerciseName> <path/to/recording.npz>")
        sys.exit(1)
    ex_arg, npz_arg = sys.argv[1], sys.argv[2]
    z = np.load(npz_arg, allow_pickle=True)
    orig_n = float(z["original_frame_count"].item()) if "original_frame_count" in z else 144.0
    valid_n = float(z["valid_frame_count"].item()) if "valid_frame_count" in z else orig_n
    res = infer_mobiphysio_v2(ex_arg, z["pose_sequence"], z["timestamps_ms"], valid_ratio=valid_n / max(orig_n, 1.0))
    print(json.dumps(res, indent=2))
