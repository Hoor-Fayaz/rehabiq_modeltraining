"""
RehabIQ — REHAB24-6 Deployment Inference Helper (v1)
====================================================
Loads the exported per-exercise biomechanical models from
D:\\Hoor\\FYP\\RehabIQ_training\\models\\rehab24_6_v1 and runs correctness
scoring on a single repetition pose sequence of shape (144, 68) + mask (144,).
"""

import os
import json
import joblib
import numpy as np
from rehab24_6_biomechanics import extract_biomech_sequences, extract_tabular_kinematic_summary


class Rehab246Predictor:
    def __init__(self, models_dir: str = r"D:\Hoor\FYP\RehabIQ_training\models\rehab24_6_v1", backend: str = "joblib"):
        """
        backend:
          - 'joblib': uses ExtraTrees for Leg_Abduction (76.0% LOPO Acc) and LogReg for Squat/Forward_Lunge
          - 'json'  : pure NumPy/math inference from *_biomech_logreg.json (mirrors React Native JS formula)
        """
        self.models_dir = models_dir
        self.backend = backend
        with open(os.path.join(models_dir, "deployment_manifest.json")) as f:
            self.manifest = json.load(f)
        self._models = {}
        for ex, info in self.manifest["exercises"].items():
            if backend == "joblib":
                self._models[ex] = joblib.load(os.path.join(models_dir, info["recommended_python_model"]))
            elif backend == "json":
                with open(os.path.join(models_dir, info["recommended_js_json_model"])) as jf:
                    self._models[ex] = json.load(jf)
            else:
                raise ValueError(f"Unsupported backend: {backend}")

    def predict(self, exercise: str, pose_seq: np.ndarray, valid_mask: np.ndarray) -> dict:
        """
        exercise  : 'Forward_Lunge' | 'Leg_Abduction' | 'Squat'
        pose_seq  : float32 array (144, 68) hip-centered COCO-17 [x, y, z, vis]
        valid_mask: bool array (144,)
        """
        if exercise not in self._models:
            raise KeyError(f"Unknown exercise '{exercise}'. Expected one of {list(self._models.keys())}")
        X = np.asarray(pose_seq, dtype=np.float32)[None, :, :]
        M = np.asarray(valid_mask, dtype=bool)[None, :]
        B = extract_biomech_sequences(X, M)
        feat = extract_tabular_kinematic_summary(B, M)

        if self.backend == "joblib":
            prob = float(self._models[exercise].predict_proba(feat)[0, 1])
        else:
            m = self._models[exercise]
            z = float(((feat[0] - np.asarray(m["scaler_mean"])) / np.asarray(m["scaler_scale"])) @ np.asarray(m["weights"]) + m["bias"])
            prob = float(1.0 / (1.0 + np.exp(-z)))

        return {
            "exercise": exercise,
            "correctness_probability": round(prob, 4),
            "prediction": "correct" if prob >= 0.5 else "incorrect",
            "threshold": 0.5,
            "backend": self.backend,
        }
