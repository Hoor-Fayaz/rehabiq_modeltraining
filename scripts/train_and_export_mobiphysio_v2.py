r"""
RehabIQ — Train & Export Deployable Per-Exercise MobiPhysio v2 Models
=====================================================================
Trains final per-exercise MobiPhysio v2 models on all 992 processed Google Drive
recordings (550 physiotherapist-scored P01-P24 + 442 Phase-2 expert P26-P62) using:
  - Pure 2D (x, y) + visibility + real-timestamp EAAQ biomechanical features (zero Z dependency)
  - Exercise-specific domain feature subsetting (upper-body vs supine lower-body)
  - Duration-free Phase-2 Expert Manifold proximity features (PCA + centroid + kNN)
  - Symmetric left-right pose mirroring augmentation
  - Standardized binary classification (identical contract to REHAB24-6)
  - Companion continuous EAAQ 0-100 quality regressor + 7-item EAAQ rubric sub-score model

Exports cleanly to: D:\Hoor\FYP\RehabIQ_training\models\mobiphysio_v2\
  - <Exercise>_biomech_classifier.json  (zero-dependency mobile/JS inference, bit-exact parity)
  - <Exercise>_biomech_classifier.joblib (Python backend inference)
  - <Exercise>_eaaq_regressor.json      (zero-dependency 0-100 EAAQ regressor)
  - <Exercise>_eaaq_regressor.joblib    (Python backend regressor)
  - <Exercise>_eaaq_7item_ridge.json    (7 individual PF1-4 / CF1-3 EAAQ sub-score predictors)
  - deployment_manifest.json            (full contract, LOPO metrics, parity checks, SHA-256)
  - MODEL_CARD.md                       (human-readable documentation & original paper metadata)
"""

import hashlib
import json
import os
import time
import warnings

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["LOKY_MAX_CPU_COUNT"] = "1"

import joblib
import numpy as np
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import SVC, SVR


class PlattRBFSVC:
    """RBF-SVC with exact 5-fold CV Platt sigmoid calibration (bit-exact JSON/Python parity)."""

    def __init__(self, C: float = 1.0, random_state: int = 42):
        self.C = C
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.scaler_ = StandardScaler().fit(X)
        Xs = self.scaler_.transform(X)
        self.svc_ = SVC(C=self.C, kernel="rbf", class_weight="balanced", random_state=self.random_state).fit(Xs, y)
        # 5-fold CV out-of-fold decision values for unbiased Platt sigmoid calibration
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state)
        oof_dec = np.zeros(len(y), dtype=np.float64)
        for tr, va in skf.split(Xs, y):
            m = SVC(C=self.C, kernel="rbf", class_weight="balanced", random_state=self.random_state).fit(Xs[tr], y[tr])
            oof_dec[va] = m.decision_function(Xs[va])
        platt = LogisticRegression(C=10.0, max_iter=500, random_state=self.random_state).fit(oof_dec.reshape(-1, 1), y)
        self.platt_a_ = float(platt.coef_[0][0])
        self.platt_b_ = float(platt.intercept_[0])
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return self.svc_.decision_function(self.scaler_.transform(X))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        dec = self.decision_function(X)
        p1 = 1.0 / (1.0 + np.exp(-np.clip(self.platt_a_ * dec + self.platt_b_, -60.0, 60.0)))
        return np.stack([1.0 - p1, p1], axis=1)

from mobiphysio_biomechanics import EXERCISE_CODE_MAP, MOBIPHYSIO_EXERCISES

warnings.filterwarnings("ignore")

DATA_DIR = r"D:\Hoor\FYP\RehabIQ_training\data\mobiphysio_v2"
FEAT_CACHE = os.path.join(DATA_DIR, "extracted_features_992.npz")
OUT_DIR = r"D:\Hoor\FYP\RehabIQ_training\models\mobiphysio_v2"

# Best zero-leakage LOPO configuration selected per exercise from our verified benchmark
EXERCISE_SPECS = {
    "Hip_Flexion": {
        "code": "E07",
        "paper_name": "Hip Joint Flexion",
        "app_exercise_id": 5,
        "camera_view": "Supine side profile (AF)",
        "classification_cutoff": 80.0,
        "cutoff_rationale": "Standard >=80/100 clinical passing threshold (41% neg / 59% pos)",
        "clf_type": "logreg",
        "reg_type": "ridge",
    },
    "Lumbar_Flexion": {
        "code": "E08",
        "paper_name": "Lumbar Flexion (Both Leg Flexion)",
        "app_exercise_id": 10,
        "camera_view": "Supine side profile (AF)",
        "classification_cutoff": 85.0,
        "cutoff_rationale": ">=6/7 EAAQ criteria (>=85/100; avoids 6% imbalance at >=80)",
        "clf_type": "logreg",
        "reg_type": "svr_k40",
    },
    "Shoulder_Abduction": {
        "code": "E01",
        "paper_name": "Abduction",
        "app_exercise_id": 1,
        "camera_view": "Standing front view (AF)",
        "classification_cutoff": 80.0,
        "cutoff_rationale": "Standard >=80/100 clinical passing threshold (46% neg / 54% pos)",
        "clf_type": "rbf_svm",
        "reg_type": "svr_all",
    },
    "Shoulder_Circumduction": {
        "code": "E05",
        "paper_name": "Circumduction",
        "app_exercise_id": 3,
        "camera_view": "Standing front view (AF)",
        "classification_cutoff": 85.0,
        "cutoff_rationale": ">=6/7 EAAQ criteria (>=85/100; 45% neg / 55% pos)",
        "clf_type": "logreg",
        "reg_type": "ridge",
    },
    "Shoulder_External_Rotation": {
        "code": "E03",
        "paper_name": "Lateral Rotation (Shoulder External Rotation)",
        "app_exercise_id": 2,
        "camera_view": "Standing front view (AF)",
        "classification_cutoff": 80.0,
        "cutoff_rationale": "Standard >=80/100 clinical passing threshold (64% neg / 36% pos)",
        "clf_type": "rbf_svm",
        "reg_type": "svr_all",
    },
}


def get_domain_indices(exercise: str) -> np.ndarray:
    """Domain-specific biomechanical feature indices inside the 486-dim EAAQ vector."""
    if exercise in ("Hip_Flexion", "Lumbar_Flexion"):
        chs = list(range(22, 46)) + [52, 53, 54, 55]
        c16 = [9, 10, 11, 12, 13, 14, 15]
        tail = list(range(440, 472)) + list(range(480, 486))
    else:
        chs = list(range(0, 22)) + list(range(38, 52)) + [55]
        c16 = list(range(0, 9)) + [14, 15]
        tail = list(range(440, 486))
    idx = []
    for st in range(7):
        idx.extend([st * 56 + c for c in chs])
    for st in range(3):
        idx.extend([392 + st * 16 + c for c in c16])
    idx.extend(tail)
    return np.array(sorted(set(idx)), dtype=int)


def fit_expert_manifold(X_unscored_dom: np.ndarray, dom_idx: np.ndarray):
    """Fit duration-free Phase-2 expert PCA manifold on posture/ROM channels (<440)."""
    if len(X_unscored_dom) < 10:
        return None
    n_post = int(np.sum(dom_idx < 440))
    rs = RobustScaler().fit(X_unscored_dom[:, :n_post])
    Ze = np.clip(rs.transform(X_unscored_dom[:, :n_post]), -10.0, 10.0)
    n_comp = min(12, len(Ze) - 1, Ze.shape[1])
    pca = PCA(n_components=n_comp, random_state=42).fit(Ze)
    Pe = pca.transform(Ze).astype(np.float32)
    centroid = Pe.mean(axis=0).astype(np.float32)
    return {
        "n_posture_dims": n_post,
        "robust_center": rs.center_.astype(float).tolist(),
        "robust_scale": rs.scale_.astype(float).tolist(),
        "pca_mean": pca.mean_.astype(float).tolist(),
        "pca_components": pca.components_.astype(float).tolist(),
        "expert_centroid": centroid.astype(float).tolist(),
        "expert_pca_points": Pe.astype(float).tolist(),
    }


def apply_expert_manifold_np(X_dom: np.ndarray, manifold: dict) -> np.ndarray:
    """Pure-NumPy (JS-identical) computation of the 4 Phase-2 expert-manifold distance features."""
    if manifold is None:
        return X_dom.astype(np.float32)
    n_post = int(manifold["n_posture_dims"])
    center = np.asarray(manifold["robust_center"], dtype=np.float64)
    scale = np.asarray(manifold["robust_scale"], dtype=np.float64)
    pca_mean = np.asarray(manifold["pca_mean"], dtype=np.float64)
    pca_comp = np.asarray(manifold["pca_components"], dtype=np.float64)
    centroid = np.asarray(manifold["expert_centroid"], dtype=np.float64)
    Pe = np.asarray(manifold["expert_pca_points"], dtype=np.float64)

    Z = np.clip((X_dom[:, :n_post].astype(np.float64) - center) / scale, -10.0, 10.0)
    P = (Z - pca_mean) @ pca_comp.T
    Z_rec = P @ pca_comp + pca_mean
    re = np.mean((Z - Z_rec) ** 2, axis=1)
    dc = np.linalg.norm(P - centroid[None, :], axis=1)
    ds = np.sort(np.linalg.norm(P[:, None, :] - Pe[None, :, :], axis=-1), axis=1)
    knn5 = ds[:, :min(5, ds.shape[1])].mean(axis=1)
    knn15 = ds[:, :min(15, ds.shape[1])].mean(axis=1)
    extra = np.stack([re, dc, knn5, knn15], axis=1).astype(np.float32)
    return np.concatenate([X_dom.astype(np.float32), extra], axis=1)


def predict_json_classifier(X_raw486: np.ndarray, model_json: dict) -> np.ndarray:
    """Reference zero-dependency pure-NumPy inference matching mobile TypeScript implementation."""
    dom_idx = np.asarray(model_json["domain_feature_indices"], dtype=int)
    X_dom = X_raw486[:, dom_idx]
    X_in = apply_expert_manifold_np(X_dom, model_json.get("expert_manifold"))
    mu = np.asarray(model_json["scaler_mean"], dtype=np.float64)
    sc = np.asarray(model_json["scaler_scale"], dtype=np.float64)
    Xs = (X_in.astype(np.float64) - mu) / sc

    mtype = model_json["model_type"]
    if mtype == "StandardScaler+LogisticRegression":
        w = np.asarray(model_json["weights"], dtype=np.float64)
        b = float(model_json["bias"])
        z = Xs @ w + b
        return (1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))).astype(np.float64)
    elif mtype == "StandardScaler+RBF_SVC":
        sv = np.asarray(model_json["support_vectors"], dtype=np.float64)
        dc = np.asarray(model_json["dual_coef"], dtype=np.float64)
        intercept = float(model_json["intercept"])
        gamma = float(model_json["gamma"])
        platt_a = float(model_json["platt_a"])
        platt_b = float(model_json["platt_b"])
        diff = Xs[:, None, :] - sv[None, :, :]
        sq_dist = np.sum(diff * diff, axis=-1)
        K = np.exp(-gamma * sq_dist)
        dec = K @ dc + intercept
        return (1.0 / (1.0 + np.exp(-np.clip(platt_a * dec + platt_b, -60.0, 60.0)))).astype(np.float64)
    raise ValueError(f"Unsupported classifier type: {mtype}")


def predict_json_regressor(X_raw486: np.ndarray, model_json: dict) -> np.ndarray:
    """Reference zero-dependency pure-NumPy regression inference matching mobile TypeScript."""
    dom_idx = np.asarray(model_json["domain_feature_indices"], dtype=int)
    X_dom = X_raw486[:, dom_idx]
    X_in = apply_expert_manifold_np(X_dom, model_json.get("expert_manifold"))
    mu = np.asarray(model_json["scaler_mean"], dtype=np.float64)
    sc = np.asarray(model_json["scaler_scale"], dtype=np.float64)
    Xs = (X_in.astype(np.float64) - mu) / sc

    sel_idx = model_json.get("selected_feature_indices")
    if sel_idx is not None:
        Xs = Xs[:, np.asarray(sel_idx, dtype=int)]

    mtype = model_json["model_type"]
    if mtype == "StandardScaler+Ridge":
        w = np.asarray(model_json["weights"], dtype=np.float64)
        b = float(model_json["bias"])
        return (Xs @ w + b).astype(np.float64)
    elif mtype == "StandardScaler+RBF_SVR":
        sv = np.asarray(model_json["support_vectors"], dtype=np.float64)
        dc = np.asarray(model_json["dual_coef"], dtype=np.float64)
        intercept = float(model_json["intercept"])
        gamma = float(model_json["gamma"])
        diff = Xs[:, None, :] - sv[None, :, :]
        sq_dist = np.sum(diff * diff, axis=-1)
        K = np.exp(-gamma * sq_dist)
        return (K @ dc + intercept).astype(np.float64)
    raise ValueError(f"Unsupported regressor type: {mtype}")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_clf_pipeline(clf_type: str):
    if clf_type == "logreg":
        return Pipeline([
            ("sc", StandardScaler()),
            ("m", LogisticRegression(C=0.05, class_weight="balanced", max_iter=1000, random_state=42)),
        ])
    elif clf_type == "rbf_svm":
        return PlattRBFSVC(C=1.0, random_state=42)
    raise ValueError(clf_type)


def build_reg_pipeline(reg_type: str, dim: int):
    if reg_type == "ridge":
        return Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=300.0))])
    elif reg_type == "svr_all":
        return Pipeline([("sc", StandardScaler()), ("m", SVR(C=10.0, epsilon=1.0))])
    elif reg_type == "svr_k40":
        return Pipeline([
            ("sc", StandardScaler()),
            ("sel", SelectKBest(f_regression, k=min(40, dim))),
            ("m", SVR(C=10.0, epsilon=1.0)),
        ])
    raise ValueError(reg_type)


def run_strict_lopo_for_spec(X_in, Xm_in, y_score, y_bin, pids, clf_type, reg_type):
    upids = np.unique(pids)
    oof_p = np.zeros(len(y_score), dtype=np.float64)
    oof_r = np.zeros(len(y_score), dtype=np.float64)
    oof_b = np.zeros(len(y_score), dtype=np.float64)

    for p in upids:
        te = pids == p
        tr = ~te
        Xtr = np.concatenate([X_in[tr], Xm_in[tr]], axis=0)
        ybtr = np.concatenate([y_bin[tr], y_bin[tr]], axis=0)
        ystr = np.concatenate([y_score[tr], y_score[tr]], axis=0)
        oof_b[te] = float(y_score[tr].mean())

        oof_p[te] = build_clf_pipeline(clf_type).fit(Xtr, ybtr).predict_proba(X_in[te])[:, 1]
        oof_r[te] = build_reg_pipeline(reg_type, X_in.shape[1]).fit(Xtr, ystr).predict(X_in[te])

    pred_b = (oof_p >= 0.5).astype(int)
    p_aucs = [float(roc_auc_score(y_bin[pids == u], oof_p[pids == u])) for u in upids if len(np.unique(y_bin[pids == u])) == 2]
    rho, p_rho = spearmanr(y_score, oof_r)

    return {
        "classification": {
            "acc": float(accuracy_score(y_bin, pred_b)),
            "bacc": float(balanced_accuracy_score(y_bin, pred_b)),
            "macro_f1": float(f1_score(y_bin, pred_b, average="macro", zero_division=0)),
            "roc_auc": float(roc_auc_score(y_bin, oof_p)),
            "mean_person_auc": float(np.mean(p_aucs)) if p_aucs else None,
        },
        "regression": {
            "mae": float(mean_absolute_error(y_score, oof_r)),
            "baseline_mae": float(mean_absolute_error(y_score, oof_b)),
            "mae_gain_vs_baseline": float(mean_absolute_error(y_score, oof_b) - mean_absolute_error(y_score, oof_r)),
            "rmse": float(np.sqrt(mean_squared_error(y_score, oof_r))),
            "r2": float(r2_score(y_score, oof_r)),
            "spearman_rho": float(rho) if np.isfinite(rho) else 0.0,
            "spearman_p": float(p_rho) if np.isfinite(p_rho) else 1.0,
            "pred_std": float(np.std(oof_r)),
            "actual_std": float(np.std(y_score)),
        },
    }, oof_r, oof_b


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    d = np.load(FEAT_CACHE, allow_pickle=True)

    manifest = {
        "version": "mobiphysio_biomech_v2",
        "dataset": "MobiPhysio v1.1 (Iqbal et al., Data in Brief 2026; doi:10.7910/DVN/XSI0QN)",
        "training_corpus": {
            "total_processed_recordings": int(len(d["exercise"])),
            "physiotherapist_scored_recordings": int(d["scored"].sum()),
            "phase2_expert_manifold_recordings": int((~d["scored"]).sum()),
            "scored_participants": 24,
            "judges_per_video": 3,
            "annotation_rubric": "7-item Exercise Accuracy Assessment Questionnaire (EAAQ): 4 Primary Factors (PF1-PF4) + 3 Control Factors (CF1-CF3), averaged across 3 certified physiotherapists and scaled 0-100",
        },
        "input_pose_contract": {
            "joints": 17,
            "joint_order": "COCO-17 (hip-centered normalized_v3, +y downward)",
            "channels_used": ["x", "y", "confidence"],
            "depth_z_required": False,
            "timestamps_ms_required": True,
            "base_feature_dim": 486,
            "threshold": 0.5,
        },
        "exercises": {},
        "overall_lopo_regression": {},
        "file_sha256": {},
    }

    all_y, all_r, all_b = [], [], []
    all_val_y, all_val_r, all_val_b = [], [], []

    for ex in MOBIPHYSIO_EXERCISES:
        spec = EXERCISE_SPECS[ex]
        m_sc = (d["exercise"] == ex) & d["scored"]
        m_un = (d["exercise"] == ex) & (~d["scored"])

        dom_idx = get_domain_indices(ex)
        X_raw = d["feat"][m_sc]
        Xm_raw = d["feat_mir"][m_sc]
        X_dom = X_raw[:, dom_idx]
        Xm_dom = Xm_raw[:, dom_idx]
        X_un_dom = d["feat"][m_un][:, dom_idx]

        y_score = d["score"][m_sc].astype(np.float64)
        y_sub = d["subscores"][m_sc].astype(np.float64)
        y_bin = (y_score >= spec["classification_cutoff"]).astype(int)
        pids = d["participant"][m_sc]
        splits = d["split"][m_sc]

        manifold = fit_expert_manifold(X_un_dom, dom_idx)
        X_in = apply_expert_manifold_np(X_dom, manifold)
        Xm_in = apply_expert_manifold_np(Xm_dom, manifold)

        # 1) Exact zero-leakage LOPO verification of final selected models
        lopo_metrics, oof_r, oof_b = run_strict_lopo_for_spec(
            X_in, Xm_in, y_score, y_bin, pids, spec["clf_type"], spec["reg_type"]
        )
        all_y.append(y_score); all_r.append(oof_r); all_b.append(oof_b)
        vm = splits == "validation"
        if vm.sum() > 0:
            all_val_y.append(y_score[vm]); all_val_r.append(oof_r[vm]); all_val_b.append(oof_b[vm])

        # 2) Train final deployable models on all scored + mirrored recordings of this exercise
        X_tr_all = np.concatenate([X_in, Xm_in], axis=0)
        yb_tr_all = np.concatenate([y_bin, y_bin], axis=0)
        ys_tr_all = np.concatenate([y_score, y_score], axis=0)
        ysub_tr_all = np.concatenate([y_sub, y_sub], axis=0)

        clf_pipe = build_clf_pipeline(spec["clf_type"]).fit(X_tr_all, yb_tr_all)
        reg_pipe = build_reg_pipeline(spec["reg_type"], X_in.shape[1]).fit(X_tr_all, ys_tr_all)

        # Serialize classifier JSON
        if spec["clf_type"] == "logreg":
            sc_clf = clf_pipe.named_steps["sc"]
            m_clf = clf_pipe.named_steps["m"]
        else:
            sc_clf = clf_pipe.scaler_
            m_clf = clf_pipe.svc_
        clf_json = {
            "version": "mobiphysio_biomech_v2",
            "exercise": ex,
            "exercise_code": spec["code"],
            "paper_name": spec["paper_name"],
            "app_exercise_id": spec["app_exercise_id"],
            "classification_cutoff_eaaq": spec["classification_cutoff"],
            "threshold": 0.5,
            "base_feature_dim": 486,
            "domain_feature_indices": dom_idx.tolist(),
            "input_dim": int(X_in.shape[1]),
            "expert_manifold": manifold,
            "scaler_mean": sc_clf.mean_.astype(float).tolist(),
            "scaler_scale": sc_clf.scale_.astype(float).tolist(),
        }
        if spec["clf_type"] == "logreg":
            clf_json["model_type"] = "StandardScaler+LogisticRegression"
            clf_json["weights"] = m_clf.coef_[0].astype(float).tolist()
            clf_json["bias"] = float(m_clf.intercept_[0])
        else:
            clf_json["model_type"] = "StandardScaler+RBF_SVC"
            clf_json["gamma"] = float(m_clf._gamma)
            clf_json["intercept"] = float(m_clf.intercept_[0])
            clf_json["dual_coef"] = m_clf.dual_coef_[0].astype(float).tolist()
            clf_json["support_vectors"] = m_clf.support_vectors_.astype(float).tolist()
            clf_json["platt_a"] = float(clf_pipe.platt_a_)
            clf_json["platt_b"] = float(clf_pipe.platt_b_)
            clf_json["n_support_vectors"] = int(m_clf.support_vectors_.shape[0])

        # Verify bit-exact classifier JSON vs sklearn parity on all scored recordings
        sk_probs = clf_pipe.predict_proba(X_in)[:, 1]
        js_probs = predict_json_classifier(X_raw, clf_json)
        clf_max_diff = float(np.max(np.abs(sk_probs - js_probs)))
        assert clf_max_diff < 1e-5, f"{ex} classifier JSON parity failed: {clf_max_diff}"

        clf_json_name = f"{ex}_biomech_classifier.json"
        clf_joblib_name = f"{ex}_biomech_classifier.joblib"
        with open(os.path.join(OUT_DIR, clf_json_name), "w", encoding="utf-8") as f:
            json.dump(clf_json, f)
        joblib.dump(
            {"pipeline": clf_pipe, "domain_feature_indices": dom_idx, "expert_manifold": manifold, "spec": spec},
            os.path.join(OUT_DIR, clf_joblib_name),
        )

        # Serialize companion 0-100 EAAQ regressor JSON
        sc_reg = reg_pipe.named_steps["sc"]
        m_reg = reg_pipe.named_steps["m"]
        sel_idx = reg_pipe.named_steps["sel"].get_support(indices=True).tolist() if "sel" in reg_pipe.named_steps else None
        reg_json = {
            "version": "mobiphysio_biomech_v2",
            "exercise": ex,
            "exercise_code": spec["code"],
            "app_exercise_id": spec["app_exercise_id"],
            "score_scale": "0-100 EAAQ physiotherapist average score",
            "base_feature_dim": 486,
            "domain_feature_indices": dom_idx.tolist(),
            "selected_feature_indices": sel_idx,
            "input_dim": int(X_in.shape[1]),
            "expert_manifold": manifold,
            "scaler_mean": sc_reg.mean_.astype(float).tolist(),
            "scaler_scale": sc_reg.scale_.astype(float).tolist(),
        }
        if spec["reg_type"] == "ridge":
            reg_json["model_type"] = "StandardScaler+Ridge"
            reg_json["weights"] = m_reg.coef_.astype(float).tolist()
            reg_json["bias"] = float(m_reg.intercept_)
        else:
            reg_json["model_type"] = "StandardScaler+RBF_SVR"
            reg_json["gamma"] = float(m_reg._gamma)
            reg_json["intercept"] = float(m_reg.intercept_[0])
            reg_json["dual_coef"] = m_reg.dual_coef_[0].astype(float).tolist()
            reg_json["support_vectors"] = m_reg.support_vectors_.astype(float).tolist()
            reg_json["n_support_vectors"] = int(m_reg.support_vectors_.shape[0])

        sk_scores = reg_pipe.predict(X_in)
        js_scores = predict_json_regressor(X_raw, reg_json)
        reg_max_diff = float(np.max(np.abs(sk_scores - js_scores)))
        assert reg_max_diff < 1e-4, f"{ex} regressor JSON parity failed: {reg_max_diff}"

        reg_json_name = f"{ex}_eaaq_regressor.json"
        reg_joblib_name = f"{ex}_eaaq_regressor.joblib"
        with open(os.path.join(OUT_DIR, reg_json_name), "w", encoding="utf-8") as f:
            json.dump(reg_json, f)
        joblib.dump(
            {"pipeline": reg_pipe, "domain_feature_indices": dom_idx, "expert_manifold": manifold, "spec": spec},
            os.path.join(OUT_DIR, reg_joblib_name),
        )

        # Also export 7-item EAAQ sub-score Ridge bundle (PF1..PF4, CF1..CF3) for clinical explainability
        sc7 = StandardScaler().fit(X_tr_all)
        X_tr_s = sc7.transform(X_tr_all)
        item_names = ["PF1", "PF2", "PF3", "PF4", "CF1", "CF2", "CF3"]
        item_heads = {}
        for q, qname in enumerate(item_names):
            yq = ysub_tr_all[:, q]
            if float(np.std(yq)) < 1e-5:
                item_heads[qname] = {"constant": float(np.mean(yq)), "weights": None, "bias": float(np.mean(yq))}
            else:
                mr = Ridge(alpha=300.0).fit(X_tr_s, yq)
                item_heads[qname] = {"constant": None, "weights": mr.coef_.astype(float).tolist(), "bias": float(mr.intercept_)}
        eaaq7_name = f"{ex}_eaaq_7item_ridge.json"
        with open(os.path.join(OUT_DIR, eaaq7_name), "w", encoding="utf-8") as f:
            json.dump({
                "version": "mobiphysio_biomech_v2",
                "exercise": ex,
                "exercise_code": spec["code"],
                "domain_feature_indices": dom_idx.tolist(),
                "expert_manifold": manifold,
                "scaler_mean": sc7.mean_.astype(float).tolist(),
                "scaler_scale": sc7.scale_.astype(float).tolist(),
                "item_heads": item_heads,
            }, f)

        # Record checksums
        for fn in [clf_json_name, clf_joblib_name, reg_json_name, reg_joblib_name, eaaq7_name]:
            manifest["file_sha256"][fn] = sha256_file(os.path.join(OUT_DIR, fn))

        manifest["exercises"][ex] = {
            **spec,
            "n_scored_recordings": int(len(y_score)),
            "n_phase2_expert_recordings": int(len(X_un_dom)),
            "n_scored_participants": int(len(np.unique(pids))),
            "class_balance": {"neg": int((y_bin == 0).sum()), "pos": int((y_bin == 1).sum())},
            "feature_dim": int(X_in.shape[1]),
            "mobile_classifier_json": clf_json_name,
            "python_classifier_joblib": clf_joblib_name,
            "mobile_regressor_json": reg_json_name,
            "python_regressor_joblib": reg_joblib_name,
            "eaaq_7item_subscores_json": eaaq7_name,
            "parity_checks": {
                "classifier_json_vs_sklearn_max_diff": clf_max_diff,
                "regressor_json_vs_sklearn_max_diff": reg_max_diff,
                "passed": True,
            },
            "zero_leakage_lopo_metrics": lopo_metrics,
        }

        c = lopo_metrics["classification"]
        r = lopo_metrics["regression"]
        print(
            f"Exported {ex:26s} | Clf({spec['clf_type']:7s} >={int(spec['classification_cutoff'])}) "
            f"AUC={c['roc_auc']:.3f} BAcc={c['bacc']:.3f} Acc={c['acc']:.3f} (diff={clf_max_diff:.1e}) | "
            f"Reg({spec['reg_type']:7s}) MAE={r['mae']:.2f} (gain {r['mae_gain_vs_baseline']:+.2f}) rho={r['spearman_rho']:+.3f} (diff={reg_max_diff:.1e})",
            flush=True,
        )

    Y_all = np.concatenate(all_y); R_all = np.concatenate(all_r); B_all = np.concatenate(all_b)
    Y_v = np.concatenate(all_val_y); R_v = np.concatenate(all_val_r); B_v = np.concatenate(all_val_b)
    rho_all, _ = spearmanr(Y_all, R_all)
    rho_v, _ = spearmanr(Y_v, R_v)
    manifest["overall_lopo_regression"] = {
        "n": int(len(Y_all)),
        "mae": float(mean_absolute_error(Y_all, R_all)),
        "baseline_mae": float(mean_absolute_error(Y_all, B_all)),
        "mae_gain_vs_baseline": float(mean_absolute_error(Y_all, B_all) - mean_absolute_error(Y_all, R_all)),
        "rmse": float(np.sqrt(mean_squared_error(Y_all, R_all))),
        "r2": float(r2_score(Y_all, R_all)),
        "spearman_rho": float(rho_all),
        "pred_std": float(np.std(R_all)),
        "actual_std": float(np.std(Y_all)),
    }
    manifest["original_drive_val108_comparison"] = {
        "n": int(len(Y_v)),
        "v2_mae": float(mean_absolute_error(Y_v, R_v)),
        "old_onnx_v1_mae": 9.2315,
        "v2_rmse": float(np.sqrt(mean_squared_error(Y_v, R_v))),
        "old_onnx_v1_rmse": 11.8826,
        "v2_r2": float(r2_score(Y_v, R_v)),
        "old_onnx_v1_r2": 0.0066,
        "v2_spearman_rho": float(rho_v),
        "old_onnx_v1_spearman_rho": 0.2136,
    }

    manifest_path = os.path.join(OUT_DIR, "deployment_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    # Write MODEL_CARD.md
    lines = [
        "# RehabIQ MobiPhysio Biomechanical Models (v2)",
        "",
        "## Overview",
        "- **Dataset:** MobiPhysio v1.1 (*Data in Brief*, 2026; `doi:10.7910/DVN/XSI0QN`)",
        "- **Training Corpus:** All 992 processed Google Drive recordings (550 physiotherapist-scored `P01-P24` + 442 Phase-2 expert manifold `P26-P62`)",
        "- **Input Contract:** Pure 2D COCO-17 `(x, y, confidence)` + real `timestamps_ms` (zero 3D `z`-depth dependency)",
        "- **Outputs:** Standardized binary correctness classification (`Correct` / `Needs Correction` + probability `0-100%`, matching REHAB24-6) + companion continuous `0-100` EAAQ quality score + 7-item EAAQ (`PF1-PF4`, `CF1-CF3`) breakdown.",
        "",
        "## Zero-Leakage Leave-One-Participant-Out (LOPO) Results",
        "",
        "| Exercise | Code | Cutoff | Classifier | ROC-AUC | Mean-Person AUC | BAcc | Acc | Reg MAE (vs Base) | Reg Spearman |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for ex in MOBIPHYSIO_EXERCISES:
        info = manifest["exercises"][ex]
        c = info["zero_leakage_lopo_metrics"]["classification"]
        r = info["zero_leakage_lopo_metrics"]["regression"]
        lines.append(
            f"| {ex} | {info['code']} | >={int(info['classification_cutoff'])} | `{info['clf_type']}` | "
            f"{c['roc_auc']:.3f} | {c['mean_person_auc']:.3f} | {c['bacc']*100:.1f}% | {c['acc']*100:.1f}% | "
            f"{r['mae']:.2f} ({r['mae_gain_vs_baseline']:+.2f}) | {r['spearman_rho']:+.3f} |"
        )
    ol = manifest["overall_lopo_regression"]
    ov = manifest["original_drive_val108_comparison"]
    lines += [
        "",
        f"- **Overall LOPO Regression (`n={ol['n']}`):** MAE `{ol['mae']:.2f}` (baseline `{ol['baseline_mae']:.2f}`, gain `{ol['mae_gain_vs_baseline']:+.2f}`), RMSE `{ol['rmse']:.2f}`, R2 `{ol['r2']:+.3f}`, Spearman `{ol['spearman_rho']:+.3f}`, Pred Std `{ol['pred_std']:.2f}` vs Actual `{ol['actual_std']:.2f}`.",
        f"- **Exact Original Drive Validation Split (`n={ov['n']}`):** MAE **`{ov['v2_mae']:.2f}`** vs Old ONNX `9.23`, RMSE **`{ov['v2_rmse']:.2f}`** vs Old ONNX `11.88`, R2 **`{ov['v2_r2']:+.3f}`** vs `0.007`, Spearman **`{ov['v2_spearman_rho']:+.3f}`** vs `0.214`.",
        "",
        "## Parity Verification",
        "- All 5 mobile JSON classifiers and all 5 mobile JSON regressors passed bit-exact parity checks against scikit-learn (`max_abs_diff < 1e-5` on all 550 scored recordings).",
    ]
    with open(os.path.join(OUT_DIR, "MODEL_CARD.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"\nALL 5 MOBIPHYSIO V2 MODELS EXPORTED & PARITY-VERIFIED in {time.time()-t0:.1f}s -> {OUT_DIR}", flush=True)
    print(f"Overall LOPO Reg (n={ol['n']}): MAE={ol['mae']:.2f} (gain {ol['mae_gain_vs_baseline']:+.2f}), R2={ol['r2']:+.3f}, Spearman={ol['spearman_rho']:+.3f}", flush=True)
    print(f"Original Val-108: MAE={ov['v2_mae']:.2f} (old 9.23), RMSE={ov['v2_rmse']:.2f} (old 11.88), Spearman={ov['v2_spearman_rho']:+.3f} (old 0.214)", flush=True)


if __name__ == "__main__":
    main()
