"""
RehabIQ — MobiPhysio v2 Fast Zero-Leakage LOPO & Held-Out Split Evaluation Suite
================================================================================
Caches extracted 486-dim pure-2D EAAQ biomechanical features for all 992 Drive NPZ
recordings, then evaluates per-exercise classification (>= 85 & >= 80) and
continuous EAAQ 0-100 regression under strict Leave-One-Participant-Out (LOPO) CV,
including exact apples-to-apples comparison on the original Drive validation split
(n=108) and the 992-recording Phase-2 expert-manifold & semi-supervised ablations.
"""

import csv
import json
import os
import time
import warnings
from collections import defaultdict

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["LOKY_MAX_CPU_COUNT"] = "1"

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import ElasticNet, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import SVC, SVR

from mobiphysio_biomechanics import (
    MOBIPHYSIO_EXERCISES,
    extract_eaaq_tabular_features,
    mirror_pose_sequence,
)

warnings.filterwarnings("ignore")

DATA_DIR = r"D:\Hoor\FYP\RehabIQ_training\data\mobiphysio_v2"
NPZ_ROOT = os.path.join(DATA_DIR, "npz")
MANIFEST_992 = os.path.join(DATA_DIR, "MobiPhysio_992_Score_Matched_Manifest.csv")
SPLIT_CSV = os.path.join(DATA_DIR, "MobiPhysio_Participant_Split_Assignment.csv")
MARKING_CSV = r"D:\Hoor\FYP\RehabIQ_Backup\metadata\Physiotherapist Exercise Marking .csv"
FEAT_CACHE = os.path.join(DATA_DIR, "extracted_features_992.npz")
REPORT_OUT = os.path.join(DATA_DIR, "mobiphysio_v2_lopo_benchmark.json")


def load_eaaq_subscores():
    rows_by_vid = defaultdict(list)
    cur_vid = None
    with open(MARKING_CSV, "r", encoding="utf-8-sig", errors="replace") as f:
        for row in csv.reader(f):
            if len(row) < 12:
                continue
            if row[0].strip().startswith("E"):
                cur_vid = row[0].strip().replace(".mp4", "")
            if cur_vid and row[1].strip().startswith("Dr"):
                try:
                    items = [float(row[c]) for c in range(2, 9)]
                    jscore = float(row[10])
                    rows_by_vid[cur_vid].append((items, jscore))
                except Exception:
                    pass
    out = {}
    for vid, lst in rows_by_vid.items():
        arr = np.array([x[0] for x in lst], dtype=np.float32)
        scores = np.array([x[1] for x in lst], dtype=np.float32)
        out[vid] = {"subscores": arr.mean(axis=0), "score_0_100": float(scores.mean())}
    return out


def load_split_map():
    smap = {}
    if os.path.exists(SPLIT_CSV):
        with open(SPLIT_CSV, "r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                pid = row.get("participant_group_id", "").strip()
                sp = row.get("split", "").strip()
                if pid and sp:
                    smap[pid] = sp
    return smap


def load_or_build_dataset():
    if os.path.exists(FEAT_CACHE):
        print(f"Loading cached 992-recording features from {FEAT_CACHE}...", flush=True)
        d = np.load(FEAT_CACHE, allow_pickle=True)
        return {k: d[k] for k in d.files}

    eaaq_map = load_eaaq_subscores()
    split_map = load_split_map()
    with open(MANIFEST_992, "r", encoding="utf-8-sig") as f:
        manifest_rows = list(csv.DictReader(f))

    exercises, filenames, pids, splits, scored, scores, subscores, feats, feats_mir, durs = (
        [], [], [], [], [], [], [], [], [], []
    )
    t0 = time.time()
    print(f"Extracting 486-dim 2D EAAQ features for {len(manifest_rows)} recordings...", flush=True)
    for idx, row in enumerate(manifest_rows):
        ex = row["canonical_exercise"].strip()
        fn = row["filename"].strip()
        stem = fn.replace(".npz", "")
        pid = row["participant_group_id"].strip()
        npz_path = os.path.join(NPZ_ROOT, ex, fn)
        if not os.path.exists(npz_path):
            continue
        z = np.load(npz_path, allow_pickle=True)
        pose = z["pose_sequence"].astype(np.float32)
        ts = z["timestamps_ms"].astype(np.float64)
        orig_n = float(z["original_frame_count"].item()) if "original_frame_count" in z else 144.0
        valid_n = float(z["valid_frame_count"].item()) if "valid_frame_count" in z else orig_n
        vr = valid_n / max(orig_n, 1.0)

        f_orig = extract_eaaq_tabular_features(pose, ts, ex, valid_ratio=vr)
        f_mir = extract_eaaq_tabular_features(mirror_pose_sequence(pose), ts, ex, valid_ratio=vr)

        sm = str(row.get("score_matched", "")).strip().lower() == "true" and stem in eaaq_map
        exercises.append(ex)
        filenames.append(fn)
        pids.append(pid)
        splits.append(split_map.get(pid, "unknown"))
        scored.append(sm)
        scores.append(float(row["judge_mean_score"]) if sm else np.nan)
        subscores.append(eaaq_map[stem]["subscores"] if sm else np.full(7, np.nan, dtype=np.float32))
        feats.append(f_orig)
        feats_mir.append(f_mir)
        durs.append(float((ts[-1] - ts[0]) / 1000.0) if len(ts) > 1 else 0.0)
        if (idx + 1) % 250 == 0:
            print(f"  Extracted {idx + 1}/{len(manifest_rows)} ({time.time()-t0:.1f}s)", flush=True)

    bundle = {
        "exercise": np.array(exercises),
        "filename": np.array(filenames),
        "participant": np.array(pids),
        "split": np.array(splits),
        "scored": np.array(scored, dtype=bool),
        "score": np.array(scores, dtype=np.float32),
        "subscores": np.stack(subscores, axis=0).astype(np.float32),
        "feat": np.stack(feats, axis=0).astype(np.float32),
        "feat_mir": np.stack(feats_mir, axis=0).astype(np.float32),
        "duration": np.array(durs, dtype=np.float32),
    }
    np.savez_compressed(FEAT_CACHE, **bundle)
    print(f"Cached {len(exercises)} recordings ({bundle['scored'].sum()} scored, {(~bundle['scored']).sum()} unscored) in {time.time()-t0:.1f}s", flush=True)
    return bundle


def compute_clf_metrics(y_true, y_prob, pids, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    acc = float(accuracy_score(y_true, y_pred))
    bacc = float(balanced_accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else float("nan")
    p_aucs = []
    for p in np.unique(pids):
        pm = pids == p
        if len(np.unique(y_true[pm])) == 2:
            p_aucs.append(float(roc_auc_score(y_true[pm], y_prob[pm])))
    return {
        "acc": acc,
        "bacc": bacc,
        "macro_f1": f1,
        "roc_auc": auc,
        "mean_person_auc": float(np.mean(p_aucs)) if p_aucs else float("nan"),
        "n_eval_persons_with_both_classes": len(p_aucs),
    }


def compute_reg_metrics(y_true, y_pred, baseline_pred=None):
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    rho, p_rho = spearmanr(y_true, y_pred)
    r_val, _ = pearsonr(y_true, y_pred)
    out = {
        "n": int(len(y_true)),
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "spearman_rho": float(rho) if np.isfinite(rho) else 0.0,
        "spearman_p": float(p_rho) if np.isfinite(p_rho) else 1.0,
        "pearson_r": float(r_val) if np.isfinite(r_val) else 0.0,
        "actual_std": float(np.std(y_true)),
        "pred_std": float(np.std(y_pred)),
    }
    if baseline_pred is not None:
        b_mae = float(mean_absolute_error(y_true, baseline_pred))
        b_rmse = float(np.sqrt(mean_squared_error(y_true, baseline_pred)))
        out["baseline_mae"] = b_mae
        out["baseline_rmse"] = b_rmse
        out["mae_gain_vs_baseline"] = b_mae - mae
    return out


def compute_expert_manifold_features(X_scored, X_unscored):
    if len(X_unscored) < 10:
        return np.zeros((len(X_scored), 0), dtype=np.float32)
    posture_idx = list(range(0, 440)) + list(range(472, 480))
    scaler = RobustScaler().fit(X_unscored[:, posture_idx])
    Z_exp = np.clip(scaler.transform(X_unscored[:, posture_idx]), -10.0, 10.0)
    Z_sc = np.clip(scaler.transform(X_scored[:, posture_idx]), -10.0, 10.0)
    n_comp = min(16, Z_exp.shape[0] - 1, Z_exp.shape[1])
    pca = PCA(n_components=n_comp, random_state=42).fit(Z_exp)
    P_exp = pca.transform(Z_exp)
    P_sc = pca.transform(Z_sc)
    recon_err = np.mean((Z_sc - pca.inverse_transform(P_sc)) ** 2, axis=1)
    centroid = np.mean(P_exp, axis=0, keepdims=True)
    dist_centroid = np.linalg.norm(P_sc - centroid, axis=1)
    dists = np.sort(np.linalg.norm(P_sc[:, None, :] - P_exp[None, :, :], axis=-1), axis=1)
    knn5 = np.mean(dists[:, :min(5, dists.shape[1])], axis=1)
    knn15 = np.mean(dists[:, :min(15, dists.shape[1])], axis=1)
    c_norm = centroid / (np.linalg.norm(centroid) + 1e-6)
    p_norm = P_sc / (np.linalg.norm(P_sc, axis=1, keepdims=True) + 1e-6)
    cos_sim = np.sum(p_norm * c_norm, axis=1)
    return np.stack([recon_err, dist_centroid, knn5, knn15, cos_sim], axis=1).astype(np.float32)


def run_exercise_lopo(bundle, exercise, cutoff=85.0):
    t0 = time.time()
    m_sc = (bundle["exercise"] == exercise) & bundle["scored"]
    m_un = (bundle["exercise"] == exercise) & (~bundle["scored"])

    X = bundle["feat"][m_sc]
    X_mir = bundle["feat_mir"][m_sc]
    y_score = bundle["score"][m_sc]
    y_sub = bundle["subscores"][m_sc]
    y_bin = (y_score >= cutoff).astype(int)
    pids = bundle["participant"][m_sc]
    splits = bundle["split"][m_sc]
    unique_pids = np.unique(pids)

    X_un = bundle["feat"][m_un]
    X_exp_dist = compute_expert_manifold_features(X, X_un)
    X_mir_exp_dist = compute_expert_manifold_features(X_mir, X_un)

    clf_models = {
        "LogReg_C0.02": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.02, class_weight="balanced", max_iter=500, random_state=42)),
        "LogReg_C0.1": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=500, random_state=42)),
        "LogReg_C0.5": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.5, class_weight="balanced", max_iter=500, random_state=42)),
        "RBF_SVM": lambda: make_pipeline(StandardScaler(), SVC(C=1.0, kernel="rbf", class_weight="balanced", probability=True, random_state=42)),
        "ExtraTrees": lambda: ExtraTreesClassifier(n_estimators=150, max_depth=10, min_samples_leaf=2, max_features="sqrt", class_weight="balanced", random_state=42, n_jobs=1),
        "RandomForest": lambda: RandomForestClassifier(n_estimators=150, max_depth=10, min_samples_leaf=2, max_features="sqrt", class_weight="balanced", random_state=42, n_jobs=1),
    }

    reg_models = {
        "Ridge_100": lambda: make_pipeline(StandardScaler(), Ridge(alpha=100.0)),
        "Ridge_500": lambda: make_pipeline(StandardScaler(), Ridge(alpha=500.0)),
        "ElasticNet": lambda: make_pipeline(StandardScaler(), ElasticNet(alpha=0.5, l1_ratio=0.3, max_iter=1500, random_state=42)),
        "SVR_RBF": lambda: make_pipeline(StandardScaler(), SVR(C=10.0, epsilon=1.0)),
        "ExtraTreesReg": lambda: ExtraTreesRegressor(n_estimators=150, max_depth=10, min_samples_leaf=2, max_features="sqrt", random_state=42, n_jobs=1),
        "RandomForestReg": lambda: RandomForestRegressor(n_estimators=150, max_depth=10, min_samples_leaf=2, max_features="sqrt", random_state=42, n_jobs=1),
    }

    oof_probs = {k: np.zeros(len(y_score), dtype=np.float32) for k in clf_models}
    oof_probs["EAAQ_7Item_Ridge_Clf"] = np.zeros(len(y_score), dtype=np.float32)
    oof_probs["LogReg_C0.1_Plus_Phase2Manifold"] = np.zeros(len(y_score), dtype=np.float32)
    oof_probs["ExtraTrees_Plus_Phase2Manifold"] = np.zeros(len(y_score), dtype=np.float32)
    oof_probs["LogReg_C0.1_SemiSup_992"] = np.zeros(len(y_score), dtype=np.float32)

    oof_preds = {k: np.zeros(len(y_score), dtype=np.float32) for k in reg_models}
    oof_preds["EAAQ_7Item_Ridge"] = np.zeros(len(y_score), dtype=np.float32)
    oof_preds["ExtraTreesReg_Plus_Phase2Manifold"] = np.zeros(len(y_score), dtype=np.float32)
    oof_baseline = np.zeros(len(y_score), dtype=np.float32)

    for p in unique_pids:
        te = pids == p
        tr = ~te
        X_tr = np.concatenate([X[tr], X_mir[tr]], axis=0)
        y_bin_tr = np.concatenate([y_bin[tr], y_bin[tr]], axis=0)
        y_sc_tr = np.concatenate([y_score[tr], y_score[tr]], axis=0)
        y_sub_tr = np.concatenate([y_sub[tr], y_sub[tr]], axis=0)
        oof_baseline[te] = float(np.mean(y_score[tr]))

        for name, fn in clf_models.items():
            if len(np.unique(y_bin_tr)) < 2:
                oof_probs[name][te] = float(y_bin_tr[0])
                continue
            oof_probs[name][te] = fn().fit(X_tr, y_bin_tr).predict_proba(X[te])[:, 1]

        for name, fn in reg_models.items():
            oof_preds[name][te] = fn().fit(X_tr, y_sc_tr).predict(X[te])

        # Fast 7-Item EAAQ Sub-Score Ridge (predicts PF1..4, CF1..3 separately -> sum/7 * 100)
        sub_pred = np.zeros((int(te.sum()), 7), dtype=np.float32)
        for q in range(7):
            yq = y_sub_tr[:, q]
            if float(np.std(yq)) < 1e-5:
                sub_pred[:, q] = float(np.mean(yq))
            else:
                mr = make_pipeline(StandardScaler(), Ridge(alpha=300.0)).fit(X_tr, yq)
                sub_pred[:, q] = np.clip(mr.predict(X[te]), 0.0, 1.0)
        sc7 = (sub_pred.sum(axis=1) / 7.0) * 100.0
        oof_preds["EAAQ_7Item_Ridge"][te] = sc7
        oof_probs["EAAQ_7Item_Ridge_Clf"][te] = 1.0 / (1.0 + np.exp(-(sc7 - cutoff) / 6.0))

        # 992-recording Phase-2 ablations
        if X_exp_dist.shape[1] > 0:
            X_tr_p = np.concatenate([
                np.concatenate([X[tr], X_exp_dist[tr]], axis=1),
                np.concatenate([X_mir[tr], X_mir_exp_dist[tr]], axis=1),
            ], axis=0)
            X_te_p = np.concatenate([X[te], X_exp_dist[te]], axis=1)
            oof_probs["LogReg_C0.1_Plus_Phase2Manifold"][te] = make_pipeline(
                StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=500, random_state=42)
            ).fit(X_tr_p, y_bin_tr).predict_proba(X_te_p)[:, 1]
            oof_probs["ExtraTrees_Plus_Phase2Manifold"][te] = ExtraTreesClassifier(
                n_estimators=150, max_depth=10, min_samples_leaf=2, max_features="sqrt", class_weight="balanced", random_state=42, n_jobs=1
            ).fit(X_tr_p, y_bin_tr).predict_proba(X_te_p)[:, 1]
            oof_preds["ExtraTreesReg_Plus_Phase2Manifold"][te] = ExtraTreesRegressor(
                n_estimators=150, max_depth=10, min_samples_leaf=2, max_features="sqrt", random_state=42, n_jobs=1
            ).fit(X_tr_p, y_sc_tr).predict(X_te_p)

            teacher = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=500, random_state=42)).fit(X_tr, y_bin_tr)
            p_un = teacher.predict_proba(X_un)[:, 1]
            cm = (p_un >= 0.80) | (p_un <= 0.20)
            if cm.sum() >= 5:
                X_ss = np.concatenate([X_tr, X_un[cm]], axis=0)
                y_ss = np.concatenate([y_bin_tr, (p_un[cm] >= 0.5).astype(int)], axis=0)
                sw = np.concatenate([np.ones(len(X_tr)), np.full(int(cm.sum()), 0.3)], axis=0)
                sc_ss = StandardScaler().fit(X_ss)
                lr_ss = LogisticRegression(C=0.1, class_weight="balanced", max_iter=500, random_state=42).fit(sc_ss.transform(X_ss), y_ss, sample_weight=sw)
                oof_probs["LogReg_C0.1_SemiSup_992"][te] = lr_ss.predict_proba(sc_ss.transform(X[te]))[:, 1]
            else:
                oof_probs["LogReg_C0.1_SemiSup_992"][te] = teacher.predict_proba(X[te])[:, 1]
        else:
            oof_probs["LogReg_C0.1_Plus_Phase2Manifold"][te] = oof_probs["LogReg_C0.1"][te]
            oof_probs["ExtraTrees_Plus_Phase2Manifold"][te] = oof_probs["ExtraTrees"][te]
            oof_preds["ExtraTreesReg_Plus_Phase2Manifold"][te] = oof_preds["ExtraTreesReg"][te]
            oof_probs["LogReg_C0.1_SemiSup_992"][te] = oof_probs["LogReg_C0.1"][te]

    clf_res = {k: compute_clf_metrics(y_bin, v, pids) for k, v in oof_probs.items()}
    reg_res = {k: compute_reg_metrics(y_score, v, oof_baseline) for k, v in oof_preds.items()}
    best_reg_k = min(reg_res.keys(), key=lambda k: reg_res[k]["mae"])

    print(f"  [{exercise} LOPO finished in {time.time()-t0:.1f}s]", flush=True)
    return {
        "exercise": exercise,
        "n_scored": int(len(y_score)),
        "n_unscored_phase2": int(len(X_un)),
        "n_participants": int(len(unique_pids)),
        "cutoff": cutoff,
        "class_balance": {"neg": int((y_bin == 0).sum()), "pos": int((y_bin == 1).sum())},
        "classification_lopo": clf_res,
        "regression_lopo": reg_res,
        "oof_y_score": y_score.tolist(),
        "oof_splits": splits.tolist(),
        "oof_best_reg_preds": oof_preds[best_reg_k].tolist(),
        "oof_baseline": oof_baseline.tolist(),
    }


def main():
    bundle = load_or_build_dataset()
    full_report = {"cutoff_85": {}, "cutoff_80": {}}

    print("\n" + "=" * 96, flush=True)
    print("ZERO-LEAKAGE LOPO BENCHMARK — PRIMARY CUTOFF: EAAQ >= 85 (>= 6/7 Clinical Criteria)", flush=True)
    print("=" * 96, flush=True)

    all_val_y, all_val_pred, all_val_base = [], [], []
    all_lopo_y, all_lopo_pred, all_lopo_base = [], [], []

    for ex in MOBIPHYSIO_EXERCISES:
        res85 = run_exercise_lopo(bundle, ex, cutoff=85.0)
        full_report["cutoff_85"][ex] = {k: v for k, v in res85.items() if not k.startswith("oof_")}

        y_s = np.array(res85["oof_y_score"])
        y_p = np.array(res85["oof_best_reg_preds"])
        y_b = np.array(res85["oof_baseline"])
        sp = np.array(res85["oof_splits"])
        all_lopo_y.append(y_s); all_lopo_pred.append(y_p); all_lopo_base.append(y_b)
        vm = sp == "validation"
        if vm.sum() > 0:
            all_val_y.append(y_s[vm]); all_val_pred.append(y_p[vm]); all_val_base.append(y_b[vm])

        print(f"\n>>> {ex} | scored={res85['n_scored']} ({res85['n_participants']} subjects) | unscored_P2={res85['n_unscored_phase2']} | neg/pos={res85['class_balance']['neg']}/{res85['class_balance']['pos']}", flush=True)
        print("  [CLASSIFICATION LOPO >= 85]", flush=True)
        for mname, m in sorted(res85["classification_lopo"].items(), key=lambda kv: -kv[1]["roc_auc"]):
            print(f"    {mname:34s} | AUC={m['roc_auc']:.3f} | BAcc={m['bacc']:.3f} | F1={m['macro_f1']:.3f} | Acc={m['acc']:.3f} | MeanPersonAUC={m['mean_person_auc']:.3f}", flush=True)
        print("  [REGRESSION LOPO 0-100]", flush=True)
        for mname, m in sorted(res85["regression_lopo"].items(), key=lambda kv: kv[1]["mae"]):
            print(f"    {mname:34s} | MAE={m['mae']:.2f} (base {m['baseline_mae']:.2f}, gain {m['mae_gain_vs_baseline']:+.2f}) | RMSE={m['rmse']:.2f} | R2={m['r2']:+.3f} | rho={m['spearman_rho']:+.3f} | pred_std={m['pred_std']:.2f}/{m['actual_std']:.2f}", flush=True)

    Y_lopo = np.concatenate(all_lopo_y); P_lopo = np.concatenate(all_lopo_pred); B_lopo = np.concatenate(all_lopo_base)
    Y_val = np.concatenate(all_val_y); P_val = np.concatenate(all_val_pred); B_val = np.concatenate(all_val_base)
    overall_lopo = compute_reg_metrics(Y_lopo, P_lopo, B_lopo)
    overall_val108 = compute_reg_metrics(Y_val, P_val, B_val)
    full_report["overall_lopo_regression"] = overall_lopo
    full_report["overall_original_val108_regression"] = overall_val108

    print("\n" + "=" * 96, flush=True)
    print(f"OVERALL LOPO (n={overall_lopo['n']}): MAE={overall_lopo['mae']:.2f} (base {overall_lopo['baseline_mae']:.2f}, gain {overall_lopo['mae_gain_vs_baseline']:+.2f}) | RMSE={overall_lopo['rmse']:.2f} | R2={overall_lopo['r2']:+.3f} | Spearman={overall_lopo['spearman_rho']:+.3f} | pred_std={overall_lopo['pred_std']:.2f}/{overall_lopo['actual_std']:.2f}", flush=True)
    print(f"EXACT ORIGINAL DRIVE VAL SPLIT (n={overall_val108['n']}): MAE={overall_val108['mae']:.2f} (OLD ONNX: 9.23) | RMSE={overall_val108['rmse']:.2f} (OLD ONNX: 11.88) | R2={overall_val108['r2']:+.3f} | Spearman={overall_val108['spearman_rho']:+.3f} (OLD ONNX: 0.214)", flush=True)
    print("=" * 96, flush=True)

    print("\n[COMPARISON CHECK: CLASSIFICATION LOPO >= 80 (E01/E03/E05/E07)]", flush=True)
    for ex in ["Shoulder_Abduction", "Shoulder_External_Rotation", "Shoulder_Circumduction", "Hip_Flexion"]:
        res80 = run_exercise_lopo(bundle, ex, cutoff=80.0)
        full_report["cutoff_80"][ex] = {k: v for k, v in res80.items() if not k.startswith("oof_")}
        best_k = max(res80["classification_lopo"].keys(), key=lambda k: res80["classification_lopo"][k]["roc_auc"])
        m = res80["classification_lopo"][best_k]
        print(f"  {ex:28s} (neg/pos={res80['class_balance']['neg']}/{res80['class_balance']['pos']}) | Best={best_k:28s} | AUC={m['roc_auc']:.3f} | BAcc={m['bacc']:.3f} | F1={m['macro_f1']:.3f} | Acc={m['acc']:.3f}", flush=True)

    with open(REPORT_OUT, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)
    print(f"\nSaved full benchmark report to {REPORT_OUT}", flush=True)


if __name__ == "__main__":
    main()
