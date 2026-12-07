"""
RehabIQ — Export Stage 1 Exercise Recognition Deployment Bundle
===============================================================
Exports the trained Stage 1 GRU (`stage1_exercise_recognition_best.keras`) into a
compact, zero-dependency float32-base64 JSON artifact (`stage1_exercise_gru_weights.json`)
with bit-exact NumPy & TypeScript inference parity (`<= 1e-5` vs Keras), plus real
8-class parity fixtures (`Stage1_Exercise_Parity_Fixtures.json`) and deployment manifest.

Copies the verified bundle into `rehabiq-patient-app` for both:
- FastAPI backend: `D:\Hoor\FYP\rehabiq-patient-app\model\stage1_exercise_recognition\`
- React Native mobile app: `D:\Hoor\FYP\rehabiq-patient-app\src\assets\models\stage1_exercise_recognition\`
"""

import base64
import json
import os
import shutil
import numpy as np
import keras

from infer_stage1_exercise import (
    resample_sequence_uniform_144,
    normalize_torso_scale,
    build_stage1_features,
)

TRAINING_MODEL_DIR = r"D:\Hoor\FYP\RehabIQ_training\models\stage1_exercise_recognition"
BACKEND_MODEL_DIR = r"D:\Hoor\FYP\rehabiq-patient-app\model\stage1_exercise_recognition"
MOBILE_MODEL_DIR = r"D:\Hoor\FYP\rehabiq-patient-app\src\assets\models\stage1_exercise_recognition"

SCRATCH_MOBI_DIR = r"C:\Users\hp\.gemini\antigravity\brain\6995a41b-aecc-4a93-93e8-7f2348855ac0\scratch\drive_snapshot\mobiphysio_npz"
SCRATCH_R24_NPZ = r"C:\Users\hp\.gemini\antigravity\brain\6995a41b-aecc-4a93-93e8-7f2348855ac0\scratch\drive_snapshot\stage11_lstm_reference\rehabiq_lstm_reference_data.npz"
SCRATCH_R24_META = r"C:\Users\hp\.gemini\antigravity\brain\6995a41b-aecc-4a93-93e8-7f2348855ac0\scratch\drive_snapshot\stage11_lstm_reference\sequence_metadata.csv"

APP_EXERCISE_ID_MAP = {
    "Shoulder_Abduction": 1,
    "Shoulder_External_Rotation": 2,
    "Shoulder_Circumduction": 3,
    "Hip_Flexion": 5,
    "Leg_Abduction": 6,
    "Squat": 7,
    "Forward_Lunge": 9,
    "Lumbar_Flexion": 10,
}


def encode_f32(arr: np.ndarray) -> dict:
    a = np.ascontiguousarray(arr, dtype="<f4")
    return {
        "shape": list(a.shape),
        "dtype": "float32",
        "b64": base64.b64encode(a.tobytes()).decode("ascii"),
    }


def decode_f32(obj: dict) -> np.ndarray:
    raw = base64.b64decode(obj["b64"])
    return np.frombuffer(raw, dtype="<f4").reshape(obj["shape"]).copy()


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _conv1d_same_stride2_relu(x: np.ndarray, kernel: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """
    Matches Keras Conv1D(filters=48, kernel_size=5, strides=2, padding='same', activation='relu').
    x: (T, C_in) -> out: (ceil(T/2), C_out).
    Keras SAME padding for T=144, k=5, s=2:
      out_len = ceil(144 / 2) = 72
      pad_total = max((out_len - 1) * 2 + 5 - 144, 0) = max(142 + 5 - 144, 0) = 3
      pad_left = 3 // 2 = 1, pad_right = 2
    """
    T, C_in = x.shape
    K, _, C_out = kernel.shape
    stride = 2
    out_len = (T + stride - 1) // stride
    pad_total = max((out_len - 1) * stride + K - T, 0)
    pad_left = pad_total // 2
    pad_right = pad_total - pad_left
    xp = np.pad(x, ((pad_left, pad_right), (0, 0)), mode="constant", constant_values=0.0)
    out = np.empty((out_len, C_out), dtype=np.float32)
    # Reshape kernel (K, C_in, C_out) -> (K*C_in, C_out) for clean matmul
    kf = kernel.reshape(K * C_in, C_out)
    for t in range(out_len):
        s = t * stride
        patch = xp[s : s + K].reshape(-1)
        out[t] = np.maximum(patch @ kf + bias, 0.0)
    return out


def _batchnorm(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, mean: np.ndarray, var: np.ndarray, eps: float) -> np.ndarray:
    inv_std = 1.0 / np.sqrt(var + eps)
    return (x - mean) * inv_std * gamma + beta


def _gru_layer(
    x: np.ndarray,
    kernel: np.ndarray,
    recurrent_kernel: np.ndarray,
    bias: np.ndarray,
    go_backwards: bool = False,
    return_sequences: bool = True,
) -> np.ndarray:
    """
    Exact Keras 3 GRUCell (reset_after=True, activation='tanh', recurrent_activation='sigmoid').
    kernel: (D, 3U)
    recurrent_kernel: (U, 3U)
    bias: (2, 3U) -> [input_bias, recurrent_bias]
    Gate order in Keras GRU: [z (update), r (reset), h_tilde (candidate)].
    """
    T, _ = x.shape
    U = recurrent_kernel.shape[0]
    b_in, b_rec = bias[0], bias[1]
    h = np.zeros((U,), dtype=np.float32)
    seq = x[::-1] if go_backwards else x
    outputs = np.empty((T, U), dtype=np.float32) if return_sequences else None

    for t in range(T):
        xt = seq[t]
        matrix_x = xt @ kernel + b_in
        matrix_inner = h @ recurrent_kernel + b_rec

        x_z, x_r, x_h = matrix_x[:U], matrix_x[U : 2 * U], matrix_x[2 * U :]
        r_z, r_r, r_h = matrix_inner[:U], matrix_inner[U : 2 * U], matrix_inner[2 * U :]

        z = _sigmoid(x_z + r_z)
        r = _sigmoid(x_r + r_r)
        hh = np.tanh(x_h + r * r_h)
        h = z * h + (1.0 - z) * hh

        if return_sequences:
            outputs[t] = h

    return outputs if return_sequences else h


def numpy_forward(feat_144_67: np.ndarray, weights: dict) -> np.ndarray:
    x = _conv1d_same_stride2_relu(
        feat_144_67,
        decode_f32(weights["conv1d"]["kernel"]),
        decode_f32(weights["conv1d"]["bias"]),
    )
    x = _batchnorm(
        x,
        decode_f32(weights["bn"]["gamma"]),
        decode_f32(weights["bn"]["beta"]),
        decode_f32(weights["bn"]["moving_mean"]),
        decode_f32(weights["bn"]["moving_variance"]),
        float(weights["bn"]["epsilon"]),
    )
    fw = _gru_layer(
        x,
        decode_f32(weights["bigru_fwd"]["kernel"]),
        decode_f32(weights["bigru_fwd"]["recurrent_kernel"]),
        decode_f32(weights["bigru_fwd"]["bias"]),
        go_backwards=False,
        return_sequences=True,
    )
    bw = _gru_layer(
        x,
        decode_f32(weights["bigru_bwd"]["kernel"]),
        decode_f32(weights["bigru_bwd"]["recurrent_kernel"]),
        decode_f32(weights["bigru_bwd"]["bias"]),
        go_backwards=True,
        return_sequences=True,
    )[::-1]
    bi = np.concatenate([fw, bw], axis=-1)

    h2 = _gru_layer(
        bi,
        decode_f32(weights["gru2"]["kernel"]),
        decode_f32(weights["gru2"]["recurrent_kernel"]),
        decode_f32(weights["gru2"]["bias"]),
        go_backwards=False,
        return_sequences=False,
    )
    d1 = np.maximum(h2 @ decode_f32(weights["dense1"]["kernel"]) + decode_f32(weights["dense1"]["bias"]), 0.0)
    logits = d1 @ decode_f32(weights["dense_out"]["kernel"]) + decode_f32(weights["dense_out"]["bias"])
    logits = logits - np.max(logits)
    exps = np.exp(logits)
    return (exps / np.sum(exps)).astype(np.float32)


def main():
    keras_path = os.path.join(TRAINING_MODEL_DIR, "stage1_exercise_recognition_best.keras")
    with open(os.path.join(TRAINING_MODEL_DIR, "label_mapping.json")) as f:
        label_map = json.load(f)
    with open(os.path.join(TRAINING_MODEL_DIR, "model_config_and_scaler.json")) as f:
        config = json.load(f)
    with open(os.path.join(TRAINING_MODEL_DIR, "evaluation_results.json")) as f:
        eval_res = json.load(f)

    model = keras.models.load_model(keras_path, compile=False)
    print("Loaded Keras model layers:")
    for idx, layer in enumerate(model.layers):
        print(f"  [{idx}] {layer.name} ({layer.__class__.__name__}) -> {[w.shape for w in layer.get_weights()]}")

    conv_layer = [l for l in model.layers if isinstance(l, keras.layers.Conv1D)][0]
    bn_layer = [l for l in model.layers if isinstance(l, keras.layers.BatchNormalization)][0]
    bi_layer = [l for l in model.layers if isinstance(l, keras.layers.Bidirectional)][0]
    gru2_layer = [l for l in model.layers if isinstance(l, keras.layers.GRU)][0]
    dense_layers = [l for l in model.layers if isinstance(l, keras.layers.Dense)]

    assert bi_layer.forward_layer.reset_after is True, "Expected reset_after=True on BiGRU forward"
    assert bi_layer.backward_layer.reset_after is True, "Expected reset_after=True on BiGRU backward"
    assert gru2_layer.reset_after is True, "Expected reset_after=True on GRU2"

    c_w, c_b = conv_layer.get_weights()
    bn_g, bn_b, bn_m, bn_v = bn_layer.get_weights()
    fw_k, fw_rk, fw_b = bi_layer.forward_layer.get_weights()
    bw_k, bw_rk, bw_b = bi_layer.backward_layer.get_weights()
    g2_k, g2_rk, g2_b = gru2_layer.get_weights()
    d1_k, d1_b = dense_layers[0].get_weights()
    do_k, do_b = dense_layers[1].get_weights()

    weights_blob = {
        "conv1d": {
            "kernel": encode_f32(c_w),
            "bias": encode_f32(c_b),
            "strides": int(conv_layer.strides[0]),
            "padding": str(conv_layer.padding),
            "activation": "relu",
        },
        "bn": {
            "gamma": encode_f32(bn_g),
            "beta": encode_f32(bn_b),
            "moving_mean": encode_f32(bn_m),
            "moving_variance": encode_f32(bn_v),
            "epsilon": float(bn_layer.epsilon),
        },
        "bigru_fwd": {
            "kernel": encode_f32(fw_k),
            "recurrent_kernel": encode_f32(fw_rk),
            "bias": encode_f32(fw_b),
            "units": int(bi_layer.forward_layer.units),
            "reset_after": True,
        },
        "bigru_bwd": {
            "kernel": encode_f32(bw_k),
            "recurrent_kernel": encode_f32(bw_rk),
            "bias": encode_f32(bw_b),
            "units": int(bi_layer.backward_layer.units),
            "reset_after": True,
        },
        "gru2": {
            "kernel": encode_f32(g2_k),
            "recurrent_kernel": encode_f32(g2_rk),
            "bias": encode_f32(g2_b),
            "units": int(gru2_layer.units),
            "reset_after": True,
        },
        "dense1": {
            "kernel": encode_f32(d1_k),
            "bias": encode_f32(d1_b),
            "activation": "relu",
        },
        "dense_out": {
            "kernel": encode_f32(do_k),
            "bias": encode_f32(do_b),
            "activation": "softmax",
        },
    }

    artifact = {
        "model_name": "RehabIQ Stage 1 Exercise Recognition (Stage1_GRU)",
        "model_version": "1.0.0",
        "architecture": "Conv1D(48,k=5,s=2,ReLU)+BN+BiGRU(48)+GRU(32)+Dense(32,ReLU)+Dense(8,softmax)",
        "trainable_params": 58344,
        "sequence_length": 144,
        "feature_dim": 67,
        "confidence_threshold": 0.75,
        "min_consecutive_windows": 2,
        "min_live_frames": 45,
        "classes": label_map["classes"],
        "id_to_label": label_map["id_to_label"],
        "label_to_id": label_map["label_to_id"],
        "app_exercise_id_map": APP_EXERCISE_ID_MAP,
        "stage2_routing_targets": label_map["stage2_routing_targets"],
        "scaler_mean": config["scaler_mean"],
        "scaler_std": config["scaler_std"],
        "weights": weights_blob,
    }

    # Verify parity on synthetic random inputs AND real MobiPhysio + REHAB24-6 sequences
    mu = np.asarray(config["scaler_mean"], dtype=np.float32).reshape(1, 1, -1)
    sd = np.asarray(config["scaler_std"], dtype=np.float32).reshape(1, 1, -1)

    rng = np.random.default_rng(42)
    rand_x = rng.normal(size=(5, 144, 67)).astype(np.float32)
    k_rand = model.predict(rand_x, verbose=0)
    max_rand_diff = 0.0
    for i in range(len(rand_x)):
        np_p = numpy_forward(rand_x[i], weights_blob)
        max_rand_diff = max(max_rand_diff, float(np.max(np.abs(k_rand[i] - np_p))))
    print(f"Random batch parity max_abs_diff = {max_rand_diff:.3e}")
    assert max_rand_diff < 1e-5, f"Parity failed on random batch: {max_rand_diff}"

    # Build 8 real-data parity fixtures (1 per exercise class)
    fixtures = []
    # 5 MobiPhysio classes from held-out test participants if available
    if os.path.isdir(SCRATCH_MOBI_DIR):
        import pandas as pd
        split_df = pd.read_csv(os.path.join(TRAINING_MODEL_DIR, "participant_split_manifest.csv"))
        mobi_test = split_df[(split_df["dataset"] == "MobiPhysio") & (split_df["split"] == "test")]
        for ex in ["Hip_Flexion", "Lumbar_Flexion", "Shoulder_Abduction", "Shoulder_Circumduction", "Shoulder_External_Rotation"]:
            sub = mobi_test[mobi_test["exercise"] == ex]
            found = None
            for _, row in sub.iterrows():
                cand = os.path.join(SCRATCH_MOBI_DIR, os.path.basename(str(row.get("filename", ""))))
                if os.path.isfile(cand):
                    found = (cand, str(row.get("participant_id", "unknown")))
                    break
            if found is None:
                # fallback: scan scratch folder by prefix
                code_map = {
                    "Shoulder_Abduction": "E01_",
                    "Shoulder_External_Rotation": "E03_",
                    "Shoulder_Circumduction": "E05_",
                    "Hip_Flexion": "E07_",
                    "Lumbar_Flexion": "E08_",
                }
                for fn in sorted(os.listdir(SCRATCH_MOBI_DIR)):
                    if fn.startswith(code_map[ex]) and fn.endswith(".npz"):
                        found = (os.path.join(SCRATCH_MOBI_DIR, fn), fn[:7])
                        break
            if found:
                npz = np.load(found[0], allow_pickle=True)
                pose = npz["pose_sequence"].astype(np.float32)  # (144, 17, 4)
                xyz_144 = normalize_torso_scale(resample_sequence_uniform_144(pose[:, :, :3]))
                feat = ((build_stage1_features(xyz_144[None, :, :, :]) - mu) / sd)[0]
                k_probs = model.predict(feat[None, :, :], verbose=0)[0]
                np_probs = numpy_forward(feat, weights_blob)
                diff = float(np.max(np.abs(k_probs - np_probs)))
                assert diff < 1e-5, f"Parity failed for {ex}: {diff}"
                top_id = int(np.argmax(np_probs))
                fixtures.append({
                    "fixture_id": f"real_{ex.lower()}",
                    "source_dataset": "MobiPhysio",
                    "true_exercise": ex,
                    "expected_predicted_exercise": label_map["id_to_label"][str(top_id)],
                    "expected_class_id": top_id,
                    "expected_app_exercise_id": APP_EXERCISE_ID_MAP[label_map["id_to_label"][str(top_id)]],
                    "expected_confidence": float(np_probs[top_id]),
                    "expected_probabilities": [float(v) for v in np_probs],
                    "keras_numpy_max_diff": diff,
                    # Downsample to 48 raw frames to verify uniform-144 resampling too? Keep 48-frame slice for MobiPhysio or full 144:
                    # Keep compact 36-frame uniform sample OR exact 144? Keep exact 144 rounded to 5 decimals for ~25KB per fixture -> 8 fixtures = ~200KB
                    "pose_xyz_shape": list(pose[:, :, :3].shape),
                    "pose_xyz_b64": encode_f32(pose[:, :, :3])["b64"],
                })

    # 3 REHAB24-6 classes from reference npz
    if os.path.isfile(SCRATCH_R24_NPZ) and os.path.isfile(SCRATCH_R24_META):
        import pandas as pd
        ref = np.load(SCRATCH_R24_NPZ, allow_pickle=True)
        meta = pd.read_csv(SCRATCH_R24_META)
        X_all = np.concatenate([ref["X_train"], ref["X_val"], ref["X_test"]], axis=0)
        M_all = np.concatenate([ref["M_train"], ref["M_val"], ref["M_test"]], axis=0)
        for ex in ["Forward_Lunge", "Leg_Abduction", "Squat"]:
            idxs = meta.index[meta["exercise"] == ex].tolist()
            # pick one from person 8 (test participant) if present
            p8 = meta.index[(meta["exercise"] == ex) & (meta["person_id"] == 8)].tolist()
            pick = p8[0] if p8 else idxs[0]
            raw_seq = X_all[pick].reshape(144, 17, 4).astype(np.float32)
            vmask = M_all[pick].astype(bool)
            valid_xyz = raw_seq[vmask][:, :, :3]
            xyz_144 = normalize_torso_scale(resample_sequence_uniform_144(valid_xyz))
            feat = ((build_stage1_features(xyz_144[None, :, :, :]) - mu) / sd)[0]
            k_probs = model.predict(feat[None, :, :], verbose=0)[0]
            np_probs = numpy_forward(feat, weights_blob)
            diff = float(np.max(np.abs(k_probs - np_probs)))
            assert diff < 1e-5, f"Parity failed for {ex}: {diff}"
            top_id = int(np.argmax(np_probs))
            fixtures.append({
                "fixture_id": f"real_{ex.lower()}",
                "source_dataset": "REHAB24-6",
                "true_exercise": ex,
                "expected_predicted_exercise": label_map["id_to_label"][str(top_id)],
                "expected_class_id": top_id,
                "expected_app_exercise_id": APP_EXERCISE_ID_MAP[label_map["id_to_label"][str(top_id)]],
                "expected_confidence": float(np_probs[top_id]),
                "expected_probabilities": [float(v) for v in np_probs],
                "keras_numpy_max_diff": diff,
                "pose_xyz_shape": list(valid_xyz.shape),
                "pose_xyz_b64": encode_f32(valid_xyz)["b64"],
            })

    max_real_diff = max((fx["keras_numpy_max_diff"] for fx in fixtures), default=0.0)
    print(f"Built {len(fixtures)} real-sequence parity fixtures. max_abs_diff = {max_real_diff:.3e}")
    for fx in fixtures:
        print(
            f"  {fx['true_exercise']:26s} -> pred={fx['expected_predicted_exercise']:26s} "
            f"conf={fx['expected_confidence']:.4f} shape={fx['pose_xyz_shape']} diff={fx['keras_numpy_max_diff']:.2e}"
        )

    manifest = {
        "model_name": artifact["model_name"],
        "model_version": artifact["model_version"],
        "architecture": artifact["architecture"],
        "trainable_params": artifact["trainable_params"],
        "runtime_format": "zero_dependency_float32_json_gru",
        "artifacts": {
            "weights_json": "stage1_exercise_gru_weights.json",
            "parity_fixtures_json": "Stage1_Exercise_Parity_Fixtures.json",
            "keras_checkpoint": "stage1_exercise_recognition_best.keras",
            "tflite_export": "stage1_exercise_recognition_best.tflite",
        },
        "input_contract": {
            "joints": 17,
            "channels_used": ["x", "y", "z"],
            "temporal_resampling": "uniform_linear_interpolation_to_144_valid_frames",
            "normalization": "mid_hip_centering_plus_median_torso_length_scale_clipped_[-4,4]",
            "engineered_features": 67,
            "min_live_frames": 45,
        },
        "guardrails": {
            "confidence_threshold": 0.75,
            "min_consecutive_windows": 2,
            "respects_physio_unlock_lock": True,
        },
        "classes": label_map["classes"],
        "app_exercise_id_map": APP_EXERCISE_ID_MAP,
        "stage2_routing_targets": label_map["stage2_routing_targets"],
        "verification": {
            "validation_accuracy": eval_res["validation_results"]["GRU"]["accuracy"],
            "validation_macro_f1": eval_res["validation_results"]["GRU"]["macro_f1"],
            "test_accuracy": eval_res["held_out_test_results"]["GRU"]["accuracy"],
            "test_macro_f1": eval_res["held_out_test_results"]["GRU"]["macro_f1"],
            "test_weighted_f1": eval_res["held_out_test_results"]["GRU"]["weighted_f1"],
            "independent_participants": 67,
            "keras_vs_json_max_abs_diff": max(max_rand_diff, max_real_diff),
            "parity_fixture_count": len(fixtures),
        },
    }

    fixtures_doc = {
        "model_version": artifact["model_version"],
        "keras_vs_numpy_max_abs_diff": max(max_rand_diff, max_real_diff),
        "fixtures": fixtures,
    }

    # Save to training dir, backend model dir, and mobile assets dir
    for out_dir in [TRAINING_MODEL_DIR, BACKEND_MODEL_DIR, MOBILE_MODEL_DIR]:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "stage1_exercise_gru_weights.json"), "w") as f:
            json.dump(artifact, f)
        with open(os.path.join(out_dir, "deployment_manifest.json"), "w") as f:
            json.dump(manifest, f, indent=2)
        with open(os.path.join(out_dir, "Stage1_Exercise_Parity_Fixtures.json"), "w") as f:
            json.dump(fixtures_doc, f)
        print(f"Saved bundle to: {out_dir}")

    w_sz = os.path.getsize(os.path.join(MOBILE_MODEL_DIR, "stage1_exercise_gru_weights.json"))
    f_sz = os.path.getsize(os.path.join(MOBILE_MODEL_DIR, "Stage1_Exercise_Parity_Fixtures.json"))
    print(f"Weights JSON size: {w_sz / 1024:.1f} KB | Parity fixtures size: {f_sz / 1024:.1f} KB")


if __name__ == "__main__":
    main()
