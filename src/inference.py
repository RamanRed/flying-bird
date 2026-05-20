import os
import gc
import re
import pickle
import time
import glob
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import concurrent.futures
from pathlib import Path

from src.config import CFG
from src.models.ssm import LightProtoSSM, ResidualSSM, apply_mlp_probes_vectorized
from src.post_process import (
    build_prior_tables,
    apply_prior,
    file_confidence_scale,
    rank_aware_scaling,
    adaptive_delta_smooth,
    apply_post_processing_gates,
    apply_per_class_thresholds
)

# ── FILENAME RE PATTERN ──────────────────────────────────────────────────────

FNAME_RE = re.compile(r"BC2026_(?:Train|Test)_(\d+)_(S\d+)_(\d{8})_(\d{6})\.ogg")

def segment_start_to_seconds(value):
    """Parse competition segment starts whether stored as seconds or timedeltas."""
    if pd.isna(value):
        return -1
    if isinstance(value, (int, float, np.integer, np.floating)):
        return int(float(value))
    text = str(value).strip()
    if not text:
        return -1
    try:
        return int(float(text))
    except ValueError:
        pass
    td = pd.to_timedelta(text, errors="coerce")
    return int(td.total_seconds()) if pd.notna(td) else -1


def parse_soundscape_filename(name):
    """Parses soundscape filename to extract metadata (site, hour, date, month)."""
    m = FNAME_RE.match(name)
    if not m:
        return {
            "file_id": None,
            "site": "COL",
            "date": pd.NaT,
            "time_utc": "120000",
            "hour_utc": 12,
            "month": 5,
        }
    file_id, site, ymd, hms = m.groups()
    dt = pd.to_datetime(ymd, format="%Y%m%d", errors="coerce")
    return {
        "file_id": file_id,
        "site": site,
        "date": dt,
        "time_utc": hms,
        "hour_utc": int(hms[:2]),
        "month": int(dt.month) if pd.notna(dt) else -1,
    }


# ── AUDIO LOADING ────────────────────────────────────────────────────────────

def read_soundscape_60s(path, sr_expected=32000, n_samples=1920000):
    """Reads a 60-second soundscape recording and pads/trims to exact samples length."""
    try:
        import soundfile as sf
        y, sr = sf.read(path, dtype="float32", always_2d=False)
    except ImportError:
        import librosa
        y, sr = librosa.load(path, sr=sr_expected, mono=True)

    if y.ndim == 2:
        y = y.mean(axis=1)
    if sr != sr_expected:
        import librosa
        y = librosa.resample(y, orig_sr=sr, target_sr=sr_expected)
    if len(y) < n_samples:
        y = np.pad(y, (0, n_samples - len(y)))
    elif len(y) > n_samples:
        y = y[:n_samples]
    return y.astype(np.float32)


# ── INFERENCE MEL SPECTROGRAM (librosa, matching notebook exactly) ────────────

def audio_to_mel(chunks, sr=32000, n_fft=2048, hop_length=512,
                 n_mels=256, fmin=20, fmax=16000, top_db=80):
    """Raw audio chunks (N, 160000) -> normalized mel dB (N, 1, n_mels, n_frames)."""
    import librosa
    mels = []
    for i in range(chunks.shape[0]):
        S = librosa.feature.melspectrogram(
            y=chunks[i], sr=sr, n_fft=n_fft, hop_length=hop_length,
            n_mels=n_mels, fmin=fmin, fmax=fmax, power=2.0,
        )
        S_dB = librosa.power_to_db(S, top_db=top_db)
        S_dB = (S_dB - S_dB.mean()) / (S_dB.std() + 1e-6)
        mels.append(S_dB)
    return np.stack(mels)[:, np.newaxis, :, :].astype(np.float32)


def sigmoid_inf(x):
    return np.where(
        x >= 0,
        1.0 / (1.0 + np.exp(-np.clip(x, -50, 50))),
        np.exp(np.clip(x, -50, 50)) / (1.0 + np.exp(np.clip(x, -50, 50))),
    ).astype(np.float32)


# ── GENUS PROXY MAPPING SETUP ─────────────────────────────────────────────────

def build_genus_proxies(comp_dir, labels_csv_path, primary_labels):
    """Recreates the genus lookup map for unmapped species inside the Perch backbone."""
    if not labels_csv_path.exists():
        return {}, np.zeros(len(primary_labels), dtype=bool), np.arange(len(primary_labels))

    bc_labels = pd.read_csv(labels_csv_path).reset_index().rename(
        columns={"index": "bc_index", "inat2024_fsd50k": "scientific_name"}
    )
    NO_LABEL_INDEX = len(bc_labels)

    taxonomy = pd.read_csv(comp_dir / "taxonomy.csv")
    taxonomy["scientific_name_lookup"] = taxonomy["scientific_name"]
    bc_lookup = bc_labels.rename(columns={"scientific_name": "scientific_name_lookup"})

    mapping = taxonomy.merge(
        bc_lookup[["scientific_name_lookup", "bc_index"]],
        on="scientific_name_lookup",
        how="left"
    )
    mapping["bc_index"] = mapping["bc_index"].fillna(NO_LABEL_INDEX).astype(int)
    label_to_bc_index = mapping.set_index("primary_label")["bc_index"]

    BC_INDICES = np.array([int(label_to_bc_index.get(c, NO_LABEL_INDEX)) for c in primary_labels], dtype=np.int32)
    mapped_mask = BC_INDICES != NO_LABEL_INDEX

    # Build proxy map based on matching genus
    unmapped_df = mapping[mapping["bc_index"] == NO_LABEL_INDEX].copy()
    unmapped_non_sonotype = unmapped_df[~unmapped_df["primary_label"].astype(str).str.contains("son", na=False)].copy()

    proxy_map = {}
    for _, row in unmapped_non_sonotype.iterrows():
        target = row["primary_label"]
        sci = str(row["scientific_name"])
        genus = sci.split()[0]
        hits = bc_labels[bc_labels["scientific_name"].astype(str).str.match(rf"^{re.escape(genus)}\s", na=False)].copy()
        if len(hits) > 0:
            proxy_map[target] = hits["bc_index"].astype(int).tolist()

    label_to_idx = {l: i for i, l in enumerate(primary_labels)}
    selected_proxy_pos_to_bc = {
        label_to_idx[target]: np.array(indices, dtype=np.int32)
        for target, indices in proxy_map.items() if target in label_to_idx
    }

    return selected_proxy_pos_to_bc, mapped_mask, BC_INDICES


# ── PERCH TTA INFERENCE ──────────────────────────────────────────────────────

def infer_perch_with_tta(paths, perch_onnx_path, selected_proxy_pos_to_bc, mapped_mask, BC_INDICES, primary_labels):
    """Averages backbone scores and embeddings over small circular audio shifts (TTA)."""
    import onnxruntime as ort

    N_WINDOWS = CFG["n_windows"]
    N_CLASSES = CFG["num_classes"]
    WINDOW_SAMPLES = CFG["sr"] * CFG["window_sec"]
    NO_LABEL_INDEX = BC_INDICES.max() + 1

    _so = ort.SessionOptions()
    _so.intra_op_num_threads = 4
    session = ort.InferenceSession(str(perch_onnx_path), sess_options=_so, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_map = {o.name: i for i, o in enumerate(session.get_outputs())}

    n_files = len(paths)
    n_rows = n_files * N_WINDOWS

    score_accumulator = np.zeros((n_rows, N_CLASSES), dtype=np.float32)
    embedding_accumulator = np.zeros((n_rows, 1536), dtype=np.float32)

    row_ids, filenames, sites, hours = [], [], [], []

    for p in paths:
        meta = parse_soundscape_filename(p.name)
        stem = p.stem
        row_ids.extend([f"{stem}_{t}" for t in range(5, 65, 5)])
        filenames.extend([p.name] * N_WINDOWS)
        sites.extend([meta["site"]] * N_WINDOWS)
        hours.extend([meta["hour_utc"]] * N_WINDOWS)

    shifts_sec = CFG["post_processing"]["sed_tta_shifts"]

    # Load audio files
    loaded_audios = [read_soundscape_60s(p) for p in paths]

    for shift in shifts_sec:
        shift_samples = int(abs(shift) * CFG["sr"])

        for fi, y in enumerate(loaded_audios):
            if shift > 0.0:
                y_shifted = np.concatenate([y[shift_samples:], y[:shift_samples]])
            elif shift < 0.0:
                y_shifted = np.concatenate([y[-shift_samples:], y[:-shift_samples]])
            else:
                y_shifted = y

            x_windows = y_shifted.reshape(N_WINDOWS, WINDOW_SAMPLES)

            onnx_outs = session.run(None, {input_name: x_windows})
            logits = onnx_outs[output_map["label"]].astype(np.float32, copy=False)
            emb = onnx_outs[output_map["embedding"]].astype(np.float32, copy=False)

            row_start = fi * N_WINDOWS
            row_end = row_start + N_WINDOWS

            mapped_indices = BC_INDICES[mapped_mask]
            mapped_pos = np.where(mapped_mask)[0]
            score_accumulator[row_start:row_end, mapped_pos] += logits[:, mapped_indices]
            embedding_accumulator[row_start:row_end] += emb

            for pos, bc_idx_arr in selected_proxy_pos_to_bc.items():
                score_accumulator[row_start:row_end, pos] += logits[:, bc_idx_arr].max(axis=1)

    score_accumulator /= len(shifts_sec)
    embedding_accumulator /= len(shifts_sec)

    meta_df = pd.DataFrame({
        "row_id": row_ids,
        "filename": filenames,
        "site": sites,
        "hour_utc": hours
    })

    return meta_df, score_accumulator, embedding_accumulator


# ── SED ONNX INFERENCE (matches notebook exactly) ────────────────────────────

def run_sed_onnx_inference(test_paths, sed_dir, primary_labels):
    """Runs SED inference with ONNX fold models, matching the notebook's logit-space blending."""
    import onnxruntime as ort
    from scipy.ndimage import convolve1d

    NUM_CLASSES = CFG["num_classes"]
    INF_SR = CFG["sr"]
    INF_CHUNK_S = CFG["window_sec"]
    INF_CHUNK_N = INF_SR * INF_CHUNK_S
    N_WINDOWS = CFG["n_windows"]
    GAUSSIAN_KERNEL = np.array([0.1, 0.2, 0.4, 0.2, 0.1])

    # Discover fold sessions
    pat = re.compile(r'sed_fold(\d+)\.onnx$')
    folds = []
    for fname in os.listdir(sed_dir):
        m = pat.match(fname)
        if m:
            folds.append(int(m.group(1)))
    folds = sorted(folds)
    if not folds:
        print(f"No SED ONNX folds found in {sed_dir}")
        return None

    print(f"SED: Found {len(folds)} fold(s) in {sed_dir}: {folds}")

    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']

    fold_sessions = []
    for fold in folds:
        p = os.path.join(sed_dir, f"sed_fold{fold}.onnx")
        sess = ort.InferenceSession(p, sess_options=so, providers=providers)
        fold_sessions.append(sess)
        print(f"  fold {fold}: {os.path.getsize(p) / 1e6:5.1f}MB  providers={sess.get_providers()}")

    def gauss_smooth_final(scores, weights=GAUSSIAN_KERNEL):
        smoothed = scores.reshape(-1, N_WINDOWS, scores.shape[1]).copy()
        for i in range(smoothed.shape[0]):
            smoothed[i] = convolve1d(smoothed[i], weights, axis=0, mode='nearest')
        return smoothed.reshape(-1, scores.shape[1])

    def file_to_chunks(path):
        wav = read_soundscape_60s(path)
        target_len = 60 * INF_SR
        n_chunks = target_len // INF_CHUNK_N
        chunks = wav[:n_chunks * INF_CHUNK_N].reshape(n_chunks, INF_CHUNK_N)
        end_times = np.arange(1, n_chunks + 1) * INF_CHUNK_S
        return chunks.astype(np.float32), end_times

    t0 = time.time()
    all_rows, all_preds = [], []

    for file_idx, file_path in enumerate(test_paths):
        basename = file_path.stem
        chunks, end_times = file_to_chunks(file_path)
        mel = audio_to_mel(chunks)

        logits_sum = np.zeros((chunks.shape[0], NUM_CLASSES), dtype=np.float32)
        for sess in fold_sessions:
            outs = sess.run(None, {'mel': mel})
            clip_logits = outs[0]
            frame_max = outs[1].max(axis=1)
            logits_sum += 0.5 * clip_logits + 0.5 * frame_max
        logits_mean = logits_sum / len(folds)

        logits_smoothed = gauss_smooth_final(logits_mean)
        probs = sigmoid_inf(logits_smoothed)

        all_rows.extend([f'{basename}_{int(t)}' for t in end_times])
        all_preds.append(probs)

        if (file_idx + 1) % 50 == 0 or file_idx == 0 or file_idx == len(test_paths) - 1:
            elapsed = time.time() - t0
            rate = (file_idx + 1) / elapsed
            print(f'  [{file_idx+1:4d}/{len(test_paths)}] {elapsed:.1f}s  {rate:.2f} files/s')

    all_preds_arr = np.concatenate(all_preds) if all_preds else np.zeros((0, NUM_CLASSES), np.float32)
    print(f'SED Inference: {len(all_rows)} rows, {time.time()-t0:.1f}s total')
    return all_preds_arr


# ── SEQUENCE MODEL TTA ───────────────────────────────────────────────────────

def run_sequence_tta(proto_model, emb_files, sc_files, site_t, hour_t, shifts=None):
    """Averages sequence model predictions over circularly-shifted temporal steps (TTA)."""
    if shifts is None:
        shifts = CFG["post_processing"]["tta_shifts"]
    proto_model.eval()
    all_preds = []

    emb_t = torch.tensor(emb_files, dtype=torch.float32)
    sc_t = torch.tensor(sc_files, dtype=torch.float32)

    for shift in shifts:
        e = torch.roll(emb_t, shift, dims=1) if shift else emb_t
        s = torch.roll(sc_t, shift, dims=1) if shift else sc_t

        with torch.no_grad():
            out = proto_model(e, s, site_ids=site_t, hours=hour_t).numpy()

        if shift:
            out = np.roll(out, -shift, axis=1)
        all_preds.append(out)

    return np.mean(all_preds, axis=0)


# ── END-TO-END INFERENCE CONTROL ─────────────────────────────────────────────

def run_inference():
    """Compiles ensembled predictions and formats submission.csv."""
    print("\n--- Starting End-to-End Inference Pipeline ---")
    comp_dir = CFG["comp_dir"]
    out_dir = CFG["out_dir"]
    os.makedirs(out_dir, exist_ok=True)

    # 1. Search for test recordings
    test_dir = comp_dir / "test_soundscapes"
    test_paths = sorted(list(test_dir.glob("*.ogg"))) if test_dir.is_dir() else []

    if len(test_paths) == 0:
        fallback = comp_dir / "train_soundscapes"
        if fallback.is_dir():
            test_paths = sorted(list(fallback.glob("*.ogg")))[:5]
            print(f"No test_soundscapes -- using {len(test_paths)} train files for debug")

    if len(test_paths) == 0:
        print("Error: No soundscape recordings (.ogg) found. Submission not possible.")
        return

    print(f"Discovered {len(test_paths)} target recordings to classify.")

    # 2. Setup labels mapping & proxies
    sample_sub = pd.read_csv(comp_dir / "sample_submission.csv")
    PRIMARY_LABELS = sample_sub.columns[1:].tolist()
    N_CLASSES = len(PRIMARY_LABELS)
    LABEL2IDX = {l: i for i, l in enumerate(PRIMARY_LABELS)}

    # Perch labels.csv for genus proxy mapping
    model_dir = Path("/kaggle/input/models/google/bird-vocalization-classifier/tensorFlow2/bird-vocalization-classifier")
    labels_csv_path = model_dir / "assets" / "labels.csv"
    proxy_map, mapped_mask, BC_INDICES = build_genus_proxies(comp_dir, labels_csv_path, PRIMARY_LABELS)

    # 3. Perch Audio-level Backbone Extraction with TTA
    perch_onnx_path = CFG["perch_onnx_infer_path"]
    if not perch_onnx_path.exists():
        perch_onnx_path = CFG["perch_onnx_path"]
    if not perch_onnx_path.exists():
        raise FileNotFoundError(f"Perch ONNX not found at {perch_onnx_path}; embeddings are required for inference")

    meta_test, scores_raw, emb_test = infer_perch_with_tta(
        test_paths, perch_onnx_path, proxy_map, mapped_mask, BC_INDICES, PRIMARY_LABELS
    )
    print(f"Perch extraction completed. Scores: {scores_raw.shape} | Embeddings: {emb_test.shape}")

    # 4. SED ONNX Inference
    sed_dir = None
    for candidate in CFG["sed_onnx_dir_candidates"]:
        if os.path.isdir(candidate) and any(f.endswith('.onnx') and 'sed' in f for f in os.listdir(candidate)):
            sed_dir = candidate
            break

    p_sed = None
    if sed_dir:
        p_sed = run_sed_onnx_inference(test_paths, sed_dir, PRIMARY_LABELS)
    if p_sed is None:
        print("Warning: SED ONNX inference unavailable. Using Perch raw scores as SED fallback.")
        p_sed = sigmoid_inf(scores_raw)

    # 5. Sequential Reshaping
    N_WINDOWS = CFG["n_windows"]
    n_files = len(test_paths)
    emb_files = emb_test.reshape(n_files, N_WINDOWS, -1)
    scores_files = scores_raw.reshape(n_files, N_WINDOWS, -1)

    # 6. Load Trained ProtoSSM Pipeline
    proto_ckpt = out_dir / "protossm_model.pt"
    if proto_ckpt.exists():
        site_mapping_path = out_dir / "ssm_site_mapping.pkl"
        with open(site_mapping_path, "rb") as f:
            site2i = pickle.load(f)

        fnames = meta_test["filename"].unique()
        site_ids = np.array([
            min(site2i.get(meta_test.loc[meta_test["filename"] == fn, "site"].iloc[0], 0),
                CFG["proto_ssm"]["n_sites"] - 1)
            for fn in fnames
        ], dtype=np.int64)
        hour_ids = np.array([
            int(meta_test.loc[meta_test["filename"] == fn, "hour_utc"].iloc[0]) % 24
            for fn in fnames
        ], dtype=np.int64)

        site_t = torch.tensor(site_ids, dtype=torch.long)
        hour_t = torch.tensor(hour_ids, dtype=torch.long)

        proto_model = LightProtoSSM(
            d_input=emb_test.shape[1],
            d_model=CFG["proto_ssm"]["d_model"],
            d_state=CFG["proto_ssm"]["d_state"],
            n_classes=N_CLASSES,
            n_windows=N_WINDOWS,
            dropout=0.0,
            n_sites=CFG["proto_ssm"]["n_sites"],
            meta_dim=CFG["proto_ssm"]["meta_dim"],
            use_cross_attn=CFG["proto_ssm"]["use_cross_attn"],
            cross_attn_heads=CFG["proto_ssm"]["cross_attn_heads"]
        )
        proto_model.load_state_dict(torch.load(str(proto_ckpt), map_location="cpu"))
        proto_model.eval()

        p_proto_logits = run_sequence_tta(
            proto_model, emb_files, scores_files, site_t, hour_t
        ).reshape(n_files * N_WINDOWS, -1)

        # MLP Probes operate on the logit-like sequence scores.
        mlp_path = out_dir / "mlp_probes.pkl"
        if mlp_path.exists():
            with open(mlp_path, "rb") as f:
                mlp_data = pickle.load(f)
            p_proto_logits = apply_mlp_probes_vectorized(
                emb_test, p_proto_logits, mlp_data["probe_models"],
                mlp_data["scaler"], mlp_data["pca"],
                alpha_blend=mlp_data.get("alpha_blend", 0.4), n_windows=N_WINDOWS
            )

        p_proto = sigmoid_inf(p_proto_logits)

        # Residual Error Correction
        residual_path = out_dir / "residual_ssm_model.pt"
        if residual_path.exists():
            residual_model = ResidualSSM(
                d_input=emb_test.shape[1],
                d_scores=N_CLASSES,
                d_model=64,
                d_state=8,
                n_classes=N_CLASSES,
                n_windows=N_WINDOWS
            )
            residual_model.load_state_dict(torch.load(str(residual_path), map_location="cpu"))
            residual_model.eval()

            with torch.no_grad():
                corr = residual_model(
                    torch.tensor(emb_files, dtype=torch.float32),
                    torch.tensor(p_proto_logits.reshape(n_files, N_WINDOWS, -1), dtype=torch.float32),
                    site_ids=site_t,
                    hours=hour_t
                ).flatten(0, 1).numpy()
            p_proto = np.clip(p_proto + corr, 0.0, 1.0)
    else:
        print("Warning: ProtoSSM checkpoint not found. Using Perch raw scores as proto fallback.")
        p_proto = sigmoid_inf(scores_raw)

    # 7. Apply Joint Site-Hour priors shrinkage
    try:
        sc_cache_meta = pd.read_csv(CFG["waveform_cache_dir"] / "soundscape_cache_meta.csv")
        sc_labels_raw = pd.read_csv(comp_dir / "train_soundscapes_labels.csv").drop_duplicates()
        sc_labels_raw["start_sec"] = sc_labels_raw["start"].apply(segment_start_to_seconds).astype(int)

        Y_SC = np.zeros((len(sc_cache_meta), N_CLASSES), dtype=np.float32)
        for i, row in sc_cache_meta.iterrows():
            matches = sc_labels_raw[
                (sc_labels_raw["filename"] == row["filename"]) &
                (sc_labels_raw["start_sec"] == row["start_sec"])
            ]
            for _, m in matches.iterrows():
                for lbl in str(m["primary_label"]).split(";"):
                    lbl = lbl.strip()
                    if lbl in LABEL2IDX:
                        Y_SC[i, LABEL2IDX[lbl]] = 1.0

        priors_tables = build_prior_tables(sc_cache_meta, Y_SC)
        p_proto = apply_prior(
            p_proto, meta_test["site"].values, meta_test["hour_utc"].values,
            priors_tables, lambda_prior=CFG["post_processing"]["lambda_prior"]
        )
        p_sed = apply_prior(
            p_sed, meta_test["site"].values, meta_test["hour_utc"].values,
            priors_tables, lambda_prior=CFG["post_processing"]["lambda_prior"]
        )
    except Exception as e:
        print(f"Skipping prior application: {e}")

    # 8. Multi-scale file and rank transformations
    p_proto_scaled = file_confidence_scale(
        p_proto, n_windows=N_WINDOWS, top_k=2,
        power=CFG["post_processing"]["rank_aware_power"]
    )
    p_sed_scaled = file_confidence_scale(
        p_sed, n_windows=N_WINDOWS, top_k=2,
        power=CFG["post_processing"]["rank_aware_power"]
    )

    # 9. Run Phase Gates 1-5 Rank Blends
    file_ids = np.array(["_".join(r.split("_")[:-1]) for r in meta_test["row_id"].values])
    pred_probs = apply_post_processing_gates(p_proto_scaled, p_sed_scaled, PRIMARY_LABELS, file_ids, p_birdnet=None)

    # 10. Create Submission file
    sub = pd.DataFrame(pred_probs, columns=PRIMARY_LABELS)
    sub.insert(0, "row_id", meta_test["row_id"].values)

    assert sub.shape[1] == N_CLASSES + 1
    assert sub["row_id"].is_unique
    assert not sub.iloc[:, 1:].isna().any().any()
    sub.iloc[:, 1:] = sub.iloc[:, 1:].clip(0.0, 1.0)

    submission_path = out_dir / "submission.csv"
    sub.to_csv(submission_path, index=False)
    print(f"Submission saved: {submission_path} ({len(sub)} rows x {sub.shape[1]} cols)")
    print(sub.head(3).iloc[:, :6])


if __name__ == "__main__":
    run_inference()
