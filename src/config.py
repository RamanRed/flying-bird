import os
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]

def _path_from_env(name, default):
    return Path(os.environ.get(name, default)).expanduser()

def _first_existing(*paths):
    for path in paths:
        path = Path(path)
        if path.exists():
            return path
    return Path(paths[0])

LOCAL_COMP_DIR = _path_from_env("BIRDCLEF_COMP_DIR", PROJECT_ROOT / "data" / "birdclef-2026")
LOCAL_CACHE_DIR = _path_from_env("BIRDCLEF_WAVEFORM_CACHE_DIR", PROJECT_ROOT / "data" / "waveform_cache")
LOCAL_MODELS_DIR = _path_from_env("BIRDCLEF_MODELS_DIR", PROJECT_ROOT / "models")
LOCAL_OUT_DIR = _path_from_env("BIRDCLEF_OUT_DIR", PROJECT_ROOT / "outputs")

# ── CENTRAL CONFIGURATION ───────────────────────────────────────────────────

CFG = {
    # ── System ──────────────────────────────────────────────────────────────
    "seed": 42,
    "num_classes": 234,
    "sr": 32000,
    "n_windows": 12,
    "window_sec": 5,
    "train_duration": 5,   # seconds per training chunk
    "val_duration": 5,     # always 5s for competition evaluation

    # ── Data / Model Paths ─────────────────────────────────────────────────
    # Local default layout:
    #   data/birdclef-2026/{train_audio,train_soundscapes,test_soundscapes,*.csv}
    #   data/waveform_cache/{audio_cache_meta.csv,soundscape_cache_meta.csv,...}
    #   models/{perch_v2_no_dft.onnx,perch_v2.onnx,sed_fold*.onnx}
    # Override with BIRDCLEF_COMP_DIR, BIRDCLEF_WAVEFORM_CACHE_DIR,
    # BIRDCLEF_MODELS_DIR, or BIRDCLEF_OUT_DIR when your files live elsewhere.
    "comp_dir": _first_existing(LOCAL_COMP_DIR, Path("/kaggle/input/competitions/birdclef-2026")),
    "waveform_cache_dir": _first_existing(LOCAL_CACHE_DIR, Path("/kaggle/input/datasets/tuckerarrants/birdclef-2026-waveform-cache/waveform_cache")),
    "perch_onnx_path": _first_existing(LOCAL_MODELS_DIR / "perch_v2_no_dft.onnx", Path("/kaggle/input/datasets/tuckerarrants/perch-v2-no-dft-onnx/perch_v2_no_dft.onnx")),
    "perch_onnx_infer_path": _first_existing(LOCAL_MODELS_DIR / "perch_v2.onnx", Path("/kaggle/input/datasets/rishikeshjani/perch-onnx-for-birdclef-2026/perch_v2.onnx")),
    "sed_onnx_dir_candidates": [
        str(LOCAL_MODELS_DIR),
        str(LOCAL_OUT_DIR),
        "/kaggle/working",
        "/kaggle/input/datasets/tuckerarrants/bc2026-distilled-sed-public",
    ],
    "out_dir": LOCAL_OUT_DIR if not Path("/kaggle/working").exists() else Path("/kaggle/working"),

    # ── Mel Spectrogram ─────────────────────────────────────────────────────
    "n_fft": 2048,
    "hop_length": 512,
    "n_mels": 256,
    "fmin": 20,
    "fmax": 16000,
    "top_db": 80.0,

    # ── Stage 1: Distilled SED (Model_2) ────────────────────────────────────
    "sed": {
        "backbone": "tf_efficientnet_b0.ns_jft_in1k",
        "epochs": 25,
        "batch_size": 64,
        "lr": 5e-4,
        "min_lr": 1e-5,
        "weight_decay": 1e-4,
        "warmup_epochs": 2,
        "n_folds": 5,
        "min_samples_per_class": 20,

        # Distillation (Perch teacher)
        "use_perch_distill": True,
        "perch_embed_dim": 1536,
        "alpha_distill": 1.0,

        # Loss
        "focal_gamma": 2.0,

        # Augmentation
        "aug_prob": 0.5,
        "aug_gain_db_range": (-6.0, 6.0),
        "aug_noise_snr_db_range": (10.0, 30.0),

        # MixUp
        "use_focal_mixup": True,
        "mixup_prob": 0.5,
        "mixup_alpha": 0.4,
        "mixup_hard": True,

        "use_focal_sc_mixup": True,
        "focal_sc_mixup_prob": 0.5,
        "focal_sc_mixup_alpha": 0.4,

        # SpecAugment
        "freq_mask_param": 10,
        "time_mask_param": 10,
        "num_freq_masks": 1,
        "num_time_masks": 2,

        # Data Streams
        "active_sources": ["focal", "sc"],
        "shares": {"focal": 0.9, "sc": 0.1},
        "source_weights": {
            "focal": 1.0,
            "focal_missing": 0.0,
            "sc": 1.0,
        }
    },

    # ── Stage 2: ProtoSSM v5 (Model_7) ──────────────────────────────────────
    "proto_ssm": {
        "d_model": 320,
        "d_state": 32,
        "n_ssm_layers": 4,
        "dropout": 0.12,
        "n_prototypes": 2,
        "n_sites": 20,
        "meta_dim": 24,
        "use_cross_attn": True,
        "cross_attn_heads": 8,

        "epochs": 80,
        "lr": 8e-4,
        "weight_decay": 1e-3,
        "val_ratio": 0.15,
        "patience": 20,
        "pos_weight_cap": 25.0,
        "distill_weight": 0.15,
        "proto_margin": 0.15,
        "label_smoothing": 0.03,
        "mixup_alpha": 0.4,
        "cutmix_prob": 0.3,
        "focal_gamma": 2.5,

        "swa_start_frac": 0.65,
        "swa_lr": 4e-4,
        "use_cosine_restart": True,
        "restart_period": 20,
    },

    # ── MLP Probes (Perch embeddings) ───────────────────────────────────────
    "frozen_best_probe": {
        "pca_dim": 128,
        "min_pos": 5,
        "C": 0.75,
        "alpha": 0.45,
    },
    "mlp_params": {
        "hidden_layer_sizes": (256, 128),
        "activation": "relu",
        "max_iter": 500,
        "early_stopping": True,
        "random_state": 42,
    },

    # ── Post-Processing & Blending ──────────────────────────────────────────
    "post_processing": {
        "smooth_alpha_texture": 0.35,
        "smooth_alpha_event": 0.15,
        "rank_aware_scale": True,
        "rank_aware_power": 0.4,
        "lambda_prior": 0.4,
        "best_fusion": {
            "lambda_event": 0.45,
            "lambda_texture": 1.1,
            "lambda_proxy_texture": 0.9,
        },
        "tta_shifts": [0, 1, -1, 2, -2],
        "sed_tta_shifts": [0.0, 0.5, -0.5],
        "threshold_grid": [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70],
    },

    # ── Debug ───────────────────────────────────────────────────────────────
    "dryrun_n_files": 20,
    "verbose": True,
}
