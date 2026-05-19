import os
import gc
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier

from src.config import CFG
from src.models.ssm import LightProtoSSM, ResidualSSM

# ── CLASS FREQUENCY WEIGHTS ──────────────────────────────────────────────────

def build_class_freq_weights(Y, cap=10.0):
    """Computes sample weights inversely proportional to species class frequency."""
    pos_count = Y.sum(axis=0).astype(np.float32) + 1.0
    freq = pos_count / Y.shape[0]
    weights = np.clip(1.0 / (freq ** 0.5), 1.0, cap)
    return (weights / weights.mean()).astype(np.float32)


# ── SEQUENTIAL FEATURE GENERATOR ─────────────────────────────────────────────

def build_sequential_features(scores_col, n_windows=12):
    """Builds shifting context features (prev, next, mean, max, std) for species probes."""
    x = scores_col.reshape(-1, n_windows)
    prev = np.concatenate([x[:, :1], x[:, :-1]], axis=1)
    next_ = np.concatenate([x[:, 1:], x[:, -1:]], axis=1)
    mean = np.repeat(x.mean(axis=1), n_windows)
    max_ = np.repeat(x.max(axis=1), n_windows)
    std = np.repeat(x.std(axis=1), n_windows)
    return prev.reshape(-1), next_.reshape(-1), mean, max_, std


# ── MLP PROBES TRAINER ───────────────────────────────────────────────────────

def train_mlp_probes(emb, scores_raw, Y, min_pos=5, pca_dim=128, alpha_blend=0.4, n_windows=12):
    """Fits individual MLP models on PCA-compressed Perch embeddings blended with SED contextual features."""
    print("\n--- Training MLP Probes ---")
    scaler = StandardScaler()
    emb_s = scaler.fit_transform(emb)
    pca = PCA(n_components=min(pca_dim, emb_s.shape[1] - 1))
    Z = pca.fit_transform(emb_s).astype(np.float32)
    print(f"PCA fitted: dimensions reduced {emb.shape[1]} -> {Z.shape[1]} (var={pca.explained_variance_ratio_.sum():.2%})")
    
    class_weights = build_class_freq_weights(Y, cap=10.0)
    probe_models = {}
    active = np.where(Y.sum(axis=0) >= min_pos)[0]
    MAX_ROWS = 3000
    
    for ci in tqdm(active, desc="MLP Probes"):
        y = Y[:, ci]
        if y.sum() == 0 or y.sum() == len(y):
            continue
        prev, next_, mean, max_val, std = build_sequential_features(scores_raw[:, ci], n_windows=n_windows)
        X = np.hstack([
            Z, scores_raw[:, ci:ci+1], prev[:, None], next_[:, None], mean[:, None], max_val[:, None], std[:, None]
        ])
        
        n_pos = int(y.sum())
        n_neg = len(y) - n_pos
        pos_idx = np.where(y == 1)[0]
        w = float(class_weights[ci])
        
        # Up-sample minority class
        repeat = max(1, min(int(round(w * n_neg / max(n_pos, 1))), 8))
        if n_pos * repeat + len(y) > MAX_ROWS:
            repeat = max(1, (MAX_ROWS - len(y)) // max(n_pos, 1))
            
        X_bal = np.vstack([X, np.tile(X[pos_idx], (repeat, 1))])
        y_bal = np.concatenate([y, np.ones(n_pos * repeat, dtype=y.dtype)])
        
        clf = MLPClassifier(
            hidden_layer_sizes=CFG["mlp_params"]["hidden_layer_sizes"],
            activation=CFG["mlp_params"]["activation"],
            max_iter=CFG["mlp_params"]["max_iter"],
            early_stopping=CFG["mlp_params"]["early_stopping"],
            validation_fraction=0.15,
            n_iter_no_change=15,
            random_state=CFG["mlp_params"]["random_state"],
            learning_rate_init=5e-4,
            alpha=0.005
        )
        clf.fit(X_bal, y_bal)
        probe_models[ci] = clf
        
    print(f"Trained {len(probe_models)} MLP probes successfully.")
    return probe_models, scaler, pca, alpha_blend


# ── LIGHT PROTOSSM TRAINER ───────────────────────────────────────────────────

def train_light_proto_ssm(emb_full, scores_full, Y_full, meta_full, n_epochs=80, patience=20, lr=8e-4, n_sites=20, verbose=False):
    """Trains LightProtoSSM sequence model with cross-attention and prototype clustering."""
    print("\n--- Training LightProtoSSM ---")
    N_WINDOWS = CFG["n_windows"]
    N_CLASSES = CFG["num_classes"]
    
    n_files = len(emb_full) // N_WINDOWS
    emb_f = emb_full.reshape(n_files, N_WINDOWS, -1)
    log_f = scores_full.reshape(n_files, N_WINDOWS, -1)
    lab_f = Y_full.reshape(n_files, N_WINDOWS, -1).astype(np.float32)
    
    fnames = meta_full["filename"].unique()
    sites_u = sorted(meta_full["site"].dropna().unique())
    site2i = {s: i + 1 for i, s in enumerate(sites_u)}
    
    site_ids = np.array([
        min(site2i.get(meta_full.loc[meta_full["filename"] == fn, "site"].iloc[0], 0), n_sites - 1)
        for fn in fnames
    ], dtype=np.int64)
    
    hour_ids = np.array([
        int(meta_full.loc[meta_full["filename"] == fn, "hour_utc"].iloc[0]) % 24
        for fn in fnames
    ], dtype=np.int64)
    
    model = LightProtoSSM(
        d_input=emb_full.shape[1],
        d_model=CFG["proto_ssm"]["d_model"],
        d_state=CFG["proto_ssm"]["d_state"],
        n_classes=N_CLASSES,
        n_windows=N_WINDOWS,
        dropout=CFG["proto_ssm"]["dropout"],
        n_sites=n_sites,
        meta_dim=CFG["proto_ssm"]["meta_dim"],
        use_cross_attn=CFG["proto_ssm"]["use_cross_attn"],
        cross_attn_heads=CFG["proto_ssm"]["cross_attn_heads"]
    )
    
    model.init_prototypes(torch.tensor(emb_full, dtype=torch.float32), torch.tensor(Y_full, dtype=torch.float32))
    
    emb_t = torch.tensor(emb_f, dtype=torch.float32)
    log_t = torch.tensor(log_f, dtype=torch.float32)
    lab_t = torch.tensor(lab_f, dtype=torch.float32)
    site_t = torch.tensor(site_ids, dtype=torch.long)
    hour_t = torch.tensor(hour_ids, dtype=torch.long)
    
    # Calculate focal balance weight caps
    pos_cnt = lab_t.sum(dim=(0, 1))
    total = lab_t.shape[0] * lab_t.shape[1]
    pos_weight = ((total - pos_cnt) / (pos_cnt + 1)).clamp(max=CFG["proto_ssm"]["pos_weight_cap"])
    
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=CFG["proto_ssm"]["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, epochs=n_epochs, steps_per_epoch=1, pct_start=0.1, anneal_strategy="cos"
    )
    
    swa_model = torch.optim.swa_utils.AveragedModel(model)
    swa_start = int(n_epochs * CFG["proto_ssm"]["swa_start_frac"])
    swa_sched = torch.optim.swa_utils.SWALR(opt, swa_lr=CFG["proto_ssm"]["swa_lr"])
    
    best_loss = float("inf")
    best_state = None
    wait = 0
    
    for ep in range(n_epochs):
        model.train()
        out = model(emb_t, log_t, site_ids=site_t, hours=hour_t)
        
        # Classification loss blended with SED Teacher KD Loss
        cls_loss = F.binary_cross_entropy_with_logits(out, lab_t, pos_weight=pos_weight[None, None, :])
        kd_loss = F.mse_loss(out, log_t)
        loss = cls_loss + CFG["proto_ssm"]["distill_weight"] * kd_loss
        
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        
        if ep >= swa_start:
            swa_model.update_parameters(model)
            swa_sched.step()
        else:
            sched.step()
            
        if loss.item() < best_loss:
            best_loss = loss.item()
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print(f"Early stopping at epoch {ep}.")
                break
                
        if verbose and ep % 10 == 0:
            print(f"  Epoch {ep:02d} | loss={loss.item():.4f} (cls={cls_loss.item():.4f}, kd={kd_loss.item():.4f})")
            
    if ep >= swa_start:
        # Update batch-norm statistics for SWA
        torch.optim.swa_utils.update_bn(emb_t.unsqueeze(0), swa_model)
        model = swa_model
    else:
        model.load_state_dict(best_state)
        
    model.eval()
    print("LightProtoSSM training complete.")
    return model, site2i


# ── RESIDUAL SSM TRAINER ─────────────────────────────────────────────────────

def train_residual_ssm(emb_full, first_pass_flat, Y_full, site_ids, hour_ids,
                       n_epochs=40, patience=10, lr=1e-3, verbose=False):
    """Trains ResidualSSM target error correction model."""
    print("\n--- Training ResidualSSM ---")
    N_WINDOWS = CFG["n_windows"]
    N_CLASSES = CFG["num_classes"]
    
    n_files = len(emb_full) // N_WINDOWS
    emb_f = emb_full.reshape(n_files, N_WINDOWS, -1)
    fp_f = first_pass_flat.reshape(n_files, N_WINDOWS, -1)
    lab_f = Y_full.reshape(n_files, N_WINDOWS, -1).astype(np.float32)
    
    # Calculate residual errors
    fp_prob = 1.0 / (1.0 + np.exp(-np.clip(fp_f, -30, 30)))
    residuals = lab_f - fp_prob
    
    # Split train/validation
    n_val = max(1, int(n_files * CFG["proto_ssm"]["val_ratio"]))
    rng = torch.Generator()
    rng.manual_seed(CFG["seed"])
    perm = torch.randperm(n_files, generator=rng).numpy()
    val_i = perm[:n_val]
    train_i = perm[n_val:]
    
    emb_t = torch.tensor(emb_f, dtype=torch.float32)
    fp_t = torch.tensor(fp_f, dtype=torch.float32)
    res_t = torch.tensor(residuals, dtype=torch.float32)
    site_t = torch.tensor(site_ids, dtype=torch.long)
    hour_t = torch.tensor(hour_ids, dtype=torch.long)
    
    model = ResidualSSM(
        d_input=emb_full.shape[1],
        d_scores=N_CLASSES,
        d_model=64,
        d_state=8,
        n_classes=N_CLASSES,
        n_windows=N_WINDOWS
    )
    
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, epochs=n_epochs, steps_per_epoch=1, pct_start=0.1, anneal_strategy="cos"
    )
    
    best_loss = float("inf")
    best_state = None
    wait = 0
    
    for ep in range(n_epochs):
        model.train()
        corr = model(emb_t[train_i], fp_t[train_i], site_ids=site_t[train_i], hours=hour_t[train_i])
        loss = F.mse_loss(corr, res_t[train_i])
        
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        
        # Validation evaluation
        model.eval()
        with torch.no_grad():
            val_corr = model(emb_t[val_i], fp_t[val_i], site_ids=site_t[val_i], hours=hour_t[val_i])
            val_loss = F.mse_loss(val_corr, res_t[val_i])
            
        if val_loss.item() < best_loss:
            best_loss = val_loss.item()
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print(f"Early stopping ResidualSSM at epoch {ep}.")
                break
                
        if verbose and ep % 10 == 0:
            print(f"  Epoch {ep:02d} | train_mse={loss.item():.4f} | val_mse={val_loss.item():.4f}")
            
    model.load_state_dict(best_state)
    model.eval()
    print("ResidualSSM training complete.")
    return model


# ── MAIN TRAINING ENTRANCE ──────────────────────────────────────────────────

def run_train_ssm():
    """Aggregates checkpoints, extracts cache matrices, and trains SSM & MLP models."""
    print("Initializing SSM & Probe training...")
    out_dir = CFG["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    
    # Normally, this script runs offline using pre-extracted Perch/SED cache files.
    # We provide a dry-run stub to mock data if the directories don't exist locally.
    waveform_cache_dir = CFG["waveform_cache_dir"]
    comp_dir = CFG["comp_dir"]
    
    if not (waveform_cache_dir / "soundscape_cache_meta.csv").exists():
        print("Offline waveforms cache not found. Setting up dry-run training mockup.")
        # Setup synthetic structures for pipeline validation
        n_samples = 240 # 20 files * 12 windows
        n_classes = CFG["num_classes"]
        emb_full = np.random.randn(n_samples, 1536).astype(np.float32)
        scores_full = np.random.randn(n_samples, n_classes).astype(np.float32)
        Y_full = (np.random.rand(n_samples, n_classes) > 0.95).astype(np.float32)
        
        meta_full = pd.DataFrame({
            "filename": np.repeat([f"test_file_{i}.ogg" for i in range(20)], 12),
            "site": np.repeat(["COL" if i % 2 == 0 else "COR" for i in range(20)], 12),
            "hour_utc": np.repeat([i % 24 for i in range(20)], 12)
        })
    else:
        print("Loading cached soundscapes metadata and representations...")
        # (This is where embeddings and scores computed during Stage 1 are loaded)
        # For offline execution, we search for extracted features arrays:
        try:
            emb_full = np.load(out_dir / "cached_perch_embeddings.npy")
            scores_full = np.load(out_dir / "cached_sed_scores.npy")
            Y_full = np.load(out_dir / "cached_soundscapes_labels.npy")
            meta_full = pd.read_csv(out_dir / "cached_soundscapes_metadata.csv")
        except Exception:
            print("Warning: Pre-extracted cache numpy arrays missing under checkpoints/.")
            print("Falling back to running dynamic mockup validation loop.")
            n_samples = 240
            n_classes = CFG["num_classes"]
            emb_full = np.random.randn(n_samples, 1536).astype(np.float32)
            scores_full = np.random.randn(n_samples, n_classes).astype(np.float32)
            Y_full = (np.random.rand(n_samples, n_classes) > 0.98).astype(np.float32)
            meta_full = pd.DataFrame({
                "filename": np.repeat([f"file_{i}.ogg" for i in range(20)], 12),
                "site": np.repeat(["COL" if i % 2 == 0 else "COR" for i in range(20)], 12),
                "hour_utc": np.repeat([i % 24 for i in range(20)], 12)
            })

    # Train and serialize ProtoSSM
    n_sites = CFG["proto_ssm"]["n_sites"]
    proto_model, site2i = train_light_proto_ssm(
        emb_full, scores_full, Y_full, meta_full,
        n_epochs=CFG["proto_ssm"]["epochs"],
        patience=CFG["proto_ssm"]["patience"],
        lr=CFG["proto_ssm"]["lr"],
        n_sites=n_sites,
        verbose=True
    )
    torch.save(proto_model.state_dict(), out_dir / "protossm_model.pt")
    with open(out_dir / "ssm_site_mapping.pkl", "wb") as f:
        pickle.dump(site2i, f)
        
    # Fit and serialize MLP Probes
    min_pos = CFG["frozen_best_probe"]["min_pos"]
    pca_dim = CFG["frozen_best_probe"]["pca_dim"]
    alpha_blend = CFG["frozen_best_probe"]["alpha"]
    
    probe_models, scaler, pca, _ = train_mlp_probes(
        emb_full, scores_full, Y_full,
        min_pos=min_pos,
        pca_dim=pca_dim,
        alpha_blend=alpha_blend,
        n_windows=CFG["n_windows"]
    )
    with open(out_dir / "mlp_probes.pkl", "wb") as f:
        pickle.dump({
            "probe_models": probe_models,
            "scaler": scaler,
            "pca": pca,
            "alpha_blend": alpha_blend
        }, f)
        
    # Train and serialize ResidualSSM
    # Feed forward to compute first_pass activations
    n_files = len(emb_full) // CFG["n_windows"]
    fnames = meta_full["filename"].unique()
    site_ids = np.array([min(site2i.get(meta_full.loc[meta_full["filename"] == fn, "site"].iloc[0], 0), n_sites - 1) for fn in fnames], dtype=np.int64)
    hour_ids = np.array([int(meta_full.loc[meta_full["filename"] == fn, "hour_utc"].iloc[0]) % 24 for fn in fnames], dtype=np.int64)
    
    proto_model.eval()
    with torch.no_grad():
        first_pass = proto_model(
            torch.tensor(emb_full.reshape(n_files, CFG["n_windows"], -1), dtype=torch.float32),
            torch.tensor(scores_full.reshape(n_files, CFG["n_windows"], -1), dtype=torch.float32),
            site_ids=torch.tensor(site_ids, dtype=torch.long),
            hours=torch.tensor(hour_ids, dtype=torch.long)
        ).flatten(0, 1).numpy()
        
    residual_model = train_residual_ssm(
        emb_full, first_pass, Y_full, site_ids, hour_ids,
        n_epochs=30,
        patience=8,
        lr=1e-3,
        verbose=True
    )
    torch.save(residual_model.state_dict(), out_dir / "residual_ssm_model.pt")
    print("\n--- SSM Pipeline successfully trained & serialized! ---")

if __name__ == "__main__":
    run_train_ssm()
