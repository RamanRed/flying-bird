import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.isotonic import IsotonicRegression
from src.config import CFG

# ── CIRCADIAN & SITE PRIORS ───────────────────────────────────────────────────

def build_prior_tables(sc_df, Y_labels):
    """Builds global, site, hour, and joint site-hour prior tables from soundscape metadata."""
    sc_df = sc_df.reset_index(drop=True)
    global_p = Y_labels.mean(axis=0).astype(np.float32)

    site_keys = sorted(sc_df["site"].dropna().astype(str).unique())
    site_to_i = {k: i for i, k in enumerate(site_keys)}
    site_p = np.zeros((len(site_keys), Y_labels.shape[1]), dtype=np.float32)
    site_n = np.zeros(len(site_keys), dtype=np.float32)
    for s in site_keys:
        i = site_to_i[s]
        mask = sc_df["site"].astype(str).values == s
        site_n[i] = mask.sum()
        site_p[i] = Y_labels[mask].mean(axis=0)

    hour_keys = sorted(sc_df["hour_utc"].dropna().astype(int).unique())
    hour_to_i = {h: i for i, h in enumerate(hour_keys)}
    hour_p = np.zeros((len(hour_keys), Y_labels.shape[1]), dtype=np.float32)
    hour_n = np.zeros(len(hour_keys), dtype=np.float32)
    for h in hour_keys:
        i = hour_to_i[h]
        mask = sc_df["hour_utc"].astype(int).values == h
        hour_n[i] = mask.sum()
        hour_p[i] = Y_labels[mask].mean(axis=0)

    # Joint site-hour bucket (new — tighter shrinkage factor 4)
    sh_keys = sorted({(str(s), int(h)) for s, h in zip(sc_df["site"].dropna(), sc_df["hour_utc"].dropna())
                      if not pd.isna(s) and not pd.isna(h)})
    sh_to_i = {k: i for i, k in enumerate(sh_keys)}
    sh_p = np.zeros((len(sh_keys), Y_labels.shape[1]), dtype=np.float32)
    sh_n = np.zeros(len(sh_keys), dtype=np.float32)
    for (s, h) in sh_keys:
        i = sh_to_i[(s, h)]
        mask = (sc_df["site"].astype(str).values == s) & (sc_df["hour_utc"].astype(int).values == h)
        sh_n[i] = mask.sum()
        sh_p[i] = Y_labels[mask].mean(axis=0)

    return {
        "global_p": global_p,
        "site_to_i": site_to_i, "site_p": site_p, "site_n": site_n,
        "hour_to_i": hour_to_i, "hour_p": hour_p, "hour_n": hour_n,
        "sh_to_i": sh_to_i,    "sh_p": sh_p,    "sh_n": sh_n,
    }


def apply_prior(scores, sites, hours, tables, lambda_prior=0.4):
    """Apply site/hour priors to probability scores and return probabilities."""
    eps = 1e-4
    n = len(scores)
    scores = np.clip(scores, eps, 1.0 - eps)
    out_logits = np.log(scores) - np.log1p(-scores)
    p = np.tile(tables["global_p"], (n, 1))
    
    for i, h in enumerate(hours):
        h = int(h)
        if h in tables["hour_to_i"]:
            j = tables["hour_to_i"][h]
            nh = tables["hour_n"][j]
            w = nh / (nh + 8.0)
            p[i] = w * tables["hour_p"][j] + (1 - w) * tables["global_p"]
            
    for i, s in enumerate(sites):
        s = str(s)
        if s in tables["site_to_i"]:
            j = tables["site_to_i"][s]
            ns = tables["site_n"][j]
            w = ns / (ns + 8.0)
            p[i] = w * tables["site_p"][j] + (1 - w) * p[i]
            
    if "sh_to_i" in tables:
        for i, (s, h) in enumerate(zip(sites, hours)):
            key = (str(s), int(h))
            if key in tables["sh_to_i"]:
                j = tables["sh_to_i"][key]
                nsh = tables["sh_n"][j]
                w = nsh / (nsh + 4.0)
                p[i] = w * tables["sh_p"][j] + (1 - w) * p[i]
                
    p = np.clip(p, eps, 1 - eps)
    out_logits += lambda_prior * (np.log(p) - np.log1p(-p))
    return (1.0 / (1.0 + np.exp(-np.clip(out_logits, -50, 50)))).astype(np.float32)


# ── PROBABILITY SCALING & SMOOTHING ──────────────────────────────────────────

def smooth_predictions(probs, n_windows=12, alpha=0.3):
    """Standard sequential window neighbor smoothing."""
    N, C = probs.shape
    assert N % n_windows == 0
    view = probs.reshape(-1, n_windows, C).copy()
    prev_w = np.concatenate([view[:, :1, :],  view[:, :-1, :]], axis=1)
    next_w = np.concatenate([view[:, 1:,  :], view[:, -1:, :]], axis=1)
    return ((1 - alpha) * view + 0.5 * alpha * (prev_w + next_w)).reshape(N, C)


def file_confidence_scale(probs, n_windows=12, top_k=2, power=0.4):
    """Scales window probabilities by the average confidence of the top-k windows in the file."""
    N, C = probs.shape
    view = probs.reshape(-1, n_windows, C)
    sorted_v = np.sort(view, axis=1)
    top_k_mean = sorted_v[:, -top_k:, :].mean(axis=1, keepdims=True)
    return (view * np.power(top_k_mean, power)).reshape(N, C)


def rank_aware_scaling(probs, n_windows=12, power=0.4):
    """Multiplies window probabilities by the maximum probability in the file raised to a power."""
    N, C = probs.shape
    view = probs.reshape(-1, n_windows, C)
    file_max = view.max(axis=1, keepdims=True)
    return (view * np.power(file_max, power)).reshape(N, C)


def adaptive_delta_smooth(probs, n_windows=12, base_alpha=0.20):
    """Dynamic context smoothing where alpha decreases as window confidence increases."""
    N, C = probs.shape
    result = probs.copy()
    view = probs.reshape(-1, n_windows, C)
    out = result.reshape(-1, n_windows, C)
    
    for t in range(n_windows):
        conf = view[:, t, :].max(axis=-1, keepdims=True)
        alpha = base_alpha * (1.0 - conf)
        if t == 0:
            neighbor_avg = (view[:, t, :] + view[:, t+1, :]) / 2.0
        elif t == n_windows-1:
            neighbor_avg = (view[:, t-1, :] + view[:, t, :]) / 2.0
        else:
            neighbor_avg = (view[:, t-1, :] + view[:, t+1, :]) / 2.0
        out[:, t, :] = (1.0 - alpha) * view[:, t, :] + alpha * neighbor_avg
    return result


# ── PHASE GATES 1-5 & RANK BLENDING ──────────────────────────────────────────

def apply_post_processing_gates(p_proto, p_sed, cols, file_ids, p_birdnet=None):
    """Combines and transforms probabilities via standard ensembling and Phase Gates 1-5."""
    EPS = 1e-5
    p_proto_clip = np.clip(p_proto, EPS, 1.0 - EPS)
    p_sed_clip = np.clip(p_sed, EPS, 1.0 - EPS)
    
    # Standard Rank computation
    rank_proto = pd.DataFrame(p_proto_clip).rank(axis=0, pct=True).to_numpy(np.float32)
    rank_sed = pd.DataFrame(p_sed_clip).rank(axis=0, pct=True).to_numpy(np.float32)
    
    rank_birdnet = None
    if p_birdnet is not None:
        p_birdnet_clip = np.clip(p_birdnet, EPS, 1.0 - EPS)
        # Check if there is active detection in BirdNET
        if (p_birdnet_clip > 0.01).any():
            rank_birdnet = pd.DataFrame(p_birdnet_clip).rank(axis=0, pct=True).to_numpy(np.float32)

    # Blend
    if rank_birdnet is not None:
        pred = (rank_proto * 0.50) + (rank_sed * 0.30) + (rank_birdnet * 0.20)
    else:
        pred = (rank_proto * 0.595) + (rank_sed * 0.405)

    # ── Gate 1: Noise suppression ──
    fake_only = (p_proto_clip > 0.50) & (p_sed_clip < 0.05)
    pred = np.where(fake_only, (1.0 - 0.08) * pred + 0.08 * rank_proto, pred)

    # ── Gate 2: Temporal continuity (fat-tailed t-distribution kernel) ──
    offs = np.arange(-3, 4, dtype=np.float32)
    proto_kernel = (1.0 + (offs / 1.20) ** 2 / 2.0) ** (-1.5)
    proto_kernel = (proto_kernel / proto_kernel.sum()).astype(np.float32)

    pa_ctx = p_proto_clip.copy()
    for fid in pd.unique(file_ids):
        m = file_ids == fid
        x = p_proto_clip[m]
        if len(x) > 1:
            xp = np.pad(x, ((3, 3), (0, 0)), mode="edge")
            pa_ctx[m] = sum(proto_kernel[i] * xp[i:i + len(x)] for i in range(7))

    xctx = pd.DataFrame(pa_ctx).rank(axis=0, pct=True).to_numpy(np.float32)
    proto_cont = (xctx > 0.88) & (rank_proto > 0.75) & (p_sed_clip < 0.12) & (~fake_only)
    pred = np.where(proto_cont,
                    (1.0 - 0.15) * pred + 0.15 * np.maximum(rank_proto, xctx),
                    pred)

    # ── Gate 3: SED spike preservation ──
    sed_only = (rank_sed > 0.95) & (rank_proto < 0.80) & (~fake_only) & (~proto_cont)
    pred = np.where(sed_only, (1.0 - 0.12) * pred + 0.12 * rank_sed, pred)

    # ── Gate 3b: BirdNET spike preservation ──
    if rank_birdnet is not None:
        bn_only = (rank_birdnet > 0.95) & (rank_proto < 0.75) & (rank_sed < 0.80) & (~fake_only) & (~proto_cont) & (~sed_only)
        pred = np.where(bn_only, (1.0 - 0.10) * pred + 0.10 * rank_birdnet, pred)

    # Output DataFrame structure representation
    sub = pd.DataFrame(pred, columns=cols)

    # ── Gate 4: Sonotype mirroring ──
    MIRROR_PAIRS = (
        ("47158son15", "47158son16"),
        ("47158son09", "47158son12"),
        ("47158son02", "47158son14"),
        ("47158son13", "47158son21", "47158son22", "47158son23")
    )
    col_to_idx = {l: i for i, l in enumerate(cols)}
    mirror_count = 0
    for group in MIRROR_PAIRS:
        valid_idx = [col_to_idx[s] for s in group if s in col_to_idx]
        if len(valid_idx) >= 2:
            group_max = sub.iloc[:, valid_idx].max(axis=1).to_numpy(np.float32)
            for idx in valid_idx:
                sub.iloc[:, idx] = group_max
            mirror_count += len(valid_idx)

    # ── Gate 5: Adaptive rare-class thresholding ──
    BASE_PATH = CFG["comp_dir"]
    try:
        tax_df = pd.read_csv(BASE_PATH / "taxonomy.csv").set_index("primary_label")
        rare_classes = {"Amphibia", "Mammalia", "Reptilia"}
        rare_count = 0
        for ci, species in enumerate(cols):
            if species in tax_df.index and tax_df.loc[species, "class_name"] in rare_classes:
                vals = sub.iloc[:, ci].to_numpy(np.float32)
                thr = vals.mean() + 0.05
                sub.iloc[:, ci] = np.where(vals < thr, vals * 0.9, vals)
                rare_count += 1
    except Exception as e:
        # Silently fall back if taxonomy CSV is missing or different
        pass

    return sub.to_numpy(np.float32)


# ── ISOTONIC CALIBRATION & THRESHOLD GRID SEARCH ─────────────────────────────

def calibrate_and_optimize_thresholds(oof_probs, Y_FULL, threshold_grid=None, n_windows=12):
    """Fits Isotonic Regressions on file-level maxes and sweep-searches best classification thresholds."""
    if threshold_grid is None:
        threshold_grid = CFG["post_processing"]["threshold_grid"]
        
    n_samples, n_cls = oof_probs.shape
    thresholds = np.full(n_cls, 0.5, dtype=np.float32)
    n_files = n_samples // n_windows
    
    file_oof = oof_probs.reshape(n_files, n_windows, n_cls).max(axis=1)
    file_y = Y_FULL.reshape(n_files, n_windows, n_cls).max(axis=1)
    
    n_calibrated = 0
    for c in range(n_cls):
        y_true = file_y[:, c]
        y_prob = file_oof[:, c]
        if y_true.sum() < 3:
            continue
        try:
            ir = IsotonicRegression(out_of_bounds="clip")
            ir.fit(y_prob, y_true)
            y_cal = ir.transform(y_prob)
        except Exception:
            y_cal = y_prob
            
        best_f1, best_t = 0.0, 0.5
        for t in threshold_grid:
            pred = (y_cal >= t).astype(int)
            tp = ((pred == 1) & (y_true == 1)).sum()
            fp = ((pred == 1) & (y_true == 0)).sum()
            fn = ((pred == 0) & (y_true == 1)).sum()
            prec = tp / (tp + fp + 1e-8)
            rec = tp / (tp + fn + 1e-8)
            f1 = 2 * prec * rec / (prec + rec + 1e-8)
            if f1 > best_f1:
                best_f1, best_t = f1, t
        thresholds[c] = best_t
        n_calibrated += 1
        
    return thresholds


def apply_per_class_thresholds(scores, thresholds):
    """Adjusts scores based on calibrated thresholds so that the threshold lies at exactly 0.5."""
    C = scores.shape[1]
    scaled = np.copy(scores)
    for c in range(C):
        t = thresholds[c]
        above = scores[:, c] > t
        scaled[above, c] = 0.5 + 0.5 * (scores[above, c] - t) / (1 - t + 1e-8)
        scaled[~above, c] = 0.5 * scores[~above, c] / (t + 1e-8)
    return np.clip(scaled, 0.0, 1.0)
