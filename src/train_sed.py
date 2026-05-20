import os
import gc
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, ConcatDataset
from torch.cuda.amp import GradScaler, autocast
from sklearn.model_selection import StratifiedKFold, GroupKFold
import onnxruntime as ort

from src.config import CFG
from src.dataset import (
    FocalDS, ScDS, MixSamp, MelSpecTransform, SpecAugment,
    collate_fn_multisource, compute_sample_weights,
    load_sc_cached, extract_chunk_np,
)
from src.models.sed import BirdSEDModel, GeMFreqPool


# ── PERCH TEACHER ONNX WRAPPER ───────────────────────────────────────────────

class PerchTeacher:
    """Wrapper around Google's Perch v2 ONNX model for teacher embeddings."""
    def __init__(self, onnx_path, device_str="cuda"):
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device_str == "cuda" else ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(onnx_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self._embed_idx = None
        for i, o in enumerate(self.session.get_outputs()):
            if o.shape and o.shape[-1] == CFG["sed"]["perch_embed_dim"]:
                self._embed_idx = i
                break
        if self._embed_idx is None:
            self._embed_idx = 1
        print(f"Perch ONNX loaded: embed_idx={self._embed_idx}")

    @torch.no_grad()
    def embed(self, waveforms_5s):
        wav_np = waveforms_5s.cpu().numpy()
        results = self.session.run(None, {self.input_name: wav_np})
        return torch.from_numpy(results[self._embed_idx]).float()


# ── EVALUATION ───────────────────────────────────────────────────────────────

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


def _safe_macro_auc(y_true, y_pred, class_indices=None):
    from sklearn.metrics import roc_auc_score
    if y_true.shape[0] == 0:
        return 0.5
    if class_indices is not None:
        if len(class_indices) == 0:
            return 0.5
        y_true = y_true[:, class_indices]
        y_pred = y_pred[:, class_indices]
    pos = y_true.sum(axis=0)
    keep = (pos > 0) & (pos < y_true.shape[0])
    if keep.sum() == 0:
        return 0.5
    return roc_auc_score(y_true[:, keep], y_pred[:, keep], average="macro")


def compute_macro_auc(y_true, y_pred, mask=None, class_mask=None):
    if mask is not None:
        y_true, y_pred = y_true[mask], y_pred[mask]
    class_indices = np.where(class_mask)[0] if class_mask is not None else None
    auc = _safe_macro_auc(y_true, y_pred, class_indices)
    return auc, auc


def full_eval(y_true, y_score, non_s22_mask, taxon_masks):
    macro_all = _safe_macro_auc(y_true, y_score)
    ns_y = y_true[non_s22_mask] if len(non_s22_mask) else y_true[:0]
    ns_s = y_score[non_s22_mask] if len(non_s22_mask) else y_score[:0]
    res = {"macro_auc_all": macro_all, "non_s22_macro": _safe_macro_auc(ns_y, ns_s)}
    for name, tmask in taxon_masks.items():
        res[f"non_s22_{name}"] = _safe_macro_auc(ns_y, ns_s, tmask)
    return res


# ── ONNX EXPORT WRAPPER ──────────────────────────────────────────────────────

class SEDExportWrapper(nn.Module):
    """ONNX-stable export wrapper. Remaps Linear to Conv1d for stable tracing."""
    def __init__(self, backbone_name, num_classes, backbone_dim, hidden_dim=512):
        super().__init__()
        import timm
        self.backbone = timm.create_model(
            backbone_name, pretrained=False, in_chans=1,
            num_classes=0, global_pool="", drop_path_rate=0.1,
        )
        self.gem_freq = GeMFreqPool(p_init=3.0)
        self.dense_drop1 = nn.Dropout(0.25)
        self.dense_conv = nn.Conv1d(backbone_dim, hidden_dim, 1)
        self.dense_relu = nn.ReLU(inplace=True)
        self.dense_drop2 = nn.Dropout(0.5)
        self.att = nn.Conv1d(hidden_dim, num_classes, 1)
        self.cla = nn.Conv1d(hidden_dim, num_classes, 1)

    def forward(self, mel):
        h = self.backbone(mel)
        h = self.gem_freq(h)
        h = self.dense_drop1(h)
        h = self.dense_conv(h)
        h = self.dense_relu(h)
        h = self.dense_drop2(h)
        norm_att = torch.softmax(torch.tanh(self.att(h)), dim=-1)
        framewise = self.cla(h)
        clip = torch.sum(norm_att * framewise, dim=2)
        return clip, framewise.permute(0, 2, 1)


def load_and_remap_state(export_model, trained_state):
    remap = {}
    for k, v in trained_state.items():
        if k.startswith("distill_head."):
            continue
        if k == "dense.1.weight":
            remap["dense_conv.weight"] = v.unsqueeze(-1)
        elif k == "dense.1.bias":
            remap["dense_conv.bias"] = v
        else:
            remap[k] = v
    export_model.load_state_dict(remap, strict=False)


# ── MAIN TRAINING FUNCTION ───────────────────────────────────────────────────

def run_train_sed():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training SED on: {device}")

    comp_dir = CFG["comp_dir"]
    waveform_cache_dir = CFG["waveform_cache_dir"]
    out_dir = CFG["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    NUM_CLASSES = CFG["num_classes"]
    SR = CFG["sr"]
    N_FOLDS = CFG["sed"]["n_folds"]
    SEED = CFG["seed"]
    VAL_SAMPLES = SR * CFG["val_duration"]
    BACKBONE_NAME = CFG["sed"]["backbone"]

    # ── Load metadata ──
    sample_sub = pd.read_csv(comp_dir / "sample_submission.csv")
    PRIMARY_LABELS = sample_sub.columns[1:].tolist()
    LABEL2IDX = {label: idx for idx, label in enumerate(PRIMARY_LABELS)}

    taxonomy = pd.read_csv(comp_dir / "taxonomy.csv")
    label_to_taxon = dict(zip(taxonomy["primary_label"].astype(str), taxonomy["class_name"].astype(str)))
    TAXON_MASKS = {
        t: np.array([i for i, l in enumerate(PRIMARY_LABELS) if label_to_taxon.get(l, "") == t])
        for t in ["Aves", "Amphibia", "Insecta", "Mammalia", "Reptilia"]
    }

    # Focal recordings
    audio_cache_meta = pd.read_csv(waveform_cache_dir / "audio_cache_meta.csv")
    train_df = pd.read_csv(comp_dir / "train.csv")
    audio_cache_meta = audio_cache_meta.merge(
        train_df[["filename", "secondary_labels"]], on="filename", how="left"
    )
    audio_cache_meta = audio_cache_meta[
        audio_cache_meta["primary_label"].isin(LABEL2IDX)
    ].reset_index(drop=True)
    print(f"Focal audio cache: {len(audio_cache_meta)} entries")

    # Soundscape windows
    sc_cache_meta = pd.read_csv(waveform_cache_dir / "soundscape_cache_meta.csv")
    sc_cache_meta["label_list"] = sc_cache_meta["label_list"].apply(
        lambda x: x.split(";") if isinstance(x, str) else []
    )
    # Merge cache_file from soundscape_file_meta
    sc_file_meta = pd.read_csv(waveform_cache_dir / "soundscape_file_meta.csv")
    sc_file_dict = dict(zip(sc_file_meta["filename"], sc_file_meta["cache_file"]))
    sc_cache_meta["cache_file"] = sc_cache_meta["filename"].map(sc_file_dict)
    print(f"Soundscape cache: {len(sc_cache_meta)} windows")

    # Build Y_SC from ground truth labels
    sc_labels_raw = pd.read_csv(comp_dir / "train_soundscapes_labels.csv").drop_duplicates()
    sc_labels_raw["start_sec"] = sc_labels_raw["start"].apply(segment_start_to_seconds).astype(int)
    supervised_sc_files = set(sc_labels_raw["filename"].astype(str).unique())
    supervised_sc_mask = sc_cache_meta["filename"].astype(str).isin(supervised_sc_files).values

    Y_SC = np.zeros((len(sc_cache_meta), NUM_CLASSES), dtype=np.float32)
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

    labeled_sc_mask = Y_SC.sum(axis=1) > 0
    print(f"Soundscape supervision: {int(supervised_sc_mask.sum())}/{len(Y_SC)} windows from labeled files, "
          f"{int(labeled_sc_mask.sum())} positive windows, {int(Y_SC.sum())} positives, "
          f"{int((Y_SC.sum(axis=0) > 0).sum())} species")

    non_s22_mask_sc = sc_cache_meta["site"].values != "S22"

    # ── Fold assignment ──
    # Focal: StratifiedKFold
    audio_for_split = audio_cache_meta.drop_duplicates("original_idx").reset_index(drop=True)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    audio_for_split["fold"] = -1
    for fold, (_, val_idx) in enumerate(skf.split(audio_for_split, audio_for_split["primary_label"])):
        audio_for_split.loc[val_idx, "fold"] = fold
    audio_cache_meta = audio_cache_meta.merge(
        audio_for_split[["original_idx", "fold"]], on="original_idx", how="left"
    )

    # Soundscape: GroupKFold by file
    sc_files = sc_cache_meta[["filename", "site"]].drop_duplicates().reset_index(drop=True)
    gkf = GroupKFold(n_splits=N_FOLDS)
    sc_files["fold"] = -1
    for fold, (_, val_idx) in enumerate(gkf.split(sc_files, groups=sc_files["filename"])):
        sc_files.loc[sc_files.index[val_idx], "fold"] = fold
    file_to_fold = dict(zip(sc_files["filename"], sc_files["fold"]))
    sc_cache_meta["fold"] = sc_cache_meta["filename"].map(file_to_fold).fillna(-1).astype(int)

    # ── Upsample rare species ──
    MIN_SAMPLE = CFG["sed"]["min_samples_per_class"]
    counts = audio_cache_meta["primary_label"].value_counts()
    rare_species = counts[counts < MIN_SAMPLE].index
    extra_rows = []
    for sp in rare_species:
        sp_rows = audio_cache_meta[audio_cache_meta["primary_label"] == sp]
        n_copies = int(np.ceil(MIN_SAMPLE / len(sp_rows))) - 1
        for _ in range(n_copies):
            extra_rows.append(sp_rows)
    if extra_rows:
        audio_cache_meta = pd.concat([audio_cache_meta] + extra_rows, ignore_index=True)
    print(f"Upsampled {len(rare_species)} rare species: {len(audio_cache_meta)} total")

    # ── Secondary labels ──
    focal_secondary_labels = {}
    for idx, row in audio_cache_meta.iterrows():
        sec = row.get("secondary_labels", "")
        if pd.isna(sec) or sec in ("", "[]"):
            continue
        try:
            sec_list = eval(sec) if isinstance(sec, str) else []
        except:
            continue
        valid = [s for s in sec_list if s in LABEL2IDX]
        if valid:
            focal_secondary_labels[int(row["original_idx"])] = valid
    print(f"Focal secondary labels: {len(focal_secondary_labels)} files")

    # ── Build soundscape MixUp pool (labeled windows only) ──
    sc_mixup_sources = []
    _labeled_rows = []
    for i in range(len(sc_cache_meta)):
        row = sc_cache_meta.iloc[i]
        if Y_SC[i].sum() > 0:
            cf = sc_file_dict.get(row["filename"])
            if cf is not None:
                _labeled_rows.append({
                    "filename": row["filename"],
                    "start_sec": int(row["start_sec"]),
                    "cache_file": cf,
                    "label_idx": i,
                    "fold": int(row.get("fold", -1)),
                })
    if _labeled_rows:
        _labeled_meta = pd.DataFrame(_labeled_rows)
        sc_mixup_sources.append((waveform_cache_dir, _labeled_meta, Y_SC))
        print(f"SC MixUp pool: {len(_labeled_meta)} labeled windows")

    # ── Helper functions ──
    def _load_val_waveforms(val_sc_df):
        wavs = []
        for _, row in val_sc_df.iterrows():
            cf = sc_file_dict.get(row["filename"])
            if cf is not None:
                w = load_sc_cached(cf, waveform_cache_dir)
                if w is not None:
                    chunk = extract_chunk_np(w, int(row["start_sec"]) * SR, VAL_SAMPLES)
                    wavs.append(torch.from_numpy(chunk.astype(np.float32)).unsqueeze(0))
                else:
                    wavs.append(torch.zeros(1, VAL_SAMPLES))
            else:
                wavs.append(torch.zeros(1, VAL_SAMPLES))
        return wavs

    def _predict_from_waveforms(model, mel_transform, wav_list, batch_size=64):
        model.eval()
        preds_clip, preds_fmax, preds_blend = [], [], []
        with torch.no_grad():
            for s in range(0, len(wav_list), batch_size):
                batch = torch.stack(wav_list[s:s+batch_size]).to(device)
                mel = mel_transform(batch)
                B = mel.size(0)
                for i in range(B):
                    mel[i] = (mel[i] - mel[i].mean()) / (mel[i].std() + 1e-6)
                with autocast():
                    clip_logits, framewise = model(mel, return_framewise=True)
                    frame_max = framewise.max(dim=1).values
                    p_clip = torch.sigmoid(clip_logits).cpu().numpy()
                    p_fmax = torch.sigmoid(frame_max).cpu().numpy()
                    p_blend = 0.5 * p_clip + 0.5 * p_fmax
                preds_clip.append(p_clip)
                preds_fmax.append(p_fmax)
                preds_blend.append(p_blend)
        return {
            "clip": np.concatenate(preds_clip),
            "fmax": np.concatenate(preds_fmax),
            "blend": np.concatenate(preds_blend),
        }

    # ── Fold training ──
    oof_ns22 = np.full((len(sc_cache_meta), NUM_CLASSES), np.nan, dtype=np.float32)

    for fold_k in range(N_FOLDS):
        print(f"\n{'='*60}")
        print(f"FOLD {fold_k}")
        print(f"{'='*60}")

        vm = sc_cache_meta["fold"].values == fold_k
        val_mask = vm & supervised_sc_mask
        Y_val = Y_SC[val_mask]
        ns22_val = non_s22_mask_sc[val_mask]
        val_sc_df = sc_cache_meta[val_mask].reset_index(drop=True)
        if len(val_sc_df) == 0:
            print("  Skipping fold: no supervised soundscape validation windows")
            continue

        # Build training datasets
        fds = FocalDS(
            audio_cache_meta[audio_cache_meta["fold"] != fold_k],
            LABEL2IDX, waveform_cache_dir,
            secondary_lookup=focal_secondary_labels,
            sc_mixup_sources=sc_mixup_sources if CFG["sed"]["use_focal_sc_mixup"] else None,
            fold_k=fold_k, aug=True,
        )
        train_sc_mask = (~vm) & supervised_sc_mask
        sc_train_df = sc_cache_meta[train_sc_mask].reset_index(drop=True)
        Y_tr = Y_SC[train_sc_mask]
        sds = ScDS(Y_tr, sc_train_df, waveform_cache_dir, aug=True)

        mds = ConcatDataset([fds, sds])
        sizes = [len(fds), len(sds)]
        names = ["focal", "sc"]
        nst = max(100, int(sum(sizes) / CFG["sed"]["batch_size"]))
        print(f"  Streams: focal={sizes[0]}, sc={sizes[1]}, steps/ep={nst}")

        m = BirdSEDModel(num_classes=NUM_CLASSES).to(device)
        mel_transform = MelSpecTransform().to(device)
        spec_augment = SpecAugment().to(device)

        perch_teacher = None
        if CFG["sed"]["use_perch_distill"]:
            if CFG["perch_onnx_path"].exists():
                perch_teacher = PerchTeacher(
                    CFG["perch_onnx_path"],
                    "cuda" if torch.cuda.is_available() else "cpu",
                )

        opt = torch.optim.AdamW(m.parameters(), lr=CFG["sed"]["lr"], weight_decay=CFG["sed"]["weight_decay"])
        scaler = GradScaler()
        warmup_steps = nst * CFG["sed"]["warmup_epochs"]
        total_steps = nst * CFG["sed"]["epochs"]
        if warmup_steps > 0:
            warmup_sched = torch.optim.lr_scheduler.LinearLR(opt, start_factor=1/25, end_factor=1.0, total_iters=warmup_steps)
            cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps - warmup_steps), eta_min=1e-6)
            sch = torch.optim.lr_scheduler.SequentialLR(opt, schedulers=[warmup_sched, cosine_sched], milestones=[warmup_steps])
        else:
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=1e-6)

        best_ns22, best_state = -1.0, None
        val_wavs = _load_val_waveforms(val_sc_df)

        for ep in range(CFG["sed"]["epochs"]):
            m.train()
            smp = MixSamp(sizes, names, CFG["sed"]["shares"], CFG["sed"]["batch_size"], nst, seed=SEED + ep)
            tl = DataLoader(mds, batch_sampler=smp, collate_fn=collate_fn_multisource, num_workers=0, pin_memory=True)
            el, nb = 0.0, 0
            t0 = time.time()

            for wav, lb, wt, mk, sr in tl:
                wav, lb, wt, mk = wav.to(device), lb.to(device), wt.to(device), mk.to(device)
                sw = compute_sample_weights(sr).to(device)

                with torch.no_grad():
                    mel = mel_transform(wav)
                    for i in range(mel.size(0)):
                        mel[i] = (mel[i] - mel[i].mean()) / (mel[i].std() + 1e-6)
                    mel = spec_augment(mel)

                with autocast():
                    if perch_teacher is not None:
                        clip_logits, framewise, distill_emb = m(mel, return_framewise=True, return_distill=True)
                    else:
                        clip_logits, framewise = m(mel, return_framewise=True)

                    frame_max_logits = framewise.max(dim=1).values
                    bce_clip = F.binary_cross_entropy_with_logits(clip_logits, lb, reduction="none")
                    bce_frame = F.binary_cross_entropy_with_logits(frame_max_logits, lb, reduction="none")
                    bce = 0.5 * bce_clip + 0.5 * bce_frame
                    ps = (bce * wt * mk).sum(1) / (mk.sum(1) + 1e-8)
                    cls_loss = (ps * sw).mean()

                    if perch_teacher is not None:
                        with torch.no_grad():
                            wav_5s = wav.squeeze(1)
                            N = wav_5s.shape[1]
                            if N > 160000:
                                start = (N - 160000) // 2
                                wav_5s = wav_5s[:, start:start + 160000]
                            elif N < 160000:
                                wav_5s = F.pad(wav_5s, (0, 160000 - N))
                            perch_emb = perch_teacher.embed(wav_5s).to(device)
                        distill_loss = F.mse_loss(distill_emb, perch_emb)
                        loss = cls_loss + CFG["sed"]["alpha_distill"] * distill_loss
                    else:
                        loss = cls_loss

                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sch.step()
                el += loss.item()
                nb += 1

            # Validation
            val_preds_dict = _predict_from_waveforms(m, mel_transform, val_wavs)
            val_preds = val_preds_dict["blend"]
            r = full_eval(Y_val, val_preds, ns22_val, TAXON_MASKS)

            print(f"  Ep{ep:02d}: loss={el/nb:.4f} lr={opt.param_groups[0]['lr']:.1e} | "
                  f"ns22={r['non_s22_macro']:.4f} Av={r['non_s22_Aves']:.4f} Am={r['non_s22_Amphibia']:.4f} "
                  f"[{time.time()-t0:.0f}s]")

            if r["non_s22_macro"] > best_ns22:
                best_ns22 = r["non_s22_macro"]
                best_state = {k: v.cpu().clone() for k, v in m.state_dict().items()}

        # Save checkpoint & OOF predictions
        if best_state is not None:
            torch.save(best_state, out_dir / f"fold{fold_k}_best_ns22.pt")
            m.load_state_dict(best_state, strict=False)
            oof_ns22[val_mask] = _predict_from_waveforms(m, mel_transform, val_wavs)["blend"]

            # ONNX Export
            m.eval()
            export_model = SEDExportWrapper(BACKBONE_NAME, NUM_CLASSES, m.backbone_dim).to(device)
            load_and_remap_state(export_model, best_state)
            export_model.eval()

            INF_N_FRAMES = VAL_SAMPLES // CFG["hop_length"] + 1
            dummy_mel = torch.randn(1, 1, CFG["n_mels"], INF_N_FRAMES).to(device)
            onnx_path = out_dir / f"sed_fold{fold_k}.onnx"
            torch.onnx.export(
                export_model, dummy_mel, str(onnx_path),
                input_names=["mel"],
                output_names=["clip_logits", "framewise_logits"],
                dynamic_axes={"mel": {0: "batch"}, "clip_logits": {0: "batch"}, "framewise_logits": {0: "batch"}},
                opset_version=17,
            )
            # Verify
            _sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            _onnx_out = _sess.run(None, {"mel": dummy_mel.cpu().numpy()})
            with torch.no_grad():
                _ref_clip, _ref_frame = export_model(dummy_mel)
            _diff = np.abs(_ref_clip.cpu().numpy() - _onnx_out[0]).max()
            print(f"  ONNX verify: max|diff|={_diff:.3e}")
            assert _diff < 1e-3, f"ONNX export diverged: {_diff}"
            del _sess
            print(f"  Exported {onnx_path.name} ({onnx_path.stat().st_size / 1e6:.1f} MB)")
            del export_model

        del m, perch_teacher
        torch.cuda.empty_cache()
        gc.collect()

    # OOF evaluation summary
    has = ~np.isnan(oof_ns22[:, 0])
    if has.sum() > 0:
        r_all = full_eval(Y_SC[has], oof_ns22[has], non_s22_mask_sc[has], TAXON_MASKS)
        print(f"\nOOF macro AUC (all): {r_all['macro_auc_all']:.4f}")
        print(f"OOF macro AUC (non-S22): {r_all['non_s22_macro']:.4f}")


if __name__ == "__main__":
    run_train_sed()
