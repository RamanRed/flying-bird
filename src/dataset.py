import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset
import torchaudio

from src.config import CFG

# ── GPU MEL-SPECTROGRAM TRANSFORM ───────────────────────────────────────────

class MelSpecTransform(nn.Module):
    """Computes Mel-spectrograms and logs amplitude on GPU for speed."""
    def __init__(self):
        super().__init__()
        self.mel_spec = torchaudio.transforms.MelSpectrogram(
            sample_rate=CFG["sr"],
            n_fft=CFG["n_fft"],
            hop_length=CFG["hop_length"],
            n_mels=CFG["n_mels"],
            f_min=CFG["fmin"],
            f_max=CFG["fmax"],
            power=2.0,
        )
        self.db_transform = torchaudio.transforms.AmplitudeToDB(top_db=CFG["top_db"])

    def forward(self, waveform):
        # waveform shape: (B, 1, samples) or (B, samples)
        return self.db_transform(self.mel_spec(waveform))


# ── GPU SPECAUGMENT MASKING ──────────────────────────────────────────────────

class SpecAugment(nn.Module):
    """Applies frequency and time masking to Mel-spectrogram blocks on GPU."""
    def __init__(self):
        super().__init__()
        self.freq_mask = torchaudio.transforms.FrequencyMasking(
            freq_mask_param=CFG["sed"]["freq_mask_param"]
        )
        self.time_mask = torchaudio.transforms.TimeMasking(
            time_mask_param=CFG["sed"]["time_mask_param"]
        )
        self.num_freq = CFG["sed"]["num_freq_masks"]
        self.num_time = CFG["sed"]["num_time_masks"]

    def forward(self, mel):
        for _ in range(self.num_freq):
            mel = self.freq_mask(mel)
        for _ in range(self.num_time):
            mel = self.time_mask(mel)
        return mel


# ── WAVEFORM AUGMENTATIONS ──────────────────────────────────────────────────

def apply_aug(w):
    """Applies randomized gain jitter and additive Gaussian noise at specified SNR."""
    aug_cfg = CFG["sed"]
    if np.random.random() < aug_cfg["aug_prob"]:
        # Gain jitter
        gain_db = np.random.uniform(*aug_cfg["aug_gain_db_range"])
        w = w * (10 ** (gain_db / 20.0))
        
    if np.random.random() < aug_cfg["aug_prob"]:
        # Additive Gaussian Noise based on signal power
        signal_power = (w ** 2).mean()
        if signal_power > 1e-10:
            snr_db = np.random.uniform(*aug_cfg["aug_noise_snr_db_range"])
            noise_std = np.sqrt(signal_power / (10 ** (snr_db / 10.0)))
            w = w + np.random.randn(*w.shape).astype(w.dtype) * noise_std
    return w


def extract_chunk_np(waveform, start_sample, n_samples):
    """Extracts a segment of the waveform, left-padding if the recording is short."""
    total = len(waveform)
    if total <= n_samples:
        return np.pad(waveform, (n_samples - total, 0))
    end = start_sample + n_samples
    if end > total:
        start_sample = max(0, total - n_samples)
    return waveform[start_sample:start_sample + n_samples]


# ── LRU LOAD CACHE FOR AUDIO ────────────────────────────────────────────────

_FOCAL_CACHE = {}
def load_focal_cached(cache_file, cache_dir):
    """Loads focal waveform cache with simple LRU evictions."""
    path = cache_dir / cache_file
    if path in _FOCAL_CACHE:
        return _FOCAL_CACHE[path]
    if not path.exists():
        return None
    # Cached .npy or standard loaded PyTorch tensors
    try:
        waveform_int16 = torch.load(path, map_location="cpu")
        waveform = waveform_int16.float().numpy() / 32767.0
    except Exception:
        # Fallback if saved as direct float32 numpy arrays
        waveform = np.load(path)
    
    if len(_FOCAL_CACHE) >= 1500:
        _FOCAL_CACHE.pop(next(iter(_FOCAL_CACHE)))
    _FOCAL_CACHE[path] = waveform
    return waveform


_SC_CACHE = {}
def load_sc_cached(cache_file, cache_dir):
    """Loads soundscape waveform cache with simple LRU evictions."""
    path = cache_dir / cache_file
    if path in _SC_CACHE:
        return _SC_CACHE[path]
    if not path.exists():
        return None
    try:
        waveform_int16 = torch.load(path, map_location="cpu")
        waveform = waveform_int16.float().numpy() / 32767.0
    except Exception:
        waveform = np.load(path)
        
    if len(_SC_CACHE) >= 200:
        _SC_CACHE.pop(next(iter(_SC_CACHE)))
    _SC_CACHE[path] = waveform
    return waveform


# ── FOCAL RECORDINGS DATASET ────────────────────────────────────────────────

class FocalDS(Dataset):
    """Focal audio dataset supporting Focal-Focal & Focal-Soundscape MixUp."""
    def __init__(self, df, label2idx, cache_dir, secondary_lookup=None,
                 sc_mixup_sources=None, fold_k=None, aug=False):
        self.df = df.reset_index(drop=True)
        self.label2idx = label2idx
        self.cache_dir = cache_dir
        self.secondary_lookup = secondary_lookup
        self.sc_mixup_sources = sc_mixup_sources  # Tuple of (cache_dir, meta_df, Y_SC)
        self.fold_k = fold_k
        self.aug = aug
        self.num_classes = len(label2idx)
        self.train_samples = CFG["sr"] * CFG["train_duration"]

    def __len__(self):
        return len(self.df)

    def _load_chunk(self, row):
        w = load_focal_cached(row["cache_file"], self.cache_dir)
        if w is None:
            return None, None
        
        if self.aug:
            start = np.random.randint(0, max(1, len(w) - self.train_samples + 1)) if len(w) > self.train_samples else 0
        else:
            start = int(row.get("start_sec", 0)) * CFG["sr"]
            
        chunk = extract_chunk_np(w, start, self.train_samples)
        
        # Build multi-label vector
        lbl = np.zeros(self.num_classes, dtype=np.float32)
        primary = str(row["primary_label"])
        if primary in self.label2idx:
            lbl[self.label2idx[primary]] = 1.0
            
        if self.secondary_lookup is not None and "original_idx" in self.df.columns:
            orig_idx = int(row["original_idx"])
            for sec in self.secondary_lookup.get(orig_idx, []):
                if sec in self.label2idx:
                    lbl[self.label2idx[sec]] = 1.0
        return chunk, lbl

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        ch1, lb1 = self._load_chunk(row)
        if ch1 is None:
            return (torch.zeros(1, self.train_samples), torch.zeros(self.num_classes),
                    torch.ones(self.num_classes), torch.ones(self.num_classes), "focal_missing")

        sed_cfg = CFG["sed"]

        # 1. Focal-Focal MixUp
        if sed_cfg["use_focal_mixup"] and self.aug and np.random.random() < sed_cfg["mixup_prob"]:
            ch2 = None
            for _ in range(3):  # try multiple times to find valid mixup clip
                j = np.random.randint(len(self.df))
                ch2, lb2 = self._load_chunk(self.df.iloc[j])
                if ch2 is not None:
                    break
            if ch2 is not None:
                lam = np.random.beta(sed_cfg["mixup_alpha"], sed_cfg["mixup_alpha"])
                ch_mix = (lam * ch1 + (1.0 - lam) * ch2).astype(np.float32)
                if self.aug:
                    ch_mix = apply_aug(ch_mix)
                lb = np.maximum(lb1, lb2) if sed_cfg["mixup_hard"] else (lam * lb1 + (1.0 - lam) * lb2)
                return (torch.from_numpy(ch_mix).unsqueeze(0), torch.from_numpy(lb),
                        torch.ones(self.num_classes), torch.ones(self.num_classes), "focal")

        # 2. Focal-Soundscape MixUp (embedding focal in real background soundscapes)
        if (sed_cfg["use_focal_sc_mixup"] and self.aug and self.sc_mixup_sources 
                and np.random.random() < sed_cfg["focal_sc_mixup_prob"]):
            src_idx = np.random.randint(len(self.sc_mixup_sources))
            cache_dir_sc, meta_sc, Y_SC = self.sc_mixup_sources[src_idx]
            eligible = meta_sc[meta_sc["fold"] != self.fold_k] if self.fold_k is not None else meta_sc
            if len(eligible) > 0:
                sc_row = eligible.iloc[np.random.randint(len(eligible))]
                sc_wav = load_sc_cached(sc_row["cache_file"], cache_dir_sc)
                if sc_wav is not None and len(sc_wav) >= self.train_samples:
                    sc_chunk = extract_chunk_np(sc_wav, int(sc_row["start_sec"]) * CFG["sr"], self.train_samples)
                    lam = np.random.beta(sed_cfg["focal_sc_mixup_alpha"], sed_cfg["focal_sc_mixup_alpha"])
                    ch_mix = (lam * ch1 + (1.0 - lam) * sc_chunk).astype(np.float32)
                    if self.aug:
                        ch_mix = apply_aug(ch_mix)
                    lb_sc = Y_SC[int(sc_row["label_idx"])].astype(np.float32)
                    lb = np.maximum(lb1, lb_sc) if sed_cfg["mixup_hard"] else (lam * lb1 + (1.0 - lam) * lb_sc)
                    return (torch.from_numpy(ch_mix).unsqueeze(0), torch.from_numpy(lb),
                            torch.ones(self.num_classes), torch.ones(self.num_classes), "focal")

        # 3. Standard focal output with augmentations
        if self.aug:
            ch1 = apply_aug(ch1)
        return (torch.from_numpy(ch1.astype(np.float32)).unsqueeze(0),
                torch.from_numpy(lb1),
                torch.ones(self.num_classes), torch.ones(self.num_classes), "focal")


# ── SOUNDSCAPES DATASET ─────────────────────────────────────────────────────

class ScDS(Dataset):
    """Soundscape window dataset for training or evaluation."""
    def __init__(self, Y, sc_df, cache_dir, aug=False):
        self.Y = Y
        self.df = sc_df.reset_index(drop=True)
        self.cache_dir = cache_dir
        self.aug = aug
        self.train_samples = CFG["sr"] * CFG["train_duration"]
        self.num_classes = Y.shape[1]

    def __len__(self):
        return len(self.Y)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        wav_full = load_sc_cached(row.get("cache_file"), self.cache_dir) if row.get("cache_file") else None
        if wav_full is None:
            chunk_t = torch.zeros(1, self.train_samples)
        else:
            chunk = extract_chunk_np(wav_full, int(row["start_sec"]) * CFG["sr"], self.train_samples)
            if self.aug:
                chunk = apply_aug(chunk)
            chunk_t = torch.from_numpy(chunk.astype(np.float32)).unsqueeze(0)
        return (chunk_t, torch.from_numpy(self.Y[idx].astype(np.float32)),
                torch.ones(self.num_classes), torch.ones(self.num_classes), "sc")


# ── MULTI-SOURCE BATCH SAMPLER ──────────────────────────────────────────────

class MixSamp(torch.utils.data.Sampler):
    """Sampler that strictly enforces proportional representation (e.g. 90% focal / 10% sc) per batch."""
    def __init__(self, sizes, names, shares, batch_size, n_steps, seed=42):
        self.sizes = sizes
        self.names = names
        self.bs = batch_size
        self.nst = n_steps
        self.rng = np.random.default_rng(seed)
        
        # Calculate samples per source in a batch
        per_src = [max(1, int(round(batch_size * shares.get(n, 0.0)))) for n in names]
        total = sum(per_src)
        if total != batch_size:
            per_src[int(np.argmax(per_src))] += (batch_size - total)
        self.per_src = per_src
        
        # Precompute offset limits for concatenated datasets
        self.offsets = [0]
        for s in sizes[:-1]:
            self.offsets.append(self.offsets[-1] + s)

    def __len__(self):
        return self.nst

    def __iter__(self):
        for _ in range(self.nst):
            batch = []
            for off, size, n_needed in zip(self.offsets, self.sizes, self.per_src):
                if n_needed <= 0 or size <= 0:
                    continue
                idxs = self.rng.integers(0, size, size=n_needed)
                batch.extend([off + int(i) for i in idxs])
            self.rng.shuffle(batch)
            yield batch


# ── COLLATOR HELPERS ────────────────────────────────────────────────────────

def collate_fn_multisource(batch):
    """Custom collator that packages sources along with metadata streams."""
    return (
        torch.stack([b[0] for b in batch]),  # waveforms (B, 1, samples)
        torch.stack([b[1] for b in batch]),  # labels (B, classes)
        torch.stack([b[2] for b in batch]),  # pos weights placeholder
        torch.stack([b[3] for b in batch]),  # validation weight placeholder
        [b[4] for b in batch]                # list of source strings ("focal", "sc")
    )


def compute_sample_weights(sources):
    """Computes source-specific loss scaling weights."""
    sw_cfg = CFG["sed"]["source_weights"]
    return torch.tensor([sw_cfg.get(s, 0.0) for s in sources], dtype=torch.float32)
