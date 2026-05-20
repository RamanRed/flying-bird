import torch
import torch.nn as nn
import timm
from src.config import CFG

class GeMFreqPool(nn.Module):
    """Generalized Mean pooling over the frequency axis.
    Learnable p starts at 3.0 (sharper than mean, softer than max),
    enabling the model to dynamically focus on active frequency bands.
    """
    def __init__(self, p_init=3.0, eps=1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.tensor(float(p_init)))
        self.eps = eps

    def forward(self, x):
        # x shape: (B, C, F, T)
        p = self.p.clamp(min=1.0)
        x = x.clamp(min=self.eps).pow(p)
        x = x.mean(dim=2)  # pooling over frequency (dim=2)
        return x.pow(1.0 / p)  # shape: (B, C, T)


class DistillHead(nn.Module):
    """Projects backbone feature maps to Perch's 1536-dimensional embedding space.
    Uses global average pooling (GAP) over frequency and time, followed by a linear projection.
    """
    def __init__(self, backbone_dim, embed_dim=1536):
        super().__init__()
        self.proj = nn.Linear(backbone_dim, embed_dim)

    def forward(self, feature_map):
        # feature_map shape: (B, C, F, T)
        gap = feature_map.mean(dim=[2, 3])  # pool over frequency and time
        return self.proj(gap)  # shape: (B, embed_dim)


class BirdSEDModel(nn.Module):
    """Sound Event Detection (SED) model with 1st-place-inspired design:
    - tf_efficientnet_b0 backbone for premium feature extraction.
    - Generalized Mean (GeM) pooling over frequency.
    - Dense bottleneck with dropout for robust representation.
    - Multi-label frame-level attention head to extract clip-level logits.
    - Stop-gradient Perch distillation branch to guide backbone training.
    """
    def __init__(self, backbone_name=CFG["sed"]["backbone"], num_classes=CFG["num_classes"],
                 drop_path_rate=0.1, hidden_dim=512):
        super().__init__()
        self.backbone = timm.create_model(
            backbone_name, pretrained=True, in_chans=1,
            num_classes=0, global_pool="", drop_path_rate=drop_path_rate,
        )
        
        # Calculate backbone channel dimension dynamically
        with torch.no_grad():
            dummy = torch.randn(1, 1, CFG["n_mels"], 313)  # dummy spectrogram
            feat = self.backbone(dummy)
            self.backbone_dim = feat.shape[1]

        self.gem_freq = GeMFreqPool(p_init=3.0)
        self.dense = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(self.backbone_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
        )
        
        self.att = nn.Conv1d(hidden_dim, num_classes, kernel_size=1, bias=True)
        self.cla = nn.Conv1d(hidden_dim, num_classes, kernel_size=1, bias=True)
        
        nn.init.xavier_uniform_(self.att.weight)
        nn.init.xavier_uniform_(self.cla.weight)
        self.att.bias.data.fill_(0.)
        self.cla.bias.data.fill_(0.)
        
        if CFG["sed"]["use_perch_distill"]:
            self.distill_head = DistillHead(self.backbone_dim, CFG["sed"]["perch_embed_dim"])

    def forward(self, x, return_framewise=False, return_distill=False):
        h = self.backbone(x)
        distill_emb = None
        if return_distill and hasattr(self, 'distill_head'):
            distill_emb = self.distill_head(h)

        # Classification loss should update the backbone; the distillation head is an
        # auxiliary objective, not a replacement for species supervision.
        h_cls = h

        h_cls = self.gem_freq(h_cls)            # (B, C, T)
        h_cls = h_cls.permute(0, 2, 1)          # (B, T, C)
        h_cls = self.dense(h_cls)               # (B, T, hidden_dim)
        h_cls = h_cls.permute(0, 2, 1)          # (B, hidden_dim, T)

        # Frame attention pooling
        norm_att = torch.softmax(torch.tanh(self.att(h_cls)), dim=-1)
        framewise_logits = self.cla(h_cls)
        clip_logits = torch.sum(norm_att * framewise_logits, dim=2)

        fw = framewise_logits.permute(0, 2, 1) if return_framewise else None
        
        if return_framewise and return_distill:
            return clip_logits, fw, distill_emb
        elif return_framewise:
            return clip_logits, fw
        elif return_distill:
            return clip_logits, distill_emb
        return clip_logits

