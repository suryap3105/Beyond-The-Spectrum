import torch
from torch import nn
from .transformer import sCTRDT_EncoderBlock


class Full_sCTRDT_Model(nn.Module):
    """Sequence classifier with an optional late-fusion summary branch."""

    def __init__(self, config, summary_dim=0):
        super().__init__()
        d, heads = config["d_model"], config["num_heads"]
        if d % heads:
            raise ValueError("d_model must be divisible by num_heads")
        drop = config["dropout"]
        self.use_passband_emb = config.get("use_passband_emb", True)
        self.use_time_emb = config.get("use_time_emb", True)
        self.use_err_emb = config.get("use_err_emb", True)
        self.flux_proj = nn.Sequential(nn.Linear(1, d), nn.GELU(), nn.Linear(d, d))
        self.passband_emb = nn.Embedding(7, d)
        self.layers = nn.ModuleList(sCTRDT_EncoderBlock(d, heads, drop, config.get("l_max", 1000))
                                    for _ in range(config["num_layers"]))
        self.final_norm = nn.LayerNorm(d)
        self.pooling_attention = nn.Sequential(nn.Linear(d, d), nn.Tanh(), nn.Linear(d, 1))
        self.summary = (nn.Sequential(nn.Linear(summary_dim, 128), nn.LayerNorm(128), nn.GELU(),
                                      nn.Dropout(drop), nn.Linear(128, 64), nn.GELU())
                        if summary_dim else None)
        self.classifier = nn.Sequential(nn.Dropout(drop), nn.Linear(d + (64 if summary_dim else 0),
                                                                   config["num_classes"]))

    def forward(self, flux, passband, t_raw, err, pad_mask=None, summary=None):
        if not self.use_time_emb:
            t_raw = torch.zeros_like(t_raw)
        if not self.use_err_emb:
            err = torch.zeros_like(err)
        h = self.flux_proj(flux.unsqueeze(-1))
        if self.use_passband_emb:
            h = h + self.passband_emb(passband.clamp(0, 6))
        if pad_mask is not None:
            pad_mask = pad_mask.reshape(h.shape[0], 1, 1, h.shape[1])
        for layer in self.layers:
            h = layer(h, t_raw, err, pad_mask)
        h = self.final_norm(h)
        scores = self.pooling_attention(h).squeeze(-1)
        if pad_mask is not None:
            scores = scores.masked_fill(pad_mask[:, 0, 0], torch.finfo(scores.dtype).min)
        weights = scores.softmax(-1)
        if pad_mask is not None:
            weights = weights.masked_fill(pad_mask[:, 0, 0], 0)
        pooled = (h * weights.unsqueeze(-1)).sum(1)
        if self.summary is not None:
            pooled = torch.cat([pooled, self.summary(summary)], dim=1)
        return self.classifier(pooled)
