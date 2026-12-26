from torch import nn
from .attention import sCTRDT_Attention


class sCTRDT_EncoderBlock(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1, l_max=1000.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.attn = sCTRDT_Attention(d_model, num_heads, l_max)
        self.ffn = nn.Sequential(nn.Linear(d_model, 4*d_model), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(4*d_model, d_model),
                                 nn.Dropout(dropout))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, t_raw, err, pad_mask=None):
        x = x + self.dropout(self.attn(self.norm1(x), t_raw, err, pad_mask))
        return x + self.ffn(self.norm2(x))
