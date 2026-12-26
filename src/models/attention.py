import math

import torch
from torch import nn
from torch.nn import functional as F


class ScaledContinuousRoPE(nn.Module):
    def __init__(self, d_k, base=10000.0, L_max=1000.0):
        super().__init__()
        if d_k % 2:
            raise ValueError("Rotary embeddings need an even head dimension")
        self.L_max = L_max
        self.register_buffer("inv_freq", base ** (-torch.arange(0, d_k, 2).float() / d_k))

    def forward(self, q, k, t_raw):
        # Dataset already normalized valid observations before padding.
        scaled = t_raw * self.L_max
        angles = (scaled.unsqueeze(-1) * self.inv_freq).repeat_interleave(2, dim=-1).unsqueeze(2)
        cos, sin = angles.cos(), angles.sin()

        def rotate(x):
            perpendicular = torch.stack((-x[..., 1::2], x[..., ::2]), dim=-1).flatten(-2)
            return x * cos + perpendicular * sin

        return rotate(q), rotate(k), scaled


class sCTRDT_Attention(nn.Module):
    def __init__(self, d_model, num_heads, l_max=1000.0):
        super().__init__()
        self.d_k = d_model // num_heads
        self.num_heads = num_heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_out = nn.Linear(d_model, d_model)
        self.scRoPE = ScaledContinuousRoPE(self.d_k, L_max=l_max)
        self.lambda_h = nn.Parameter(torch.full((num_heads,), -2.0))
        self.W_g = nn.Linear(2, num_heads)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, t_raw, error, pad_mask=None):
        batch, length, dim = x.shape
        shape = (batch, length, self.num_heads, self.d_k)
        q, k, times = self.scRoPE(self.W_q(x).view(shape), self.W_k(x).view(shape), t_raw)
        base = q.transpose(1, 2) @ k.permute(0, 2, 3, 1) / math.sqrt(self.d_k)
        gaps = (times[:, :, None] - times[:, None, :]).abs()
        decay = F.softplus(self.lambda_h)[None, :, None, None] * gaps[:, None]
        # Factor the affine pair gate into query and key contributions.
        err = error[:, None, :]
        left = err * self.W_g.weight[None, :, 0, None]
        right = err * self.W_g.weight[None, :, 1, None]
        gate = F.logsigmoid(left.unsqueeze(-1) + right.unsqueeze(-2)
                            + self.W_g.bias[None, :, None, None])
        scores = base - decay + gate
        if pad_mask is not None:
            scores = scores.masked_fill(pad_mask, torch.finfo(scores.dtype).min)
        values = self.W_v(x).view(shape).transpose(1, 2)
        attended = (self.softmax(scores) @ values).transpose(1, 2).reshape(batch, length, dim)
        return self.W_out(attended)
