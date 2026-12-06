"""xLSTM sequence encoder in pure PyTorch (Beck et al., 2024, "xLSTM: Extended Long Short-Term Memory",
arXiv:2405.04517). Equation numbers refer to that paper.

Layout (xLSTM[1:1] with two blocks): input projection -> mLSTM block -> sLSTM block -> LayerNorm; the encoding
is the representation of the last time step. Padding is on the left and padded steps (mask False) change no
memory, so a padded sequence encodes like its valid part alone. Imports only torch/math, so this file can be
copied next to a submission and imported as `xlstm_blocks`.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

HEADS = 4         # memory heads of both cells
M_FACTOR = 2      # mLSTM block up-projection factor (pre-up-projection block, Fig. 3 right)
S_FACTOR = 4 / 3  # sLSTM block gated-MLP factor (post-up-projection block, Fig. 3 left)
CONV = 4          # width of the causal convolution in the mLSTM block


def forget_bias(n_heads):
    # Forget-gate bias 3..6 over heads: sigmoid = 0.95..0.998, memories of ~20 to ~400 steps at start.
    return torch.linspace(3.0, 6.0, n_heads)


class HeadNorm(nn.Module):
    """Head-wise LayerNorm (the "GN" of the paper's blocks): each head of [B, T, dim] is normalised on its own."""

    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        B, T, D = x.shape
        return F.layer_norm(x.view(B, T, HEADS, -1), (D // HEADS,)).view(B, T, D) * self.weight


class MLSTMBlock(nn.Module):
    """Pre-LN residual mLSTM block with up/down projection (Sec. 2.3, Fig. 3), parallel form of the cell."""

    def __init__(self, dim):
        super().__init__()
        inner, dh = M_FACTOR * dim, M_FACTOR * dim // HEADS
        self.norm = nn.LayerNorm(dim)
        self.up = nn.Linear(dim, 2 * inner)  # cell branch and output-gate branch
        self.conv = nn.Conv1d(inner, inner, CONV, padding=CONV - 1, groups=inner)
        self.qkv = nn.Parameter(torch.randn(3, HEADS, dh, dh) / math.sqrt(dh))  # head-wise W_q, W_k, W_v
        self.gates = nn.Linear(2 * inner, 2 * HEADS)  # scalar input and forget gate per head
        nn.init.zeros_(self.gates.weight)
        with torch.no_grad():
            self.gates.bias[:HEADS] = 0.0
            self.gates.bias[HEADS:] = forget_bias(HEADS)
        self.out_norm = HeadNorm(inner)
        self.skip = nn.Parameter(torch.ones(inner))  # learnable skip around the cell
        self.down = nn.Linear(inner, dim)

    def forward(self, x, mask):
        B, T, _ = x.shape
        a, gate = self.up(self.norm(x)).chunk(2, dim=-1)
        a = a * mask[..., None]  # zeros = the conv's own causal zero padding, so padded steps are invisible
        c = F.silu(self.conv(a.transpose(1, 2))[..., :T].transpose(1, 2))  # causal conv + swish
        # Queries and keys from the conv branch, values from the plain branch, eqs. (22)-(24): [B, H, T, dh].
        q, k, v = (torch.einsum("bthd,hde->bhte", t.view(B, T, HEADS, -1), w) for t, w in zip((c, c, a), self.qkv))
        i_pre, f_pre = self.gates(torch.cat([c, a], -1)).transpose(1, 2).chunk(2, dim=1)  # [B, H, T]
        # Padded steps get f = 1 (log f = 0) and i = 0 (log i = -inf): they change neither C nor n.
        log_f = F.logsigmoid(f_pre).masked_fill(~mask[:, None], 0.0)  # sigmoid forget gate, eq. (26)
        log_i = i_pre.masked_fill(~mask[:, None], -math.inf)  # exponential input gate: log i = i~, eq. (25)
        h = self.cell(q, k, v, log_i, log_f).transpose(1, 2).reshape(B, T, -1)
        h = self.out_norm(h) + self.skip * c
        return x + self.down(h * F.silu(gate))  # output gate (swish branch of the block), down-projection

    @staticmethod
    def cell(q, k, v, log_i, log_f):
        """mLSTM cell, eqs. (19)-(21), unrolled over time (parallel form, App. A.3).

        C_t = f_t C_{t-1} + i_t v_t k_t^T,  n_t = f_t n_{t-1} + i_t k_t,  h~_t = C_t q_t / max(|n_t^T q_t|, 1)
        with k scaled by 1/sqrt(d) (eq. 23). Unrolled: C_t q_t = sum_{s<=t} D_ts (q_t.k_s) v_s, where
        log D_ts = log f_{s+1} + ... + log f_t + log i_s. Dividing numerator and denominator by exp(m_t)
        (stabiliser, eq. 15) turns the floor 1 into exp(-m_t). Any m_t >= max_s log D_ts is exact; the
        clamp at -50 only keeps rows made entirely of padding finite.
        q, k, v: [B, H, T, d]; log_i, log_f: [B, H, T]. Returns h~: [B, H, T, d].
        """
        T, d = q.shape[-2:]
        cum = log_f.cumsum(-1)
        causal = torch.ones(T, T, dtype=torch.bool, device=q.device).tril()
        log_d = (cum[..., :, None] - cum[..., None, :] + log_i[..., None, :]).masked_fill(~causal, -math.inf)
        m = log_d.amax(-1, keepdim=True).clamp(min=-50.0)
        s = (q @ (k / math.sqrt(d)).transpose(-1, -2)) * torch.exp(log_d - m)  # D_ts (q_t.k_s), stabilised
        norm = torch.maximum(s.sum(-1, keepdim=True).abs(), torch.exp(-m))  # max(|n_t^T q_t|, 1), stabilised
        return (s @ v) / (norm + 1e-6)


class SLSTMBlock(nn.Module):
    """Pre-LN residual sLSTM block followed by a gated MLP (Sec. 2.2, Fig. 3), recurrent form."""

    def __init__(self, dim):
        super().__init__()
        dh = dim // HEADS
        self.norm = nn.LayerNorm(dim)
        self.w = nn.Linear(dim, 4 * dim)  # input weights of z, i, f, o (eqs. 11-14), laid out [gate, head, unit]
        # Recurrent weights R_z, R_i, R_f, R_o: block-diagonal, one block per head (memory mixing within a head).
        self.r = nn.Parameter(torch.randn(HEADS, dh, 4, dh) / math.sqrt(dh))
        with torch.no_grad():
            self.w.bias.view(4, HEADS, dh)[1] = 0.0
            self.w.bias.view(4, HEADS, dh)[2] = forget_bias(HEADS)[:, None]
        self.out_norm = HeadNorm(dim)
        hid = round(S_FACTOR * dim)
        self.mlp_norm = nn.LayerNorm(dim)
        self.mlp_up = nn.Linear(dim, 2 * hid)
        self.mlp_down = nn.Linear(hid, dim)

    def forward(self, x, mask):
        B, T, D = x.shape
        wx = self.w(self.norm(x)).unbind(1)  # input contributions of all steps at once: T x [B, 4D]
        # Block-diagonal recurrent matrix as one dense [D, 4D] matrix, columns laid out like wx.
        r = torch.block_diag(*self.r.flatten(2)).view(D, HEADS, 4, -1).transpose(1, 2).reshape(D, 4 * D)
        h = c = n = x.new_zeros(B, D)
        m = torch.full_like(h, -math.inf)  # empty memory: the first valid step sets m_t = log i_t
        hs = []
        for t in range(T):
            z, i, f, o = torch.addmm(wx[t], h, r).chunk(4, dim=-1)  # W x_t + R h_{t-1} + b, eqs. (11)-(14)
            log_f_m = F.logsigmoid(f) + m  # sigmoid forget gate, eq. (13); log i_t = i~_t (eq. 12)
            m_new = torch.maximum(log_f_m, i)  # stabiliser, eq. (15)
            i_s, f_s = torch.exp(i - m_new), torch.exp(log_f_m - m_new)  # stabilised gates, eqs. (16)-(17)
            c_new = f_s * c + i_s * torch.tanh(z)  # cell, eqs. (8) and (11)
            n_new = f_s * n + i_s  # normaliser, eq. (9); stays >= 1 once a step was seen
            h_new = torch.sigmoid(o) * c_new / n_new  # hidden state, eqs. (10) and (14)
            keep = mask[:, t, None]  # padded step: keep the previous state
            h, c, n, m = (torch.where(keep, new, old) for new, old in
                          ((h_new, h), (c_new, c), (n_new, n), (m_new, m)))
            hs.append(h)
        x = x + self.out_norm(torch.stack(hs, 1))
        u, g = self.mlp_up(self.mlp_norm(x)).chunk(2, dim=-1)
        return x + self.mlp_down(F.gelu(g) * u)  # gated MLP up/down projection


class XLSTMEncoder(nn.Module):
    """x: float [B, T, n_in]; mask: bool [B, T], True = valid step, padding on the left. Returns [B, hidden]."""

    def __init__(self, n_in: int, hidden: int):
        super().__init__()
        assert hidden % HEADS == 0, f"hidden must be a multiple of {HEADS}"
        self.proj = nn.Linear(n_in, hidden)
        self.blocks = nn.ModuleList([MLSTMBlock(hidden), SLSTMBlock(hidden)])
        self.norm = nn.LayerNorm(hidden)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mask = mask.bool()
        x = self.proj(x.masked_fill(~mask[..., None], 0.0))  # padded values (even NaN) never matter
        for block in self.blocks:
            x = block(x, mask)
        return self.norm(x[:, -1])
