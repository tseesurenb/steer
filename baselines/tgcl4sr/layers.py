"""TGCL4SR Neural Network Layers."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def causal_mask(seq_len: int, device: torch.device):
    """Create causal mask for transformer. True values are masked."""
    return torch.triu(torch.ones(seq_len, seq_len, device=device, dtype=torch.bool), diagonal=1)


def group_softmax(scores: torch.Tensor, index: torch.Tensor, num_groups: int):
    """Softmax scores over rows grouped by index. scores: (E, H)."""
    if scores.numel() == 0:
        return scores
    out = torch.zeros_like(scores)
    for g in range(num_groups):
        mask = index == g
        if not torch.any(mask):
            continue
        s = scores[mask]
        s = s - s.max(dim=0, keepdim=True).values
        out[mask] = torch.softmax(s, dim=0)
    return out


class HarmonicEncoder(nn.Module):
    """Harmonic (cosine-based) time encoder."""

    def __init__(self, dim: int):
        super().__init__()
        self.w = nn.Parameter(torch.randn(dim))
        self.b = nn.Parameter(torch.zeros(dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return torch.cos(t.unsqueeze(-1) * self.w + self.b)


class TiTConvLayer(nn.Module):
    """Time-aware Item Transition Convolution Layer.

    Performs attention-based message passing on the TITG graph
    with temporal information incorporated into attention computation.
    """

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = (3 * embed_dim) // num_heads
        if (3 * embed_dim) % num_heads != 0:
            raise ValueError('3 * embed_dim must be divisible by num_heads')

        self.time_mlp = nn.Sequential(
            nn.Linear(2 * embed_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.q_proj = nn.Linear(3 * embed_dim, 3 * embed_dim, bias=False)
        self.k_proj = nn.Linear(3 * embed_dim, 3 * embed_dim, bias=False)
        self.v_proj = nn.Linear(3 * embed_dim, 3 * embed_dim, bias=False)
        self.out_proj = nn.Linear(3 * embed_dim, 3 * embed_dim, bias=False)
        self.msg_mlp = nn.Sequential(
            nn.Linear(4 * embed_dim, embed_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(
        self,
        h: torch.Tensor,
        src_idx: torch.Tensor,
        dst_idx: torch.Tensor,
        user_emb: torch.Tensor,
        t1: torch.Tensor,
        t2: torch.Tensor,
        time_encoder: HarmonicEncoder,
    ) -> torch.Tensor:
        num_nodes = h.size(0)
        device = h.device
        edge_count = src_idx.size(0)

        phi0 = time_encoder(torch.zeros(1, device=device)).expand(edge_count, -1)
        phi_t1 = time_encoder(t1)
        phi_t2 = time_encoder(t2)
        time_pair = self.time_mlp(torch.cat([phi_t1, phi_t2], dim=-1))

        m_i = torch.cat([h[src_idx], phi0, user_emb], dim=-1)
        m_j = torch.cat([h[dst_idx], time_pair, user_emb], dim=-1)

        q = self.q_proj(m_i).view(edge_count, self.num_heads, self.head_dim)
        k = self.k_proj(m_j).view(edge_count, self.num_heads, self.head_dim)
        v = self.v_proj(m_j).view(edge_count, self.num_heads, self.head_dim)

        scores = (q * k).sum(-1) / math.sqrt(self.head_dim)
        att = group_softmax(scores, dst_idx, num_nodes)
        head = att.unsqueeze(-1) * v
        m_e = self.out_proj(head.reshape(edge_count, 3 * self.embed_dim))

        agg = torch.zeros(num_nodes, 3 * self.embed_dim, device=device)
        agg.index_add_(0, dst_idx, m_e)

        h_next = self.msg_mlp(torch.cat([h, agg], dim=-1))
        return h_next


class GraphSAGELayer(nn.Module):
    """Simple GraphSAGE layer for additional message passing."""

    def __init__(self, embed_dim: int, dropout: float = 0.0):
        super().__init__()
        self.linear = nn.Linear(2 * embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, src_idx: torch.Tensor, dst_idx: torch.Tensor) -> torch.Tensor:
        num_nodes = h.size(0)
        device = h.device
        agg = torch.zeros(num_nodes, h.size(1), device=device)
        agg.index_add_(0, dst_idx, h[src_idx])
        deg = torch.zeros(num_nodes, 1, device=device)
        deg.index_add_(0, dst_idx, torch.ones_like(dst_idx, dtype=torch.float).unsqueeze(-1))
        deg = deg.clamp(min=1.0)
        agg = agg / deg
        out = self.linear(torch.cat([h, agg], dim=-1))
        out = F.relu(out)
        return self.dropout(out)


class TemporalSequenceEncoder(nn.Module):
    """Temporal sequence encoder using transformer with time-aware position embeddings."""

    def __init__(
        self,
        embed_dim: int,
        num_layers: int,
        num_heads: int,
        max_time_pos: int,
        a: float,
        c: float,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.time_embedding = nn.Embedding(max_time_pos + 1, embed_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.dropout = nn.Dropout(dropout)
        self.a = a
        self.c = c
        self.max_time_pos = max_time_pos

    def _time_pos(self, times: list, device: torch.device):
        if not times:
            return torch.zeros(0, dtype=torch.long, device=device)
        pos = []
        prev = times[0]
        for t in times:
            delta = 0 if t == prev else max(t - prev, 0)
            prev = t
            p = int(math.floor(self.a * math.log(delta / self.c + 1.0)))
            p = min(max(p, 0), self.max_time_pos)
            pos.append(p)
        return torch.tensor(pos, dtype=torch.long, device=device)

    def forward(self, item_emb: torch.Tensor, times: list) -> torch.Tensor:
        device = item_emb.device
        pos = self._time_pos(times, device)
        time_emb = self.time_embedding(pos)
        x = self.dropout(item_emb + time_emb)
        mask = causal_mask(x.size(1), device)
        out = self.encoder(x, mask)
        return out


class AttNet(nn.Module):
    """Attention network for aggregating sequence representations."""

    def __init__(self, embed_dim: int):
        super().__init__()
        self.linear = nn.Linear(embed_dim, embed_dim)
        self.context = nn.Linear(embed_dim, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scores = self.context(torch.tanh(self.linear(x))).squeeze(-1)
        weights = torch.softmax(scores, dim=1)
        return (weights.unsqueeze(-1) * x).sum(dim=1)
