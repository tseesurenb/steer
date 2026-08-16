"""TiSASRec: Time Interval Aware Self-Attentive Sequential Recommendation.

Reference: Li et al., WSDM 2020
"""
import torch
from torch import nn
import torch.nn.functional as F
import math


class TimeAwareMultiHeadAttention(nn.Module):
    """Multi-head attention with time interval and position biases."""

    def __init__(self, d_model, num_heads, maxlen, time_span, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.maxlen = maxlen
        self.time_span = time_span

        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)

        self.abs_pos_K = nn.Embedding(maxlen, d_model)
        self.abs_pos_V = nn.Embedding(maxlen, d_model)
        self.time_K = nn.Embedding(time_span + 1, d_model)
        self.time_V = nn.Embedding(time_span + 1, d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, queries, keys, time_matrix, mask=None):
        batch_size, seq_len, _ = queries.shape

        Q = self.W_Q(queries).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_K(keys).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_V(keys).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)

        positions = torch.arange(seq_len, device=queries.device)
        abs_K = self.abs_pos_K(positions).view(seq_len, self.num_heads, self.d_k).permute(1, 0, 2)
        abs_V = self.abs_pos_V(positions).view(seq_len, self.num_heads, self.d_k).permute(1, 0, 2)

        time_K = self.time_K(time_matrix).view(batch_size, seq_len, seq_len, self.num_heads, self.d_k).permute(0, 3, 1, 2, 4)
        time_V = self.time_V(time_matrix).view(batch_size, seq_len, seq_len, self.num_heads, self.d_k).permute(0, 3, 1, 2, 4)

        scores_content = torch.matmul(Q, K.transpose(-2, -1))
        scores_pos = torch.matmul(Q, abs_K.transpose(-2, -1))
        scores_time = torch.einsum('bhid,bhijd->bhij', Q, time_K)
        scores = (scores_content + scores_pos + scores_time) / math.sqrt(self.d_k)

        if mask is not None:
            scores = scores.masked_fill(mask.unsqueeze(1).unsqueeze(2) == 0, -1e9)

        causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=scores.device), diagonal=1).bool()
        scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), -1e9)

        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        out_content = torch.matmul(attn, V)
        out_pos = torch.matmul(attn, abs_V.unsqueeze(0).expand(batch_size, -1, -1, -1))
        out_time = torch.einsum('bhij,bhijd->bhid', attn, time_V)

        output = out_content + out_pos + out_time
        return output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)


class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, maxlen, time_span, dropout=0.1):
        super().__init__()
        self.attention = TimeAwareMultiHeadAttention(d_model, num_heads, maxlen, time_span, dropout)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_model * 4), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model)
        )
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, time_matrix, mask=None):
        attn_out = self.attention(self.ln1(x), x, time_matrix, mask=mask)
        x = x + self.dropout(attn_out)
        x = x + self.dropout(self.feed_forward(self.ln2(x)))
        if mask is not None:
            x = x * mask.unsqueeze(-1)
        return x


class TiSASRec(nn.Module):
    """TiSASRec model."""

    def __init__(self, num_items, args):
        super().__init__()
        self.num_items = num_items
        self.maxlen = args.maxlen
        self.d_model = args.dim
        self.time_span = args.time_span

        self.item_emb = nn.Embedding(num_items + 1, self.d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(args.maxlen + 1, self.d_model, padding_idx=0)

        self.emb_scale = math.sqrt(self.d_model)
        self.emb_dropout = nn.Dropout(args.dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(self.d_model, args.heads, args.maxlen, self.time_span, args.dropout)
            for _ in range(args.blocks)
        ])

        self.ln_final = nn.LayerNorm(self.d_model)
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.padding_idx is not None:
                    module.weight.data[module.padding_idx].zero_()
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def _compute_time_matrix(self, seq_ts):
        time_diff = torch.abs(seq_ts.unsqueeze(2) - seq_ts.unsqueeze(1)).long()
        return torch.clamp(time_diff, max=self.time_span)

    def forward(self, seq, seq_ts):
        batch_size, seq_len = seq.shape
        mask = (seq != 0).float()

        seq_emb = self.item_emb(seq) * self.emb_scale
        positions = torch.arange(1, seq_len + 1, device=seq.device).unsqueeze(0).expand(batch_size, -1)
        seq_emb = seq_emb + self.pos_emb(positions * mask.long())
        seq_emb = self.emb_dropout(seq_emb) * mask.unsqueeze(-1)

        time_matrix = self._compute_time_matrix(seq_ts)

        for block in self.blocks:
            seq_emb = block(seq_emb, time_matrix, mask=mask)

        return self.ln_final(seq_emb)

    def predict(self, seq, seq_ts, item_indices):
        seq_emb = self.forward(seq, seq_ts)[:, -1, :]
        if item_indices.dim() == 1:
            item_emb = self.item_emb.weight[item_indices]
            return torch.matmul(seq_emb, item_emb.transpose(0, 1))
        else:
            item_emb = self.item_emb(item_indices)
            return torch.sum(seq_emb.unsqueeze(1) * item_emb, dim=-1)

    def compute_loss(self, seq, pos, neg, seq_ts):
        seq_emb = self.forward(seq, seq_ts)
        pos_emb = self.item_emb(pos)
        neg_emb = self.item_emb(neg)
        pos_logits = torch.sum(seq_emb * pos_emb, dim=-1)
        neg_logits = torch.sum(seq_emb * neg_emb, dim=-1)
        mask = (pos != 0).float()
        loss = -torch.log(torch.sigmoid(pos_logits - neg_logits) + 1e-24) * mask
        return loss.sum() / mask.sum()
