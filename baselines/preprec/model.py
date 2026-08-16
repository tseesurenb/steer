"""SASRec: Self-Attentive Sequential Recommendation.

Reference: Kang & McAuley, "Self-Attentive Sequential Recommendation", ICDM 2018
"""
import torch
from torch import nn
import torch.nn.functional as F
import math


class MultiHeadAttention(nn.Module):
    """Multi-head self-attention with causal masking (original SASRec architecture)."""

    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        # Note: Original SASRec has no output projection (W_O)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        batch_size, seq_len, _ = x.shape

        Q = self.W_Q(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_K(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_V(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

        # Causal mask
        causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device), diagonal=1).bool()
        scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), -1e9)

        # Padding mask
        if mask is not None:
            mask = mask.unsqueeze(1).unsqueeze(2)
            scores = scores.masked_fill(mask == 0, -1e9)

        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        output = torch.matmul(attn, V)
        output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        return output  # No output projection, same as original


class TransformerBlock(nn.Module):
    """Transformer block with self-attention and feed-forward (original SASRec architecture)."""

    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, num_heads, dropout)
        # Original SASRec: 1x expansion with ReLU (not 4x with GELU)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.Dropout(dropout),
        )
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # Self-attention with pre-norm
        attn_out = self.attention(self.ln1(x), mask)
        x = x + self.dropout(attn_out)
        # Feed-forward with pre-norm
        ff_out = self.feed_forward(self.ln2(x))
        x = x + self.dropout(ff_out)
        return x


class SASRec(nn.Module):
    """SASRec model."""

    def __init__(self, num_items, args):
        super().__init__()
        self.num_items = num_items
        self.maxlen = args.maxlen
        self.d_model = args.dim

        self.item_emb = nn.Embedding(num_items + 1, self.d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(args.maxlen + 1, self.d_model, padding_idx=0)

        self.emb_scale = math.sqrt(self.d_model)
        self.emb_dropout = nn.Dropout(args.dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(self.d_model, args.heads, args.dropout)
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

    def forward(self, seq):
        """Forward pass through SASRec."""
        batch_size, seq_len = seq.shape
        mask = (seq != 0).float()

        # Item embeddings
        seq_emb = self.item_emb(seq) * self.emb_scale

        # Position embeddings
        positions = torch.arange(1, seq_len + 1, device=seq.device).unsqueeze(0).expand(batch_size, -1)
        positions = positions * mask.long()
        seq_emb = seq_emb + self.pos_emb(positions)

        seq_emb = self.emb_dropout(seq_emb)
        seq_emb = seq_emb * mask.unsqueeze(-1)

        # Transformer blocks
        for block in self.blocks:
            seq_emb = block(seq_emb, mask=mask)

        seq_emb = self.ln_final(seq_emb)
        return seq_emb

    def predict(self, seq, item_indices):
        """Predict scores for candidate items."""
        seq_emb = self.forward(seq)
        seq_emb = seq_emb[:, -1, :]  # Last position

        if item_indices.dim() == 1:
            item_emb = self.item_emb.weight[item_indices]
            scores = torch.matmul(seq_emb, item_emb.transpose(0, 1))
        else:
            item_emb = self.item_emb(item_indices)
            scores = torch.sum(seq_emb.unsqueeze(1) * item_emb, dim=-1)

        return scores

    def compute_loss(self, seq, pos, neg):
        """Compute BPR loss."""
        seq_emb = self.forward(seq)

        pos_emb = self.item_emb(pos)
        neg_emb = self.item_emb(neg)

        pos_logits = torch.sum(seq_emb * pos_emb, dim=-1)
        neg_logits = torch.sum(seq_emb * neg_emb, dim=-1)

        mask = (pos != 0).float()
        loss = -torch.log(torch.sigmoid(pos_logits - neg_logits) + 1e-24) * mask
        return loss.sum() / mask.sum()
