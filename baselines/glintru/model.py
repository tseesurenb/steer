"""GLINT-RU: Gated Lightweight Intelligent Recurrent Units for Sequential Recommendation.

Reference: Zhang et al., KDD 2025
"GLINT-RU: Gated Lightweight Intelligent Recurrent Units for Sequential Recommender Systems"
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import xavier_uniform_, xavier_normal_
import numpy as np


class GLINTRU(nn.Module):
    """GLINT-RU: GRU + Linear Attention hybrid model."""

    def __init__(self, num_items, args):
        super().__init__()
        self.num_items = num_items
        self.max_seq_length = args.maxlen
        self.loss_type = getattr(args, 'loss', 'bpr').lower()

        # Architecture hyperparameters
        self.embedding_size = args.hidden_size
        self.hidden_size = args.hidden_size
        self.num_layers = getattr(args, 'num_layers', 1)
        self.n_heads = getattr(args, 'n_heads', 2)
        self.dropout_prob = args.dropout
        self.hidden_dropout_prob = args.dropout
        self.attn_dropout_prob = getattr(args, 'attn_dropout', args.dropout)
        self.layer_norm_eps = getattr(args, 'layer_norm_eps', 1e-12)

        # Embeddings
        self.item_embedding = nn.Embedding(num_items + 1, self.embedding_size, padding_idx=0)
        self.emb_dropout = nn.Dropout(self.dropout_prob)

        # First layer projections
        self.dense1 = nn.Linear(self.embedding_size, self.hidden_size)
        self.dense2 = nn.Linear(self.embedding_size, self.hidden_size)
        self.conv1d = nn.Conv1d(self.hidden_size, self.hidden_size, kernel_size=3, padding=1)

        # GRU layers
        self.gru_layers = nn.GRU(
            input_size=self.hidden_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            bias=False,
            batch_first=True,
        )

        # Selective gate
        self.projection = nn.Linear(self.hidden_size, self.hidden_size)
        self.selective_gate = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size // 2),
            nn.SiLU(),
            nn.Linear(self.hidden_size // 2, self.hidden_size),
            nn.Dropout(0.3),
        )
        self.conv1dforgru = nn.Conv1d(self.hidden_size, self.hidden_size, kernel_size=3, padding=1)

        # Linear attention
        self.linear_attention = LinearAttention(
            self.n_heads,
            self.hidden_size,
            self.hidden_dropout_prob,
            self.attn_dropout_prob,
            self.layer_norm_eps,
        )

        # Mixture weights
        self.weights = nn.Parameter(torch.tensor([0.5, 0.5], dtype=torch.float32))

        # Output layers
        self.dense = nn.Linear(self.hidden_size, self.hidden_size)
        self.dense3 = nn.Linear(self.hidden_size, self.hidden_size)
        self.dense4 = nn.Linear(self.hidden_size, self.hidden_size)
        self.denseout = nn.Linear(self.hidden_size, self.embedding_size)
        self.dropdense = nn.Dropout(0.3)
        self.dropmix = nn.Dropout(0.3)
        self.LayerNorm = nn.LayerNorm(self.hidden_size, eps=self.layer_norm_eps)
        self.gelu = nn.GELU()

        self.loss_fct = nn.CrossEntropyLoss()

        # Alias for compatibility with evaluator
        self.item_emb = self.item_embedding

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Embedding):
            xavier_normal_(module.weight.data)
        elif isinstance(module, nn.GRU):
            for name, param in module.named_parameters():
                if 'weight' in name:
                    xavier_uniform_(param)
        elif isinstance(module, nn.Linear):
            xavier_uniform_(module.weight)
            if module.bias is not None:
                torch.nn.init.constant_(module.bias, 0)

    def gather_indexes(self, output, gather_index):
        """Gather vectors at specific positions."""
        gather_index = gather_index.view(-1, 1, 1).expand(-1, -1, output.shape[-1])
        output_tensor = output.gather(dim=1, index=gather_index)
        return output_tensor.squeeze(1)

    def forward(self, item_seq, item_seq_len=None):
        """Forward pass.

        Args:
            item_seq: [batch_size, seq_len]
            item_seq_len: [batch_size] or None (if None, returns full sequence)

        Returns:
            If item_seq_len provided: [batch_size, embedding_size]
            If item_seq_len is None: [batch_size, seq_len, embedding_size]
        """
        self.gru_layers.flatten_parameters()

        item_seq_emb = self.item_embedding(item_seq)
        item_seq_emb_dropout = self.emb_dropout(item_seq_emb)

        # First Layer
        attention_output = self.linear_attention(item_seq_emb_dropout)
        h1 = self.dense1(item_seq_emb_dropout)
        h2 = self.dense2(item_seq_emb_dropout)
        h1 = self.conv1d(h1.transpose(1, 2)).transpose(1, 2)
        h2 = self.gelu(h2)

        # Mixed Temporal Block
        gru_output, _ = self.gru_layers(h1)
        selective_gate = self.selective_gate(h1)
        gru_output = self.projection(gru_output)
        gru_output = selective_gate * gru_output
        gru_output = self.conv1dforgru(gru_output.transpose(1, 2)).transpose(1, 2)

        weights = F.softmax(self.weights, dim=0)
        expert_output = weights[0] * gru_output + weights[1] * attention_output
        h = expert_output * h2
        h = self.dense(h)
        h = self.dropmix(h)
        h = self.LayerNorm(h + item_seq_emb_dropout)

        # Output MLP
        x1 = self.dense3(h)
        x2 = self.dense4(h)
        x2 = self.gelu(x2)
        x = x1 * x2
        x = self.denseout(x)
        x = self.dropdense(x)
        x = self.LayerNorm(x + h)

        if item_seq_len is not None:
            # Gather at sequence end for training
            seq_output = self.gather_indexes(x, item_seq_len - 1)
            return seq_output
        else:
            # Return full sequence for evaluation
            return x

    def compute_loss(self, seq, pos, neg):
        """Compute loss (BPR or CE based on loss_type)."""
        # seq: [B, L], pos: [B, L], neg: [B, L]
        seq_emb = self.forward(seq)  # [B, L, H] - full sequence

        if self.loss_type == 'ce':
            # CrossEntropy loss: softmax over all items
            # seq_emb: [B, L, H], item_embedding.weight: [num_items+1, H]
            logits = torch.matmul(seq_emb, self.item_embedding.weight.T)  # [B, L, num_items+1]

            # Reshape for cross entropy: [B*L, num_items+1] and [B*L]
            logits = logits.view(-1, self.num_items + 1)
            targets = pos.view(-1)

            # Mask padding positions (where pos == 0)
            mask = (targets != 0)
            if mask.sum() == 0:
                return torch.tensor(0.0, device=seq.device)

            loss = self.loss_fct(logits[mask], targets[mask].long())
            return loss
        else:
            # BPR loss
            pos_emb = self.item_embedding(pos)  # [B, L, H]
            neg_emb = self.item_embedding(neg)  # [B, L, H]

            pos_logits = torch.sum(seq_emb * pos_emb, dim=-1)  # [B, L]
            neg_logits = torch.sum(seq_emb * neg_emb, dim=-1)  # [B, L]

            mask = (pos != 0).float()
            loss = -torch.log(torch.sigmoid(pos_logits - neg_logits) + 1e-24) * mask
            return loss.sum() / (mask.sum() + 1e-8)

    def predict(self, item_seq, item_seq_len, item_indices=None):
        """Predict scores for items."""
        seq_output = self.forward(item_seq, item_seq_len)

        if item_indices is None:
            test_item_emb = self.item_embedding.weight
            scores = torch.matmul(seq_output, test_item_emb.T)
        else:
            test_item_emb = self.item_embedding(item_indices)
            scores = torch.einsum('bh,bnh->bn', seq_output, test_item_emb)

        return scores


class LinearAttention(nn.Module):
    """ELU-normalized Linear Attention from GLINT-RU."""

    def __init__(self, n_heads, hidden_size, hidden_dropout_prob, attn_dropout_prob, layer_norm_eps):
        super().__init__()
        if hidden_size % n_heads != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by n_heads ({n_heads})"
            )

        self.num_attention_heads = n_heads
        self.attention_head_size = hidden_size // n_heads
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        self.sqrt_attention_head_size = math.sqrt(self.attention_head_size)

        self.query = nn.Linear(hidden_size, self.all_head_size)
        self.key = nn.Linear(hidden_size, self.all_head_size)
        self.value = nn.Linear(hidden_size, self.all_head_size)

        self.attn_dropout = nn.Dropout(attn_dropout_prob)
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.out_dropout = nn.Dropout(hidden_dropout_prob)

        self.elu = nn.ELU()

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x

    def forward(self, input_tensor):
        mixed_query_layer = self.query(input_tensor)
        mixed_key_layer = self.key(input_tensor)
        mixed_value_layer = self.value(input_tensor)

        query_layer = self.transpose_for_scores(mixed_query_layer).permute(0, 2, 1, 3)
        key_layer = self.transpose_for_scores(mixed_key_layer).permute(0, 2, 3, 1)
        value_layer = self.transpose_for_scores(mixed_value_layer).permute(0, 2, 1, 3)

        # ELU Norm Attention (linear complexity)
        elu_query = self.elu(query_layer) + 1  # Shift to positive
        elu_key = self.elu(key_layer) + 1

        # L2 normalize
        query_norm_inverse = 1 / (torch.norm(elu_query, dim=3, p=2, keepdim=True) + 1e-8)
        key_norm_inverse = 1 / (torch.norm(elu_key, dim=2, p=2, keepdim=True) + 1e-8)
        normalized_query = elu_query * query_norm_inverse
        normalized_key = elu_key * key_norm_inverse

        # Linear attention: Q @ (K @ V) instead of (Q @ K) @ V
        context_layer = torch.matmul(
            normalized_query,
            torch.matmul(normalized_key, value_layer)
        ) / self.sqrt_attention_head_size

        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)

        hidden_states = self.dense(context_layer)
        hidden_states = self.out_dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)

        return hidden_states
