"""TiM4Rec: Time-aware Mamba for Sequential Recommendation.

Reference: Hao Fan et al., 2024
Based on Mamba state space models with time-aware modifications.
"""
import math
import torch
from torch import nn
from einops import repeat

from ssd import TiSSD


class TiM4Rec(nn.Module):
    """TiM4Rec: Time-aware Mamba for Sequential Recommendation.

    Y = N * FFN(TiSSD(X, T))
    """

    def __init__(self, num_items, args):
        super().__init__()
        self.num_items = num_items
        self.max_seq_length = args.maxlen

        # Hyperparameters
        self.hidden_size = args.hidden_size
        self.num_layers = args.num_layers
        self.dropout_prob = args.dropout
        self.time_drop_out = getattr(args, 'time_dropout', 0.0)

        # SSD layer hyperparameters
        self.d_state = getattr(args, 'd_state', 32)
        self.d_conv = getattr(args, 'd_conv', 4)
        self.expand = getattr(args, 'expand', 2)
        self.head_dim = getattr(args, 'head_dim', 32)
        self.chunk_size = getattr(args, 'chunk_size', 32)
        self.is_ffn = getattr(args, 'is_ffn', True)
        self.is_time = getattr(args, 'is_time', True)
        self.p2p_residual = getattr(args, 'p2p_residual', True)
        self.norm_eps = getattr(args, 'norm_eps', 1e-5)
        self.is_kai_ming_init = getattr(args, 'is_kai_ming_init', False)

        # Compute n_heads
        assert (self.hidden_size * self.expand) % self.head_dim == 0, \
            f'hidden_size * expand {self.hidden_size * self.expand} not divisible by head_dim {self.head_dim}'
        self.n_heads = (self.hidden_size * self.expand) // self.head_dim

        # Item embedding (0 is padding)
        self.item_embedding = nn.Embedding(num_items + 1, self.hidden_size, padding_idx=0)

        # Layer normalization
        self.in_layer_norm = nn.LayerNorm(self.hidden_size, eps=self.norm_eps)
        if self.is_time:
            self.layer_norm_time = nn.LayerNorm(self.max_seq_length, eps=self.norm_eps)
        self.dropout = nn.Dropout(self.dropout_prob)

        # TiSSD layers
        self.ssd_layers = nn.ModuleList([
            TiSSDLayer(
                d_model=self.hidden_size,
                seq_len=self.max_seq_length,
                d_state=self.d_state,
                d_conv=self.d_conv,
                expand=self.expand,
                num_layers=self.num_layers,
                head_dim=self.head_dim,
                chunk_size=self.chunk_size,
                dropout=self.dropout_prob,
                time_drop_out=self.time_drop_out,
                is_ffn=self.is_ffn,
                is_time=self.is_time,
                p2p_residual=self.p2p_residual,
                norm_eps=self.norm_eps
            ) for _ in range(self.num_layers)
        ])

        self.loss_fct = nn.CrossEntropyLoss()
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.02)
        elif isinstance(module, nn.Conv1d):
            if self.is_kai_ming_init:
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()

    def calculate_time_diff(self, time_stamp):
        """Calculate the interaction time difference.

        Args:
            time_stamp: [batch_size, seq_len]
        Returns:
            [batch_size, n_heads, seq_len]
        """
        batch_size = time_stamp.shape[0]
        # [batch_size, seq_len - 1]
        time_diff = time_stamp[:, 1:] - time_stamp[:, :-1]
        # Add first time diff (zero)
        time_diff = torch.cat([
            torch.zeros(batch_size, 1, device=time_diff.device),
            time_diff
        ], dim=1)
        # Normalize
        time_diff = self.layer_norm_time(self.dropout(time_diff))
        # Expand to n_heads: [batch_size, seq_len] -> [batch_size, n_heads, seq_len]
        time_diff = repeat(time_diff, 'b l -> b h l', h=self.n_heads)
        return time_diff

    def forward(self, item_seq, item_seq_len, time_stamp):
        """Forward pass.

        Args:
            item_seq: [batch_size, seq_len]
            item_seq_len: [batch_size]
            time_stamp: [batch_size, seq_len]
        Returns:
            seq_output: [batch_size, hidden_size]
        """
        item_emb = self.item_embedding(item_seq)
        item_emb = self.dropout(item_emb)
        item_emb = self.in_layer_norm(item_emb)

        if self.is_time:
            time_diff = self.calculate_time_diff(time_stamp)
        else:
            time_diff = None

        for i in range(self.num_layers):
            item_emb, time_diff = self.ssd_layers[i](item_emb, time_diff)

        # Gather output at sequence end
        seq_output = self.gather_indexes(item_emb, item_seq_len - 1)
        return seq_output

    def gather_indexes(self, output, gather_index):
        """Gather the vectors at specific positions."""
        gather_index = gather_index.view(-1, 1, 1).expand(-1, -1, output.shape[-1])
        output_tensor = output.gather(dim=1, index=gather_index)
        return output_tensor.squeeze(1)

    def compute_loss(self, batch, device):
        """Compute training loss.

        Args:
            batch: dict with item_seq, item_seq_len, timestamp_list, target
            device: torch device
        Returns:
            loss: scalar tensor
        """
        item_seq = batch['item_seq'].to(device)
        item_seq_len = batch['item_seq_len'].to(device)
        time_stamp = batch['timestamp_list'].to(device)
        pos_items = batch['target'].to(device)

        seq_output = self.forward(item_seq, item_seq_len, time_stamp)

        # Full softmax over all items
        test_item_emb = self.item_embedding.weight  # [num_items+1, hidden_size]
        logits = torch.matmul(seq_output, test_item_emb.T)  # [batch_size, num_items+1]

        loss = self.loss_fct(logits, pos_items)
        return loss

    def predict(self, item_seq, item_seq_len, time_stamp, item_indices=None):
        """Predict scores for items.

        Args:
            item_seq: [batch_size, seq_len]
            item_seq_len: [batch_size]
            time_stamp: [batch_size, seq_len]
            item_indices: [batch_size, num_candidates] or None for all items
        Returns:
            scores: [batch_size, num_candidates] or [batch_size, num_items+1]
        """
        seq_output = self.forward(item_seq, item_seq_len, time_stamp)

        if item_indices is None:
            # Full prediction over all items
            test_item_emb = self.item_embedding.weight
            scores = torch.matmul(seq_output, test_item_emb.T)
        else:
            # Prediction for specific items
            test_item_emb = self.item_embedding(item_indices)
            scores = torch.einsum('bh,bnh->bn', seq_output, test_item_emb)

        return scores


class TiSSDLayer(nn.Module):
    """A single TiSSD layer with optional FFN."""

    def __init__(self,
                 d_model: int,
                 seq_len: int,
                 d_state: int,
                 d_conv: int,
                 expand: int,
                 num_layers: int,
                 head_dim: int,
                 chunk_size: int,
                 dropout: float,
                 time_drop_out: float,
                 is_ffn: bool = True,
                 is_time: bool = True,
                 p2p_residual: bool = False,
                 norm_eps: float = 1e-12):
        super().__init__()
        self.num_layers = num_layers
        self.ssd = TiSSD(
            d_model=d_model,
            seq_len=seq_len,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            head_dim=head_dim,
            chunk_size=chunk_size,
            bias=True,
            rms_norm=True,
            time_drop_out=time_drop_out,
            is_time=is_time,
            p2p_residual=p2p_residual,
            norm_eps=norm_eps
        )
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model, eps=norm_eps)

        self.is_ffn = is_ffn
        if is_ffn:
            self.ffn = FeedForward(
                d_model=d_model,
                inner_size=d_model * 4,
                dropout=dropout
            )

    def forward(self, x, time_diff):
        """Forward pass."""
        hidden, time_diff = self.ssd(x, time_diff)

        # Residual connection depends on num_layers
        if self.num_layers == 1:
            hidden = self.layer_norm(self.dropout(hidden))
        else:
            hidden = self.layer_norm(self.dropout(hidden) + x)

        if self.is_ffn:
            return self.ffn(hidden), time_diff
        else:
            return hidden, time_diff


class FeedForward(nn.Module):
    """Feed-forward network."""

    def __init__(self, d_model, inner_size, dropout=0.2, norm_eps=1e-12):
        super().__init__()
        self.fc1 = nn.Linear(d_model, inner_size)
        self.fc2 = nn.Linear(inner_size, d_model)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.Hardswish()
        self.layer_norm = nn.LayerNorm(d_model, eps=norm_eps)

    def forward(self, x):
        hidden = self.act(self.fc1(x))
        hidden = self.dropout(hidden)
        hidden = self.fc2(hidden)
        hidden = self.layer_norm(self.dropout(hidden) + x)
        return hidden
