"""GRU4Rec: Session-based Recommendations with Recurrent Neural Networks.

Reference: Hidasi et al., ICLR 2016
"""
import torch
from torch import nn


class GRU4Rec(nn.Module):
    """GRU4Rec model."""

    def __init__(self, num_items, args):
        super().__init__()
        self.num_items = num_items
        self.maxlen = args.maxlen
        self.d_model = args.dim

        self.item_emb = nn.Embedding(num_items + 1, self.d_model, padding_idx=0)
        self.gru = nn.GRU(
            input_size=self.d_model,
            hidden_size=self.d_model,
            num_layers=args.num_layers,
            batch_first=True,
            dropout=args.dropout if args.num_layers > 1 else 0.0
        )
        self.dropout = nn.Dropout(args.dropout)
        self.ln_final = nn.LayerNorm(self.d_model)
        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.item_emb.weight, mean=0.0, std=0.02)
        self.item_emb.weight.data[0].zero_()

    def forward(self, seq):
        seq_emb = self.item_emb(seq)
        seq_emb = self.dropout(seq_emb)

        lengths = (seq != 0).sum(dim=1).cpu().clamp(min=1)
        packed = nn.utils.rnn.pack_padded_sequence(
            seq_emb, lengths, batch_first=True, enforce_sorted=False
        )
        output, _ = self.gru(packed)
        output, _ = nn.utils.rnn.pad_packed_sequence(
            output, batch_first=True, total_length=seq.size(1)
        )
        return self.ln_final(output)

    def predict(self, seq, item_indices):
        seq_emb = self.forward(seq)[:, -1, :]
        if item_indices.dim() == 1:
            item_emb = self.item_emb.weight[item_indices]
            return torch.matmul(seq_emb, item_emb.transpose(0, 1))
        else:
            item_emb = self.item_emb(item_indices)
            return torch.sum(seq_emb.unsqueeze(1) * item_emb, dim=-1)

    def compute_loss(self, seq, pos, neg):
        seq_emb = self.forward(seq)
        pos_emb = self.item_emb(pos)
        neg_emb = self.item_emb(neg)
        pos_logits = torch.sum(seq_emb * pos_emb, dim=-1)
        neg_logits = torch.sum(seq_emb * neg_emb, dim=-1)
        mask = (pos != 0).float()
        loss = -torch.log(torch.sigmoid(pos_logits - neg_logits) + 1e-24) * mask
        return loss.sum() / mask.sum()
