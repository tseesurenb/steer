"""Caser: Convolutional Sequence Embedding Recommendation.

Reference: Tang & Wang, WSDM 2018
"""
import torch
from torch import nn
import torch.nn.functional as F


class Caser(nn.Module):
    """Caser model with horizontal and vertical convolutions."""

    def __init__(self, num_items, args):
        super().__init__()
        self.num_items = num_items
        self.maxlen = args.maxlen
        self.d_model = args.dim
        self.n_h = args.nh
        self.n_v = args.nv

        self.filter_heights = [1, 2, 3, 4, 5]

        self.item_emb = nn.Embedding(num_items + 1, self.d_model, padding_idx=0)
        self.conv_v = nn.Conv2d(1, self.n_v, (self.maxlen, 1))
        self.conv_h = nn.ModuleList([
            nn.Conv2d(1, self.n_h, (h, self.d_model))
            for h in self.filter_heights
        ])

        fc_in = self.n_v * self.d_model + self.n_h * len(self.filter_heights)
        self.fc = nn.Linear(fc_in, self.d_model)
        self.dropout = nn.Dropout(args.dropout)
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
            elif isinstance(module, nn.Conv2d):
                nn.init.xavier_normal_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, seq):
        batch_size, seq_len = seq.shape
        item_embs = self.item_emb(seq)
        x = item_embs.unsqueeze(1)

        out_v = F.relu(self.conv_v(x)).view(batch_size, -1)

        out_hs = []
        for conv in self.conv_h:
            out_h = F.relu(conv(x).squeeze(3))
            out_h = F.max_pool1d(out_h, out_h.size(2)).squeeze(2)
            out_hs.append(out_h)
        out_h = torch.cat(out_hs, dim=1)

        out = torch.cat([out_v, out_h], dim=1)
        out = self.dropout(out)
        out = F.relu(self.fc(out))
        out = self.ln_final(out)

        return out.unsqueeze(1).expand(-1, seq_len, -1).contiguous()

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
