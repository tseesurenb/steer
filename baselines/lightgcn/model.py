"""LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation.

Reference: He et al., SIGIR 2020
"""
import torch
from torch import nn


class LightGCN(nn.Module):
    """LightGCN model."""

    def __init__(self, num_users, num_items, args):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.d_model = args.dim
        self.num_layers = args.num_layers

        self.user_emb = nn.Embedding(num_users + 1, self.d_model, padding_idx=0)
        self.item_emb = nn.Embedding(num_items + 1, self.d_model, padding_idx=0)

        nn.init.xavier_uniform_(self.user_emb.weight[1:])
        nn.init.xavier_uniform_(self.item_emb.weight[1:])

        self.register_buffer('edge_index', None)
        self.register_buffer('norm_weight', None)

    def set_graph(self, edge_index, edge_weight, device):
        """Set up the normalized adjacency matrix."""
        edge_index = edge_index.to(device)
        edge_weight = edge_weight.to(device)
        n_nodes = self.num_users + self.num_items + 2
        row, col = edge_index

        deg = torch.zeros(n_nodes, device=device)
        deg.scatter_add_(0, row, edge_weight)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
        norm_weight = deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]

        self.register_buffer('edge_index', edge_index)
        self.register_buffer('norm_weight', norm_weight)

    def compute_embeddings(self):
        """Compute final embeddings via graph convolution."""
        all_emb = torch.cat([self.user_emb.weight, self.item_emb.weight], dim=0)

        if self.edge_index is None:
            return all_emb[:self.num_users + 1], all_emb[self.num_users + 1:]

        all_embs = [all_emb]
        row, col = self.edge_index
        x = all_emb

        for _ in range(self.num_layers):
            src_emb = x[col] * self.norm_weight.unsqueeze(-1)
            out = torch.zeros_like(x)
            out.scatter_add_(0, row.unsqueeze(-1).expand_as(src_emb), src_emb)
            x = out
            all_embs.append(x)

        final_emb = torch.stack(all_embs, dim=0).mean(dim=0)
        return final_emb[:self.num_users + 1], final_emb[self.num_users + 1:]

    def predict(self, user_ids, item_indices):
        """Predict scores for given user-item pairs."""
        users, items = self.compute_embeddings()
        user_emb = users[user_ids.squeeze(-1)]

        if item_indices.dim() == 1:
            return torch.matmul(user_emb, items[item_indices].t())
        return torch.sum(user_emb.unsqueeze(1) * items[item_indices], dim=-1)

    def compute_loss(self, user_ids, seq, pos, neg):
        """BPR loss."""
        users, items = self.compute_embeddings()

        user_emb = users[user_ids.squeeze(-1)]
        user_emb = user_emb.unsqueeze(1).expand(-1, pos.shape[1], -1)

        pos_emb = items[pos]
        neg_emb = items[neg]

        pos_logits = torch.sum(user_emb * pos_emb, dim=-1)
        neg_logits = torch.sum(user_emb * neg_emb, dim=-1)

        mask = (pos != 0).float()
        loss = -torch.log(torch.sigmoid(pos_logits - neg_logits) + 1e-24) * mask
        return loss.sum() / mask.sum()

    def get_user_embeddings(self):
        users, _ = self.compute_embeddings()
        return users

    def get_item_embeddings(self):
        _, items = self.compute_embeddings()
        return items
