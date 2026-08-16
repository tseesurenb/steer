"""TGCL4SR: Temporal Graph Contrastive Learning for Sequential Recommendation."""

import random
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from layers import HarmonicEncoder, TiTConvLayer, GraphSAGELayer, TemporalSequenceEncoder, AttNet
from graph import TITG, subgraph_to_tensors, disturb_timestamps


class TGCL4SR(nn.Module):
    """TGCL4SR model.

    Combines:
    - TITG (Temporal Item Transition Graph) for item representations
    - Temporal sequence encoder for sequence representations
    - Contrastive learning for self-supervised training
    """

    def __init__(self, num_items: int, num_users: int, args):
        super().__init__()

        self.num_items = num_items
        self.num_users = num_users
        self.embed_dim = args.dim
        self.maxlen = args.maxlen

        # TGCL4SR specific params
        self.num_heads = args.num_heads
        self.num_tit_layers = args.num_tit_layers
        self.num_seq_layers = args.num_seq_layers
        self.max_time_pos = args.max_time_pos
        self.time_scale = args.time_scale

        # Log-based temporal position parameters
        self.a = args.a
        self.c = args.c

        # Subgraph sampling params
        self.num_graph_layers = args.num_graph_layers
        self.num_neighbors = args.num_neighbors

        # Contrastive learning params
        self.tau = args.tau
        self.tau_p = args.tau_p
        self.lambda1 = args.lambda1
        self.lambda2 = args.lambda2
        self.sigma = args.sigma
        self.disturb_p = args.disturb_p

        # Use GraphSAGE layer?
        self.use_graphsage = args.use_graphsage

        # Embeddings
        self.item_embedding = nn.Embedding(num_items + 1, self.embed_dim, padding_idx=0)
        self.user_embedding = nn.Embedding(num_users + 1, self.embed_dim)

        # Time encoder
        self.time_encoder = HarmonicEncoder(self.embed_dim)

        # TiTConv layers
        self.tit_layers = nn.ModuleList([
            TiTConvLayer(self.embed_dim, self.num_heads, dropout=args.dropout)
            for _ in range(self.num_tit_layers)
        ])

        # Optional GraphSAGE layer
        self.graphsage = GraphSAGELayer(self.embed_dim, dropout=args.dropout) if self.use_graphsage else None

        # Temporal sequence encoder
        self.seq_encoder = TemporalSequenceEncoder(
            embed_dim=self.embed_dim,
            num_layers=self.num_seq_layers,
            num_heads=self.num_heads,
            max_time_pos=self.max_time_pos,
            a=self.a,
            c=self.c,
            dropout=args.dropout,
        )

        # Fusion and attention
        self.fuse_linear = nn.Linear(3 * self.embed_dim, self.embed_dim, bias=False)
        self.attnet = AttNet(self.embed_dim)

        # Graph will be set via set_training_data()
        self.titg: Optional[TITG] = None
        self.rng = random.Random(42)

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

    def set_training_data(self, user_train: Dict, user_train_ts: Dict):
        """Set training data and build TITG."""
        self.titg = TITG.build(user_train, user_train_ts, max_step=4)
        print(f"TGCL4SR: TITG built with {len(self.titg.edges):,} edges")

    def _encode_graph_view(self, graph: Dict, disturb: bool = False) -> torch.Tensor:
        """Encode graph view through TiTConv layers."""
        node_list = graph['node_list']
        src_idx = graph['src_idx']
        dst_idx = graph['dst_idx']
        user_idx = graph['user_idx']
        t1 = graph['t1']
        t2 = graph['t2']

        if disturb:
            t1, t2 = disturb_timestamps(t1, t2, p=self.disturb_p, sigma=self.sigma)

        # Scale timestamps
        if self.time_scale != 1.0:
            t1 = t1 / self.time_scale
            t2 = t2 / self.time_scale

        h = self.item_embedding(node_list)
        user_emb = self.user_embedding(user_idx)

        for layer in self.tit_layers:
            h = layer(h, src_idx, dst_idx, user_emb, t1, t2, self.time_encoder)

        if self.graphsage is not None:
            h = self.graphsage(h, src_idx, dst_idx)

        return h

    def _gather_seq_embeddings(self, node_emb: torch.Tensor, node_id_map: Dict[int, int],
                                seq_items: List[int]) -> torch.Tensor:
        """Gather sequence item embeddings from node embeddings."""
        seq_vecs = []
        for item in seq_items:
            idx = node_id_map.get(item)
            if idx is None:
                seq_vecs.append(self.item_embedding.weight[item])
            else:
                seq_vecs.append(node_emb[idx])
        return torch.stack(seq_vecs, dim=0)

    def forward_one(self, seq_items: List[int], seq_times: List[int],
                    graph1: Dict, graph2: Dict) -> Dict[str, torch.Tensor]:
        """Forward pass for a single sequence (used during training)."""
        # Encode two graph views (original)
        h1 = self._encode_graph_view(graph1, disturb=False)
        h2 = self._encode_graph_view(graph2, disturb=False)

        # Encode two graph views (perturbed for DGCL)
        h1p = self._encode_graph_view(graph1, disturb=True)
        h2p = self._encode_graph_view(graph2, disturb=True)

        # Gather sequence embeddings from each view
        H1 = self._gather_seq_embeddings(h1, graph1['node_id_map'], seq_items)
        H2 = self._gather_seq_embeddings(h2, graph2['node_id_map'], seq_items)
        H1p = self._gather_seq_embeddings(h1p, graph1['node_id_map'], seq_items)
        H2p = self._gather_seq_embeddings(h2p, graph2['node_id_map'], seq_items)

        # Global graph representations (for contrastive learning)
        z1 = H1.mean(dim=0, keepdim=True)
        z2 = H2.mean(dim=0, keepdim=True)
        z1p = H1p.mean(dim=0, keepdim=True)
        z2p = H2p.mean(dim=0, keepdim=True)

        # Sequence encoding
        device = h1.device
        seq_items_tensor = torch.tensor(seq_items, dtype=torch.long, device=device)
        seq_item_emb = self.item_embedding(seq_items_tensor).unsqueeze(0)
        R = self.seq_encoder(seq_item_emb, seq_times).squeeze(0)  # [seq_len, dim]

        # Fuse graph and sequence representations
        fused = torch.cat([H1, H2, R], dim=-1)  # [seq_len, 3*dim]
        fused = self.fuse_linear(fused).unsqueeze(0)  # [1, seq_len, dim]
        P = self.attnet(fused).squeeze(0)  # [dim]

        # Prediction scores
        logits = torch.matmul(P, self.item_embedding.weight.t())

        return {
            'logits': logits,
            'H1': H1,
            'H2': H2,
            'R': R,
            'z1': z1,
            'z2': z2,
            'z1p': z1p,
            'z2p': z2p,
        }

    def forward(self, seq, seq_ts=None):
        """Standard forward for evaluation (uses sequence encoder only)."""
        batch_size, seq_len = seq.shape
        device = seq.device

        seq_emb = self.item_embedding(seq)  # [B, L, D]

        outputs = []
        for b in range(batch_size):
            mask = seq[b] != 0
            items = seq[b][mask].tolist()
            if seq_ts is not None:
                times = seq_ts[b][mask].tolist()
                times = [int(t) for t in times]
            else:
                times = list(range(len(items)))

            if len(items) == 0:
                outputs.append(torch.zeros(seq_len, self.embed_dim, device=device))
                continue

            # item_tensor is the full padded sequence [1, seq_len]
            item_tensor = seq[b:b+1]  # [1, seq_len]

            # Pad times to match seq_len (times only has non-padding items)
            if len(times) < seq_len:
                pad_size = seq_len - len(times)
                times = [0] * pad_size + times
            elif len(times) > seq_len:
                times = times[-seq_len:]

            seq_item_emb = self.item_embedding(item_tensor)
            R = self.seq_encoder(seq_item_emb, times)
            outputs.append(R.squeeze(0))

        return torch.stack(outputs, dim=0)

    def predict(self, seq, item_indices, seq_ts=None):
        """Predict scores for candidate items."""
        seq_emb = self.forward(seq, seq_ts=seq_ts)
        seq_emb = seq_emb[:, -1, :]  # Last position [B, D]

        if item_indices.dim() == 1:
            item_emb = self.item_embedding(item_indices)
            scores = torch.matmul(seq_emb, item_emb.t())
        else:
            item_emb = self.item_embedding(item_indices)
            scores = torch.sum(seq_emb.unsqueeze(1) * item_emb, dim=-1)

        return scores

    def sample_subgraphs(self, seq_items: List[int]) -> tuple:
        """Sample two subgraphs for contrastive learning."""
        if self.titg is None:
            raise RuntimeError("TITG not built. Call set_training_data() first.")

        device = self.item_embedding.weight.device

        node_list1, edges1 = self.titg.sample_subgraph(
            seq_items, num_layers=self.num_graph_layers,
            num_neighbors=self.num_neighbors, rng=self.rng
        )
        node_list2, edges2 = self.titg.sample_subgraph(
            seq_items, num_layers=self.num_graph_layers,
            num_neighbors=self.num_neighbors, rng=self.rng
        )

        g1 = subgraph_to_tensors(node_list1, edges1, device)
        g2 = subgraph_to_tensors(node_list2, edges2, device)

        return g1, g2
