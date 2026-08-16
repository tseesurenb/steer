"""TITG: Temporal Item Transition Graph for TGCL4SR."""

import random
from dataclasses import dataclass
from typing import Dict, List, Tuple
import torch


@dataclass
class Edge:
    """Edge in TITG with source, destination, user, and timestamps."""
    src: int
    dst: int
    user: int
    t1: float
    t2: float


class TITG:
    """Temporal Item Transition Graph.

    Builds a graph where edges represent item transitions within user sequences.
    Each edge stores temporal information (t1, t2) for the transition.
    """

    def __init__(self, edges: List[Edge], adj: Dict[int, List[int]]):
        self.edges = edges
        self.adj = adj

    @classmethod
    def build(cls, user_train: Dict[int, List[int]], user_train_ts: Dict[int, List[int]],
              max_step: int = 4) -> 'TITG':
        """Build TITG from training data.

        Args:
            user_train: Dict mapping user_id to list of item_ids
            user_train_ts: Dict mapping user_id to list of timestamps
            max_step: Maximum step size for transitions (default: 4)

        Returns:
            TITG instance
        """
        edges: List[Edge] = []
        adj: Dict[int, List[int]] = {}

        for user_id, items in user_train.items():
            times = user_train_ts.get(user_id, [0] * len(items))
            for i in range(len(items)):
                src = items[i]
                t1 = times[i]
                for eps in range(1, max_step + 1):
                    j = i + eps
                    if j >= len(items):
                        break
                    dst = items[j]
                    t2 = times[j]
                    edge = Edge(src=src, dst=dst, user=user_id, t1=t1, t2=t2)
                    idx = len(edges)
                    edges.append(edge)
                    adj.setdefault(src, []).append(idx)

        return cls(edges=edges, adj=adj)

    def sample_subgraph(
        self,
        seq_items: List[int],
        num_layers: int = 2,
        num_neighbors: int = 20,
        rng: random.Random = None,
    ) -> Tuple[List[int], List[Edge]]:
        """Sample a subgraph centered on sequence items.

        Args:
            seq_items: List of item IDs in the sequence
            num_layers: Number of GNN layers (hops)
            num_neighbors: Number of neighbors to sample per node
            rng: Random number generator

        Returns:
            Tuple of (node_list, edges)
        """
        if rng is None:
            rng = random.Random()

        nodes = set(seq_items)
        edges: List[Edge] = []
        frontier = list(seq_items)

        for _ in range(num_layers):
            next_frontier = []
            for node in frontier:
                edge_indices = self.adj.get(node)
                if not edge_indices:
                    continue
                if len(edge_indices) >= num_neighbors:
                    sampled = rng.sample(edge_indices, num_neighbors)
                else:
                    sampled = [rng.choice(edge_indices) for _ in range(num_neighbors)]
                for idx in sampled:
                    e = self.edges[idx]
                    edges.append(e)
                    nodes.add(e.dst)
                    next_frontier.append(e.dst)
            frontier = next_frontier

        node_list = list(nodes)
        return node_list, edges


def subgraph_to_tensors(node_list: List[int], edges: List[Edge], device: torch.device) -> Dict:
    """Convert subgraph to tensor format.

    Args:
        node_list: List of node IDs in subgraph
        edges: List of edges in subgraph
        device: Target device

    Returns:
        Dict with tensors: node_list, src_idx, dst_idx, user_idx, t1, t2, node_id_map
    """
    node_id_map = {nid: i for i, nid in enumerate(node_list)}
    src_idx = []
    dst_idx = []
    user_idx = []
    t1 = []
    t2 = []

    for e in edges:
        if e.src not in node_id_map or e.dst not in node_id_map:
            continue
        src_idx.append(node_id_map[e.src])
        dst_idx.append(node_id_map[e.dst])
        user_idx.append(e.user)
        t1.append(float(e.t1))
        t2.append(float(e.t2))

    # Handle empty edges case
    if len(src_idx) == 0:
        src_idx = [0]
        dst_idx = [0]
        user_idx = [0]
        t1 = [0.0]
        t2 = [0.0]

    return {
        'node_list': torch.tensor(node_list, dtype=torch.long, device=device),
        'src_idx': torch.tensor(src_idx, dtype=torch.long, device=device),
        'dst_idx': torch.tensor(dst_idx, dtype=torch.long, device=device),
        'user_idx': torch.tensor(user_idx, dtype=torch.long, device=device),
        't1': torch.tensor(t1, dtype=torch.float, device=device),
        't2': torch.tensor(t2, dtype=torch.float, device=device),
        'node_id_map': node_id_map,
    }


def disturb_timestamps(t1: torch.Tensor, t2: torch.Tensor, p: float, sigma: float):
    """Add Gaussian noise to timestamps for DGCL.

    Args:
        t1, t2: Timestamp tensors
        p: Probability of adding noise to each timestamp
        sigma: Standard deviation of Gaussian noise

    Returns:
        Perturbed timestamp tensors
    """
    if p <= 0:
        return t1, t2
    noise_mask1 = torch.rand_like(t1).le(p)
    noise_mask2 = torch.rand_like(t2).le(p)
    noise1 = torch.randn_like(t1) * sigma
    noise2 = torch.randn_like(t2) * sigma
    t1_new = torch.where(noise_mask1, t1 + noise1, t1)
    t2_new = torch.where(noise_mask2, t2 + noise2, t2)
    return t1_new, t2_new
