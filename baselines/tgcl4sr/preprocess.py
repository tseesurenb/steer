"""TGCL4SR Preprocessing: Pre-sample subgraphs for faster training.

Usage:
    python preprocess.py --dataset ml-1m --num_samples 50 --workers 32

This pre-samples subgraph pairs for each training sequence and caches them
to disk, avoiding expensive dynamic sampling during training.
"""
import os
import sys
import random
import pickle
import argparse
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import cpu_count
from tqdm import tqdm

# Add parent directory for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data import get_data
from graph import TITG, Edge

# Script directory for cache storage
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_CACHE_DIR = os.path.join(_SCRIPT_DIR, 'cache')
_DEFAULT_DATA_DIR = os.path.join(_SCRIPT_DIR, '..', '..', 'data', 'gold')


def get_cache_path(dataset, num_samples, num_layers, num_neighbors, edge_dropout=0.0):
    """Get cache file path for dataset."""
    os.makedirs(_CACHE_DIR, exist_ok=True)
    if edge_dropout > 0:
        filename = f"{dataset}_s{num_samples}_l{num_layers}_n{num_neighbors}_d{int(edge_dropout*100)}.pkl"
    else:
        filename = f"{dataset}_s{num_samples}_l{num_layers}_n{num_neighbors}.pkl"
    return os.path.join(_CACHE_DIR, filename)


def _sample_subgraph_fast(seq_items, edges_array, adj, num_layers, num_neighbors, rng, edge_dropout=0.0):
    """Fast subgraph sampling using numpy arrays with optional edge dropout.

    Args:
        edge_dropout: Probability of dropping each edge (0.0 = no dropout)
    """
    nodes = set(seq_items)
    sampled_edge_indices = []
    frontier = list(seq_items)

    for _ in range(num_layers):
        next_frontier = []
        for node in frontier:
            edge_indices = adj.get(node)
            if not edge_indices:
                continue

            # Apply edge dropout - filter out dropped edges
            if edge_dropout > 0:
                edge_indices = [e for e in edge_indices if rng.random() > edge_dropout]
                if not edge_indices:
                    continue

            n_edges = len(edge_indices)
            if n_edges >= num_neighbors:
                sampled = rng.sample(edge_indices, num_neighbors)
            else:
                sampled = [rng.choice(edge_indices) for _ in range(num_neighbors)]
            for idx in sampled:
                sampled_edge_indices.append(idx)
                dst = edges_array[idx, 1]  # dst is column 1
                nodes.add(dst)
                next_frontier.append(dst)
        frontier = next_frontier

    node_list = list(nodes)
    # Convert edge indices to Edge objects
    edges = [Edge(src=int(edges_array[i, 0]), dst=int(edges_array[i, 1]),
                  user=int(edges_array[i, 2]), t1=float(edges_array[i, 3]),
                  t2=float(edges_array[i, 4])) for i in sampled_edge_indices]
    return node_list, edges


def _process_batch(batch_data):
    """Process a batch of samples."""
    batch_indices, batch_seq_items, edges_array, adj, config, base_seed = batch_data

    results = []
    for i, (idx, seq_items) in enumerate(zip(batch_indices, batch_seq_items)):
        rng = random.Random(base_seed + idx)
        subgraph_pairs = []

        for _ in range(config['num_samples']):
            node_list1, edges1 = _sample_subgraph_fast(
                seq_items, edges_array, adj,
                config['num_graph_layers'], config['num_neighbors'], rng
            )
            node_list2, edges2 = _sample_subgraph_fast(
                seq_items, edges_array, adj,
                config['num_graph_layers'], config['num_neighbors'], rng
            )
            subgraph_pairs.append((node_list1, edges1, node_list2, edges2))

        results.append((idx, subgraph_pairs))

    return results


def preprocess_subgraphs(args):
    """Pre-sample subgraphs using batched single-process approach (fast)."""
    print(f"TGCL4SR Preprocessing: {args.dataset}")
    print(f"  Samples per sequence: {args.num_samples}")
    print(f"  Graph layers: {args.num_graph_layers}, Neighbors: {args.num_neighbors}")

    # Load data
    dataset_info = get_data(args)
    user_train = dataset_info['user_train']
    user_train_ts = dataset_info['user_train_ts']

    # Build TITG
    print("\nBuilding TITG graph...")
    titg = TITG.build(user_train, user_train_ts, max_step=4)
    print(f"  TITG edges: {len(titg.edges):,}")

    # Convert edges to numpy array for faster access
    print("  Converting to numpy arrays...")
    edges_array = np.array([
        (e.src, e.dst, e.user, e.t1, e.t2) for e in titg.edges
    ], dtype=np.float64)

    # Build training samples
    print("\nBuilding training samples...")
    samples = []
    maxlen = args.maxlen

    for user_id, items in user_train.items():
        times = user_train_ts.get(user_id, list(range(len(items))))
        for k in range(1, len(items)):
            seq_items = items[:k]
            seq_times = times[:k]
            if len(seq_items) > maxlen:
                seq_items = seq_items[-maxlen:]
                seq_times = seq_times[-maxlen:]
            target = items[k]
            samples.append((user_id, seq_items, seq_times, target))

    print(f"  Total samples: {len(samples):,}")

    config = {
        'num_samples': args.num_samples,
        'num_graph_layers': args.num_graph_layers,
        'num_neighbors': args.num_neighbors,
    }

    # Single-process with optimized sampling
    print(f"\nPre-sampling {args.num_samples} subgraph pairs per sample...")
    if args.edge_dropout > 0:
        print(f"  Edge dropout: {args.edge_dropout:.0%}")

    cache = {}
    base_seed = args.seed

    for idx, (user_id, seq_items, seq_times, target) in enumerate(tqdm(samples, ncols=80)):
        rng = random.Random(base_seed + idx)
        subgraph_pairs = []

        for _ in range(args.num_samples):
            node_list1, edges1 = _sample_subgraph_fast(
                seq_items, edges_array, titg.adj,
                args.num_graph_layers, args.num_neighbors, rng, args.edge_dropout
            )
            node_list2, edges2 = _sample_subgraph_fast(
                seq_items, edges_array, titg.adj,
                args.num_graph_layers, args.num_neighbors, rng, args.edge_dropout
            )
            subgraph_pairs.append((node_list1, edges1, node_list2, edges2))

        cache[idx] = subgraph_pairs

    # Save cache
    cache_path = get_cache_path(args.dataset, args.num_samples, args.num_graph_layers, args.num_neighbors, args.edge_dropout)
    print(f"\nSaving cache to: {cache_path}")

    cache_data = {
        'samples': samples,
        'subgraphs': cache,
        'config': {
            'dataset': args.dataset,
            'num_samples': args.num_samples,
            'num_graph_layers': args.num_graph_layers,
            'num_neighbors': args.num_neighbors,
            'edge_dropout': args.edge_dropout,
            'maxlen': args.maxlen,
        }
    }

    with open(cache_path, 'wb') as f:
        pickle.dump(cache_data, f)

    cache_size_mb = os.path.getsize(cache_path) / (1024 * 1024)
    print(f"  Cache size: {cache_size_mb:.1f} MB")
    print("Done!")

    return cache_path


def load_cache(dataset, num_samples, num_layers, num_neighbors, edge_dropout=0.0):
    """Load pre-sampled subgraphs from cache."""
    cache_path = get_cache_path(dataset, num_samples, num_layers, num_neighbors, edge_dropout)
    if not os.path.exists(cache_path):
        return None
    with open(cache_path, 'rb') as f:
        return pickle.load(f)


def main():
    parser = argparse.ArgumentParser(prog="TGCL4SR Preprocess")
    parser.add_argument('--dataset', type=str, default='ml-1m')
    parser.add_argument('--data_dir', type=str, default=_DEFAULT_DATA_DIR)
    parser.add_argument('--split', type=int, nargs=3, default=[90, 5, 5])
    parser.add_argument('--maxlen', type=int, default=50)
    parser.add_argument('--num_samples', type=int, default=50, help='Subgraph pairs per sequence')
    parser.add_argument('--num_graph_layers', type=int, default=2)
    parser.add_argument('--num_neighbors', type=int, default=20)
    parser.add_argument('--edge_dropout', type=float, default=0.3, help='Edge dropout rate (0.0-1.0)')
    parser.add_argument('--seed', type=int, default=42)

    args = parser.parse_args()
    args.train_ratio = args.split[0] / 100.0
    args.val_ratio = args.split[1] / 100.0

    preprocess_subgraphs(args)


if __name__ == '__main__':
    main()
