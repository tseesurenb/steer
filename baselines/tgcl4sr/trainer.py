"""Custom Trainer for TGCL4SR with contrastive learning."""

import os
import random
from typing import Dict, List, Tuple, Optional

import torch
import torch.nn.functional as F
from tqdm import tqdm

from losses import tgcl_loss, mmd_loss
from graph import subgraph_to_tensors, Edge


class TGCL4SRTrainer:
    """Custom trainer for TGCL4SR model.

    Handles:
    - Subgraph sampling for each training sample (or loading from cache)
    - Contrastive learning losses (SGCL, DGCL)
    - MMD loss for graph-sequence alignment
    - Standard recommendation loss (cross-entropy)
    """

    def __init__(self, model, args, device, user_train: Dict, user_train_ts: Dict, cache_data: Optional[Dict] = None):
        """Initialize TGCL4SR trainer.

        Args:
            model: TGCL4SR model
            args: Configuration
            device: torch device
            user_train: Training sequences
            user_train_ts: Training timestamps
            cache_data: Pre-sampled subgraphs (optional, from preprocess.py)
        """
        self.model = model
        self.args = args
        self.device = device
        self.user_train = user_train
        self.user_train_ts = user_train_ts

        # Use cached data if available
        self.use_cache = cache_data is not None
        if self.use_cache:
            print("TGCL4SR: Using pre-sampled subgraphs from cache")
            self.train_samples = cache_data['samples']
            self.cached_subgraphs = cache_data['subgraphs']
            self.num_cached_samples = cache_data['config']['num_samples']
        else:
            print("TGCL4SR: Using dynamic subgraph sampling (slower)")
            self.train_samples = self._build_train_samples()
            self.cached_subgraphs = None
            self.num_cached_samples = 0

        # Set up model
        self.model.set_training_data(user_train, user_train_ts)
        self.model.to(device)

        # Optimizer
        self.optimizer = torch.optim.Adam(
            model.parameters(),
            lr=args.lr,
            betas=(0.9, 0.98),
            weight_decay=args.l2_decay
        )

        self.epoch = 0
        self.rng = random.Random(args.seed if hasattr(args, 'seed') else 42)

        # Loss weights from model
        self.lambda1 = model.lambda1
        self.lambda2 = model.lambda2
        self.tau = model.tau
        self.tau_p = model.tau_p

        # Batch size for contrastive learning
        self.batch_size = args.batch_size

        # Max training samples per epoch
        self.max_samples = args.max_samples

    def _build_train_samples(self) -> List[Tuple]:
        """Build training samples from user sequences."""
        samples = []
        maxlen = self.args.maxlen

        for user_id, items in self.user_train.items():
            times = self.user_train_ts.get(user_id, list(range(len(items))))

            # Create samples with sliding window
            for k in range(1, len(items)):
                seq_items = items[:k]
                seq_times = times[:k]

                # Truncate to maxlen
                if len(seq_items) > maxlen:
                    seq_items = seq_items[-maxlen:]
                    seq_times = seq_times[-maxlen:]

                target = items[k]
                samples.append((user_id, seq_items, seq_times, target))

        return samples

    def _get_subgraphs_from_cache(self, sample_idx: int) -> Tuple[Dict, Dict]:
        """Get subgraph pair from cache."""
        # Pick random pre-sampled pair
        pair_idx = self.rng.randint(0, self.num_cached_samples - 1)
        node_list1, edges1, node_list2, edges2 = self.cached_subgraphs[sample_idx][pair_idx]

        # Convert to tensors
        g1 = subgraph_to_tensors(node_list1, edges1, self.device)
        g2 = subgraph_to_tensors(node_list2, edges2, self.device)

        return g1, g2

    def train_epoch(self) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        n_batches = 0

        # Create indexed samples for cache lookup
        indexed_samples = list(enumerate(self.train_samples))
        self.rng.shuffle(indexed_samples)

        # Optionally limit samples per epoch
        if self.max_samples > 0 and len(indexed_samples) > self.max_samples:
            indexed_samples = indexed_samples[:self.max_samples]

        num_batches = (len(indexed_samples) + self.batch_size - 1) // self.batch_size
        pbar = tqdm(range(0, len(indexed_samples), self.batch_size),
                    desc=f'Epoch {self.epoch}', ncols=80, leave=False, total=num_batches)

        for batch_start in pbar:
            batch = indexed_samples[batch_start:batch_start + self.batch_size]

            self.optimizer.zero_grad()

            # Collect batch outputs
            batch_z1 = []
            batch_z2 = []
            batch_z1p = []
            batch_z2p = []
            sr_loss = 0.0
            mmd_total = 0.0

            for sample_idx, (user_id, seq_items, seq_times, target) in batch:
                # Get subgraphs from cache or sample dynamically
                if self.use_cache:
                    g1, g2 = self._get_subgraphs_from_cache(sample_idx)
                else:
                    g1, g2 = self.model.sample_subgraphs(seq_items)

                # Forward pass
                outputs = self.model.forward_one(seq_items, seq_times, g1, g2)
                logits = outputs['logits']

                # Recommendation loss (cross-entropy)
                target_tensor = torch.tensor([target], dtype=torch.long, device=self.device)
                sr_loss = sr_loss + F.cross_entropy(logits.unsqueeze(0), target_tensor)

                # MMD loss (graph-sequence alignment)
                mmd_total = mmd_total + mmd_loss(outputs['R'], outputs['H1'])
                mmd_total = mmd_total + mmd_loss(outputs['R'], outputs['H2'])

                # Collect representations for contrastive loss
                batch_z1.append(outputs['z1'])
                batch_z2.append(outputs['z2'])
                batch_z1p.append(outputs['z1p'])
                batch_z2p.append(outputs['z2p'])

            if not batch_z1:
                continue

            # Stack representations
            z1 = torch.cat(batch_z1, dim=0)
            z2 = torch.cat(batch_z2, dim=0)
            z1p = torch.cat(batch_z1p, dim=0)
            z2p = torch.cat(batch_z2p, dim=0)

            # Average losses
            batch_len = len(batch)
            sr_loss = sr_loss / batch_len
            mmd_total = mmd_total / batch_len

            # Contrastive loss
            tgcl = tgcl_loss(z1, z2, z1p, z2p, tau=self.tau, tau_p=self.tau_p)

            # Total loss
            loss = sr_loss + self.lambda1 * tgcl + self.lambda2 * mmd_total
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            n_batches += 1
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        self.epoch += 1
        return total_loss / max(n_batches, 1)
