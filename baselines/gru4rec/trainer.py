"""Trainer for GRU4Rec."""
import torch
from tqdm import tqdm


class Trainer:
    """Training loop for GRU4Rec."""

    def __init__(self, model, train_loader, args, device):
        self.model = model
        self.train_loader = train_loader
        self.args = args
        self.device = device
        self.optimizer = torch.optim.Adam(
            model.parameters(), lr=args.lr, weight_decay=args.l2_decay
        )
        self.epoch = 0

    def train_epoch(self):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        pbar = tqdm(self.train_loader, desc=f'Epoch {self.epoch}', ncols=80, leave=False)
        for batch in pbar:
            user_ids, seq, pos, neg = [x.to(self.device) for x in batch]
            seq = seq.squeeze(1) if seq.dim() == 3 else seq
            pos = pos.squeeze(1) if pos.dim() == 3 else pos
            neg = neg.squeeze(1) if neg.dim() == 3 else neg

            self.optimizer.zero_grad()
            loss = self.model.compute_loss(seq, pos, neg)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            num_batches += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        self.epoch += 1
        return total_loss / max(num_batches, 1)
