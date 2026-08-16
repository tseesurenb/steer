"""Trainer for DiffRec."""
import torch
from tqdm import tqdm


class Trainer:
    """Training loop for DiffRec."""

    def __init__(self, model, diffusion, train_loader, args, device):
        self.model = model
        self.diffusion = diffusion
        self.train_loader = train_loader
        self.args = args
        self.device = device
        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=args.l2_decay
        )
        self.epoch = 0

        # AMP (mixed precision) for faster training on CUDA
        self.use_amp = device.type == 'cuda' and not getattr(args, 'no_amp', False)
        self.scaler = torch.amp.GradScaler('cuda', enabled=self.use_amp)
        self.non_blocking = device.type == 'cuda'

    def train_epoch(self):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        pbar = tqdm(self.train_loader, desc=f'Epoch {self.epoch}', ncols=80, leave=False)
        for batch in pbar:
            batch = batch.to(self.device, non_blocking=self.non_blocking)

            self.optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast('cuda', enabled=self.use_amp):
                losses = self.diffusion.training_losses(self.model, batch, reweight=self.args.reweight)
                loss = losses["loss"].mean()

            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += loss.item()
            num_batches += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        self.epoch += 1
        return total_loss / max(num_batches, 1)
