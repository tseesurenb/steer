"""TiCoSeRec Trainer with contrastive learning."""
import torch
from torch.optim import Adam
from tqdm import tqdm

from modules import NCELoss


class Trainer:
    """Trainer for TiCoSeRec with contrastive learning."""

    def __init__(self, model, train_loader, args, device):
        self.model = model
        self.train_loader = train_loader
        self.args = args
        self.device = device

        self.optimizer = Adam(
            model.parameters(),
            lr=args.lr,
            betas=(args.adam_beta1, args.adam_beta2),
            weight_decay=args.weight_decay
        )

        self.cf_criterion = NCELoss(args.temperature, device)

    def cross_entropy(self, seq_out, pos_ids, neg_ids):
        """Cross-entropy loss for recommendation."""
        pos_emb = self.model.item_embedding(pos_ids)
        neg_emb = self.model.item_embedding(neg_ids)

        pos = pos_emb.view(-1, pos_emb.size(2))
        neg = neg_emb.view(-1, neg_emb.size(2))
        seq_emb = seq_out.view(-1, self.args.hidden_size)

        pos_logits = torch.sum(pos * seq_emb, -1)
        neg_logits = torch.sum(neg * seq_emb, -1)

        istarget = (pos_ids > 0).view(-1).float()
        loss = torch.sum(
            - torch.log(torch.sigmoid(pos_logits) + 1e-24) * istarget
            - torch.log(1 - torch.sigmoid(neg_logits) + 1e-24) * istarget
        ) / torch.sum(istarget)

        return loss

    def contrastive_loss(self, aug_views):
        """Contrastive loss between augmented views."""
        view1, view2 = aug_views
        view1 = view1.to(self.device)
        view2 = view2.to(self.device)

        out1 = self.model.transformer_encoder(view1)
        out2 = self.model.transformer_encoder(view2)

        # Flatten
        out1_flat = out1.view(out1.size(0), -1)
        out2_flat = out2.view(out2.size(0), -1)

        return self.cf_criterion(out1_flat, out2_flat)

    def train_epoch(self, verbose=True):
        self.model.train()
        total_loss = 0.0

        loader = tqdm(self.train_loader, desc='Training', leave=False) if verbose else self.train_loader
        for batch in loader:
            user_ids, seqs, pos, neg, aug_views = batch
            seqs = seqs.to(self.device)
            pos = pos.to(self.device)
            neg = neg.to(self.device)

            # Recommendation loss
            seq_out = self.model.transformer_encoder(seqs)
            rec_loss = self.cross_entropy(seq_out, pos, neg)

            # Contrastive loss
            cl_loss = self.contrastive_loss(aug_views)

            # Joint loss
            loss = self.args.rec_weight * rec_loss + self.args.cf_weight * cl_loss

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()

        return total_loss / len(self.train_loader)
