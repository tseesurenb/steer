"""Canonical train/eval protocol, shared by every experiment."""
import copy
import torch

from evaluator import evaluate
from trainer import Trainer
from utils import set_seed, get_model, setup_model
from data import get_data_loaders


def train_select(args, device, data_path=None, verbose=True, return_val=False):
    """Train a model and return it with the BEST-VALIDATION checkpoint restored."""
    import os
    set_seed(args.seed)
    if data_path is None:
        data_path = os.path.join('data', 'gold', args.dataset_folder, f'{args.dataset_folder}-time.txt')
    train_loader, dataset_info = get_data_loaders(data_path, args)
    args.num_users = dataset_info['num_users']

    model = get_model(args.model, dataset_info['num_items'], args).to(device)
    setup_model(model, args, dataset_info, device)
    trainer = Trainer(model, train_loader, args, device)
    user_val = dataset_info['user_val']

    eval_every = getattr(args, 'eval', 5)
    warmup = getattr(args, 'warmup', 20)
    early = getattr(args, 'early', None)          # None => NO early stopping (the published behaviour)

    best_val_score = (0.0, 0.0)
    best_state, best_epoch, best_ndcg, patience = None, 0, 0.0, 0

    for epoch in range(1, args.epochs + 1):
        loss = trainer.train_epoch()
        if epoch % eval_every:
            continue
        ndcg, hr, _ = evaluate(model, dataset_info, args.maxlen, device, user_eval=user_val)
        score = (round(ndcg[10], 4), round(hr[10], 5))       # HR breaks NDCG ties
        is_best = epoch >= warmup and score > best_val_score
        if verbose:
            print(f"    ep{epoch}: loss={loss:.4f} val NDCG@10={ndcg[10]:.4f} HR@10={hr[10]:.4f}"
                  f"{' *' if is_best else ''}", flush=True)
        if is_best:
            best_val_score, best_ndcg = score, ndcg[10]
            best_state = copy.deepcopy(model.state_dict())
            best_epoch, patience = epoch, 0
        elif epoch >= warmup:
            patience += 1
        if early is not None and patience >= early:
            if verbose:
                print(f"    early stop at epoch {epoch}", flush=True)
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    if verbose:
        print(f"    -> best epoch {best_epoch} (val NDCG@10={best_ndcg:.4f})", flush=True)
    if return_val:
        return model, dataset_info, args, best_ndcg
    return model, dataset_info, args


def make_args(model, dataset, folder, seed, epochs, cfg, t_mode='', **overrides):
    """Build the standard argument namespace so every experiment configures models identically."""
    import argparse
    a = argparse.Namespace(
        model=model, dataset=dataset, dataset_folder=folder,
        dim=64, batch_size=512, t_mode=t_mode, t_tau=86400.0,
        no_pos=False, i_idx=False, u_tsabs=False, u_tsrel='none', i_tsabs=False, i_tsrel=False,
        seed=seed, eval=5, warmup=20, early=None,           # early=None => run all epochs
        split=[90, 5, 5], train_ratio=.9, val_ratio=.05,
        epochs=epochs, **cfg)
    for k, v in overrides.items():
        setattr(a, k, v)
    return a
