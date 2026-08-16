"""CANONICAL train/eval protocol — the SINGLE source of truth for every experiment.

WHY THIS FILE EXISTS
--------------------
An audit found **26 files with their own training loop**. They had silently diverged, and one
divergence corrupted results: our research harness used (a) early stopping at patience 8 and (b) a 3,000-user
validation SUBSAMPLE for per-epoch checkpoint selection, while `benchmark.py` (which produced the published
STEER/SASRec numbers) used neither. STEER on 30Music has its best validation checkpoints at epochs
125/170/180/200, so patience-8 stopped training BEFORE the optimum: the same model measured 0.0592 in the
research harness vs 0.0623 via benchmark.py.

Worse, an accidental control showed the failure mode can INVERT a conclusion: with an undertrained backbone
(30 epochs) an added input-side feature appeared to help (+1.5%); at full training (150 epochs) the SAME
feature hurt (-2.2%).

RULE FROM NOW ON: no experiment implements its own training loop. Everything calls `train_select()` here.

THE PROTOCOL (identical to src/benchmark.py::run_single, which produced the published numbers)
----------------------------------------------------------------------------------------------
  * train for `epochs` epochs
  * every `eval_every` epochs, evaluate on the FULL validation set (evaluator.evaluate, full-ranking)
  * only checkpoints at epoch >= `warmup` are eligible (prevents early false peaks)
  * selection score = (round(NDCG@10, 4), round(HR@10, 5)) — HR breaks NDCG ties
  * early stopping DISABLED by default (`early=None`) — must be opted into explicitly
  * restore the best-validation checkpoint, then evaluate ONCE on test

Validation selects everything (hyperparameters AND epoch); test is touched exactly once.
"""
import copy
import torch

from evaluator import evaluate
from trainer import Trainer
from utils import set_seed, get_model, setup_model
from data import get_data_loaders


def train_select(args, device, data_path=None, verbose=True, return_val=False):
    """Train a model and return it with the BEST-VALIDATION checkpoint restored.

    This is byte-for-byte the selection logic of `benchmark.py::run_single` (minus wandb/per-user dumps).
    Use this everywhere instead of hand-rolling a loop.

    Args:
        args: namespace with model, dataset_folder, epochs, eval, warmup, maxlen, early, seed, ...
        device: torch device
        data_path: optional override; defaults to data/gold/<folder>/<folder>-time.txt
        return_val: also return the best validation NDCG@10

    Returns:
        (model, dataset_info, args) — or (model, dataset_info, args, best_val_ndcg) if return_val
    """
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


def test_once(model, dataset_info, args, device, per_user=False):
    """Evaluate the (already best-checkpoint-restored) model ONCE on the held-out test set."""
    if per_user:
        return evaluate(model, dataset_info, args.maxlen, device, per_user=True)
    return evaluate(model, dataset_info, args.maxlen, device)


def make_args(model, dataset, folder, seed, epochs, cfg, t_mode='', **overrides):
    """Build the standard argument namespace so every experiment configures models identically."""
    import argparse
    a = argparse.Namespace(
        model=model, dataset=dataset, dataset_folder=folder,
        dim=64, batch_size=512, t_mode=t_mode, t_tau=86400.0,
        no_pos=False, i_idx=False, u_tsabs=False, u_tsrel='none', i_tsabs=False, i_tsrel=False,
        seed=seed, eval=5, warmup=20, early=None,           # early=None => run all epochs
        split=[90, 5, 5], train_ratio=.9, val_ratio=.05, test_ratio=.05,
        epochs=epochs, **cfg)
    for k, v in overrides.items():
        setattr(a, k, v)
    return a
