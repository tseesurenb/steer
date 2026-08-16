"""PrepRec baseline — a standalone model row, not a feature swap.

PrepRec ("A Pre-trained Zero-shot Sequential Recommendation Framework via Popularity Dynamics",
RecSys 2024) is the closest prior work to the candidate side. Swapping their features into OUR re-ranker answers "are their features
better than ours" -- it does not answer "is their MODEL better than ours". This does.

WHAT IS REIMPLEMENTED. PrepRec's defining choice is that item representations come from POPULARITY
DYNAMICS instead of item-ID embeddings -- that is what makes it transferable/zero-shot. We keep exactly
that: the item table is a small MLP over [coarse percentile, fine percentile, log lifetime popularity],
computed causally at the train cutoff. Everything else -- transformer stack, BPR loss, trainer, evaluator,
chronological split, best-val checkpoint, full ranking -- is byte-identical to the SASRec baseline,
because this file is a clone of it with only the item table replaced.

Running their released code instead would evaluate under THEIR protocol and produce numbers that cannot
share a table with ours. Every other baseline here is a wrapped reimplementation for the same reason.

HONEST LABEL for the paper: "PrepRec (popularity-dynamics item representations, reimplemented in our
harness)". Not their pre-trained cross-domain checkpoint, and we do not claim it is.
"""
import sys
import os
import copy
import torch
import random
import numpy as np

# Add parent directory for shared utils
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import setup_logging

from config import get_config
from data import get_data_loaders
from model import SASRec
from trainer import Trainer
from evaluator import evaluate


def get_device(device_arg):
    if device_arg == 'auto':
        if torch.cuda.is_available():
            return torch.device('cuda')
        elif torch.backends.mps.is_available():
            return torch.device('mps')
        return torch.device('cpu')
    return torch.device(device_arg)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)



# ---------------------------------------------------------------- PrepRec item representations
import numpy as _np
import torch.nn as _nn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))), 'scripts'))
from true_dynamics import load_gold as _load_gold, TrueDynamics as _TrueDyn
from preprec_features import preprec_plus_static as _pp


def build_pop_feats(dataset_folder, num_items):
    """Causal popularity-dynamics features at the TRAIN cutoff (t < 90%)."""
    dpath = os.path.join('data', 'gold', dataset_folder, dataset_folder + '-time.txt')
    U, I, T, C, A = _load_gold(dpath)
    ni = int(I.max())
    cut = T.min() + 0.90 * (T.max() - T.min())
    dyn = _TrueDyn(I, T, C, ni, cut)
    order = _np.argsort(T, kind='stable')
    it = {}
    for j, t in zip(I[order], T[order]):
        if 0 < j <= ni:
            it.setdefault(int(j), []).append(float(t))
    it = {j: _np.asarray(v) for j, v in it.items()}
    F, _ = _pp(it, dyn.alpha, ni, cut)
    if len(F) < num_items + 1:
        F = _np.vstack([F, _np.zeros((num_items + 1 - len(F), F.shape[1]))])
    return F[:num_items + 1]


class PrepRec(SASRec):
    """SASRec whose item embedding table is produced from popularity dynamics, not item ids."""

    def __init__(self, num_items, args, feats):
        super().__init__(num_items, args)
        f = torch.as_tensor(feats, dtype=torch.float32)
        f = (f - f.mean(0, keepdim=True)) / (f.std(0, keepdim=True) + 1e-8)
        self.register_buffer('pop_feats', f)
        self.pop_proj = _nn.Sequential(
            _nn.Linear(f.shape[1], args.dim), _nn.GELU(), _nn.Linear(args.dim, args.dim))
        # freeze the id table; it is replaced, not used
        self.item_emb.weight.requires_grad_(False)
        _nn.init.zeros_(self.item_emb.weight)

    def _table(self):
        t = self.pop_proj(self.pop_feats)
        return torch.cat([torch.zeros_like(t[:1]), t[1:]], 0)

    def forward(self, *a, **k):
        self.item_emb.weight.data.copy_(self._table().detach())
        return super().forward(*a, **k)

    def get_item_embeddings(self):
        return self._table()


def run_single(args, run_idx, device):
    """Run a single experiment and return test metrics."""
    seed = args.seed + run_idx
    set_seed(seed)
    print(f"\n{'='*60}")
    print(f"Run {run_idx + 1}/{args.runs} (seed={seed})")
    print('='*60)

    train_loader, dataset_info = get_data_loaders(args)
    feats = build_pop_feats(args.dataset, dataset_info['num_items'])
    model = PrepRec(dataset_info['num_items'], args, feats).to(device)
    trainer = Trainer(model, train_loader, args, device)

    best_ndcg = 0.0
    best_state = None
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):
        loss = trainer.train_epoch()

        if epoch % args.eval_every == 0:
            results = evaluate(model, dataset_info, args, device)
            print(f"Epoch {epoch}: Loss={loss:.4f}, Val NDCG@10={results['ndcg@10']:.4f}, HR@10={results['hr@10']:.4f}")

            if epoch >= getattr(args, 'warmup', 0) and results['ndcg@10'] > best_ndcg:
                best_ndcg = results['ndcg@10']
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = epoch

    # Test with best model
    if best_state is not None:
        model.load_state_dict(best_state)
    test_results = evaluate(model, dataset_info, args, device, user_eval=dataset_info['user_test'])

    B, E = "\033[1m", "\033[0m"
    print(f"{B}Test (best epoch {best_epoch}): NDCG@10={test_results['ndcg@10']:.4f}, HR@10={test_results['hr@10']:.4f}{E}")

    del model, trainer, best_state
    torch.cuda.empty_cache()

    return {
        'ndcg': {5: test_results['ndcg@5'], 10: test_results['ndcg@10'], 20: test_results['ndcg@20']},
        'hr': {5: test_results['hr@5'], 10: test_results['hr@10'], 20: test_results['hr@20']},
        'recall': {5: test_results['recall@5'], 10: test_results['recall@10'], 20: test_results['recall@20']},
        'best_epoch': best_epoch
    }


def aggregate_results(all_results):
    """Compute mean and std from multiple runs."""
    metrics = {}
    ks = [5, 10, 20]

    for metric_name in ['ndcg', 'hr', 'recall']:
        for k in ks:
            values = [r[metric_name][k] for r in all_results]
            metrics[f'{metric_name}@{k}'] = {
                'mean': np.mean(values),
                'std': np.std(values),
                'values': values
            }

    epochs = [r['best_epoch'] for r in all_results]
    metrics['epochs'] = {'mean': np.mean(epochs), 'values': epochs}
    return metrics


def print_results(metrics, args):
    """Print formatted results table."""
    epochs = metrics['epochs']
    epochs_str = ', '.join([str(int(e)) for e in epochs['values']])

    print(f"\n{'='*70}")
    print(f"BENCHMARK RESULTS ({args.runs} runs): SASRec | {args.dataset}")
    print(f"Best epochs: [{epochs_str}] (avg: {epochs['mean']:.1f})")
    print('='*70)

    print(f"\n{'Metric':<12} {'Mean':>10} {'Std':>10} {'Values'}")
    print('-'*60)

    for k in [5, 10, 20]:
        for metric in ['hr', 'ndcg', 'recall']:
            name = f'{metric}@{k}'
            m = metrics[name]
            values_str = ', '.join([f'{v:.4f}' for v in m['values']])
            print(f"{name:<12} {m['mean']:>10.4f} {m['std']:>10.4f}   [{values_str}]")
        if k != 20:
            print('-'*60)

    # LaTeX format
    print(f"\n--- LaTeX format (HR@10 & NDCG@10) ---")
    hr10 = metrics['hr@10']
    ndcg10 = metrics['ndcg@10']
    print(f"{hr10['mean']:.4f}$\\pm${hr10['std']:.4f} & {ndcg10['mean']:.4f}$\\pm${ndcg10['std']:.4f}")

    # Compact format
    print(f"\n--- Compact format ---")
    print(f"HR@10:   {hr10['mean']:.4f} +/- {hr10['std']:.4f}")
    print(f"NDCG@10: {ndcg10['mean']:.4f} +/- {ndcg10['std']:.4f}")

    print(f"\n--- Command ---")
    print(f"python {' '.join(sys.argv)}")


def main():
    args = get_config()
    log_path, logger = setup_logging(args, 'sasrec')

    device = get_device(args.device)
    print(f"Using device: {device}")
    print(f"Running {args.runs} experiments with seeds {args.seed} to {args.seed + args.runs - 1}")

    try:
        all_results = []
        for run_idx in range(args.runs):
            result = run_single(args, run_idx, device)
            all_results.append(result)

        metrics = aggregate_results(all_results)
        print_results(metrics, args)
    finally:
        logger.close()
        print(f"Log saved to: {log_path}")


if __name__ == '__main__':
    main()
