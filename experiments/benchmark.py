"""Run an experiment over multiple seeds and report mean and std."""
import os
import sys

_src_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src')
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

import copy
import torch
import numpy as np
from config import get_config
from data import get_data_loaders
from evaluator import evaluate
from trainer import Trainer
from utils import set_seed, get_device, get_model, init_wandb, setup_model, get_experiment_summary, setup_logging


def run_single(args, run_idx, device, wandb_log=False):
    seed = args.seed + run_idx
    set_seed(seed)
    print(f"\n{'='*60}")
    print(f"Run {run_idx + 1}/{args.runs} (seed={seed})")
    print('='*60)

    data_path = os.path.join('data', 'gold', args.dataset_folder, f'{args.dataset_folder}-time.txt')
    train_loader, dataset_info = get_data_loaders(data_path, args)
    args.num_users = dataset_info['num_users']

    model = get_model(args.model, dataset_info['num_items'], args).to(device)
    setup_model(model, args, dataset_info, device)
    trainer = Trainer(model, train_loader, args, device)
    user_val = dataset_info['user_val']

    best_val_score = (0.0, 0.0)  # (ndcg, hr), hr breaks ties
    best_state = None
    best_epoch = 0
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        loss = trainer.train_epoch()
        if epoch % args.eval != 0:
            continue
        ndcg, hr, _ = evaluate(model, dataset_info, args.maxlen, device, user_eval=user_val)

        current_score = (round(ndcg[10], 4), round(hr[10], 5))
        is_best = epoch >= args.warmup and current_score > best_val_score
        marker = " *" if is_best else ""
        print(f"Epoch {epoch}: Loss={loss:.4f}, Val NDCG@10={ndcg[10]:.4f}, Val HR@10={hr[10]:.4f}{marker}")

        if wandb_log:
            import wandb
            wandb.log({"epoch": epoch, "run": run_idx, "loss": loss,
                       "val/ndcg10": ndcg[10], "val/hr10": hr[10]})

        if is_best:
            best_val_score = current_score
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            patience_counter = 0
        elif epoch >= args.warmup:
            patience_counter += 1

        if args.early is not None and patience_counter >= args.early:
            print(f"Early stopping at epoch {epoch} (no improvement for {args.early} eval cycles)")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    if getattr(args, 'dump_per_user', None):
        ndcg, hr, recall, pu = evaluate(model, dataset_info, args.maxlen, device, per_user=True)
        path = f"{args.dump_per_user}_seed{seed}.npz"
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        np.savez(path, **{k: np.asarray(v) for k, v in pu.items()})
        print(f"  per-user saved: {path}")
    else:
        ndcg, hr, recall = evaluate(model, dataset_info, args.maxlen, device)
    B, E = "\033[1m", "\033[0m"
    print(f"{B}Test (best epoch {best_epoch}): NDCG@10={ndcg[10]:.4f}, HR@10={hr[10]:.4f}{E}")

    del model, trainer, best_state
    torch.cuda.empty_cache()
    return {'ndcg': ndcg, 'hr': hr, 'recall': recall, 'best_epoch': best_epoch}


def aggregate_results(all_results):
    metrics = {}
    for metric_name in ['ndcg', 'hr', 'recall']:
        for k in [5, 10, 20]:
            values = [r[metric_name][k] for r in all_results]
            metrics[f'{metric_name}@{k}'] = {'mean': np.mean(values), 'std': np.std(values), 'values': values}
    epochs = [r['best_epoch'] for r in all_results]
    metrics['epochs'] = {'mean': np.mean(epochs), 'values': epochs}
    return metrics


def print_benchmark_results(metrics, args):
    exp_summary = get_experiment_summary(args)
    epochs = metrics['epochs']
    epochs_str = ', '.join([str(int(e)) for e in epochs['values']])

    print(f"\n{'='*70}")
    print(f"BENCHMARK RESULTS ({args.runs} runs): {exp_summary}")
    print(f"Best epochs: [{epochs_str}] (avg: {epochs['mean']:.1f})")
    print('='*70)

    print(f"\n{'Metric':<12} {'Mean':>10} {'± Std':>10} {'Values'}")
    print('-'*60)
    for k in [5, 10, 20]:
        for metric in ['hr', 'ndcg', 'recall']:
            name = f'{metric}@{k}'
            m = metrics[name]
            values_str = ', '.join([f'{v:.4f}' for v in m['values']])
            print(f"{name:<12} {m['mean']:>10.4f} {m['std']:>10.4f}   [{values_str}]")
        if k != 20:
            print('-'*60)

    hr10, ndcg10 = metrics['hr@10'], metrics['ndcg@10']
    print(f"\n--- LaTeX format (HR@10 & NDCG@10) ---")
    print(f"{hr10['mean']:.4f}$\\pm${hr10['std']:.4f} & {ndcg10['mean']:.4f}$\\pm${ndcg10['std']:.4f}")

    print(f"\n--- Compact format ---")
    print(f"HR@10:   {hr10['mean']:.4f} ± {hr10['std']:.4f}")
    print(f"NDCG@10: {ndcg10['mean']:.4f} ± {ndcg10['std']:.4f}")
    print(f"Epochs:  {epochs['mean']:.1f} avg [{epochs_str}]")

    print(f"\n--- Command ---")
    print(f"python {' '.join(sys.argv)}")


def main():
    args = get_config()
    if args.runs < 1:
        raise ValueError("--runs must be at least 1")

    log_path, logger = setup_logging(args)
    try:
        device = get_device(args.device)
        print(f"Using device: {device}")
        print(f"Running {args.runs} experiments with seeds {args.seed} to {args.seed + args.runs - 1}")

        if args.wandb:
            os.environ['WANDB_SILENT'] = 'true'
            args.wandb_group = f"{args.model}_{args.dataset}_benchmark"
            init_wandb(args)

        all_results = []
        for run_idx in range(args.runs):
            result = run_single(args, run_idx, device, wandb_log=args.wandb)
            all_results.append(result)
            if args.wandb:
                import wandb
                wandb.log({f"test/run_{run_idx}/{m}{k}": result[m][k]
                           for m in ['ndcg', 'hr', 'recall'] for k in [5, 10, 20]})

        metrics = aggregate_results(all_results)
        print_benchmark_results(metrics, args)

        if args.wandb:
            import wandb
            wandb.log({f"final/{m}{k}_{s}": metrics[f'{m}@{k}'][s]
                       for m in ['ndcg', 'hr', 'recall'] for k in [5, 10, 20] for s in ['mean', 'std']})
            run_url = wandb.run.get_url() if wandb.run else None
            wandb.finish(quiet=True)
            if run_url:
                print(f"\nwandb: {run_url}")
    finally:
        logger.close()
        torch.cuda.empty_cache()
        print(f"Log saved to: {log_path}")


if __name__ == '__main__':
    main()
