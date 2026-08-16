"""DiffRec: Diffusion Recommendation.

Reference: Wang et al., SIGIR 2023

Usage:
    python main.py --dataset ml-1m --epochs 200
    python main.py --dataset ml-1m --epochs 200 --wandb
"""
import os
import torch
import random
import numpy as np
import copy

from config import get_config
from data import get_data_loaders
from model import DNN, GaussianDiffusion
from trainer import Trainer
from evaluator import evaluate, print_results


def get_device(device_arg):
    """Get torch device based on argument and availability."""
    if device_arg == 'auto':
        if torch.cuda.is_available():
            return torch.device('cuda')
        elif torch.backends.mps.is_available():
            return torch.device('mps')
        return torch.device('cpu')
    return torch.device(device_arg)


def set_seed(seed):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model_and_diffusion(num_items, args, device):
    """Build DNN model and GaussianDiffusion."""
    # Build dimensions: [num_items] + dims + [num_items]
    # DNN expects in_dims and out_dims where out_dims[0] == in_dims[-1]
    in_dims = [num_items + 1] + args.dims
    out_dims = args.dims[::-1] + [num_items + 1]

    model = DNN(
        in_dims=in_dims,
        out_dims=out_dims,
        emb_size=args.emb_size,
        time_type="cat",
        norm=args.norm,
        dropout=args.dropout
    ).to(device)

    diffusion = GaussianDiffusion(
        mean_type=args.mean_type_enum,
        noise_schedule=args.noise_schedule,
        noise_scale=args.noise_scale,
        noise_min=args.noise_min,
        noise_max=args.noise_max,
        steps=args.steps,
        device=device
    )

    return model, diffusion


def main():
    args = get_config()
    set_seed(args.seed)
    device = get_device(args.device)
    print(f"Using device: {device}")

    # Initialize wandb
    if args.wandb:
        os.environ['WANDB_SILENT'] = 'true'
        import wandb
        wandb.init(
            project=args.wandb_project,
            name=f"DiffRec_{args.dataset}",
            config=vars(args),
            dir="/tmp"
        )

    # Load data
    train_loader, dataset_info = get_data_loaders(args)

    # Create model and diffusion
    num_items = dataset_info['num_items']
    model, diffusion = build_model_and_diffusion(num_items, args, device)
    print(f"Model: DiffRec (dims={args.dims}, steps={args.steps}, noise={args.noise_scale})")

    # Trainer
    trainer = Trainer(model, diffusion, train_loader, args, device)

    # Training loop
    best_ndcg = 0.0
    best_model = None
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):
        loss = trainer.train_epoch()

        if epoch % args.eval_every == 0:
            results = evaluate(model, diffusion, dataset_info, args, device)
            print(f"Epoch {epoch}: Loss={loss:.4f}, Val NDCG@10={results['ndcg@10']:.4f}, HR@10={results['hr@10']:.4f}")

            if args.wandb:
                import wandb
                wandb.log({
                    "epoch": epoch,
                    "loss": loss,
                    "val/ndcg10": results['ndcg@10'],
                    "val/hr10": results['hr@10'],
                })

            if results['ndcg@10'] > best_ndcg:
                best_ndcg = results['ndcg@10']
                best_model = copy.deepcopy(model.state_dict())
                best_epoch = epoch

    # Test
    print("\n" + "=" * 60)
    print(f"TEST RESULTS: DiffRec | {args.dataset}")
    print("=" * 60)

    if best_model is not None:
        model.load_state_dict(best_model)

    test_results = evaluate(model, diffusion, dataset_info, args, device,
                            user_eval=dataset_info['user_test'])
    print(f"Best epoch: {best_epoch}")
    print_results(test_results)

    if args.wandb:
        import wandb
        wandb.log({
            "test/ndcg10": test_results['ndcg@10'],
            "test/hr10": test_results['hr@10'],
            "best_epoch": best_epoch,
        })
        run_url = wandb.run.get_url() if wandb.run else None
        wandb.finish(quiet=True)
        if run_url:
            print(f"\nwandb: {run_url}")


if __name__ == '__main__':
    main()
