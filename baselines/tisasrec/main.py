"""TiSASRec: Time Interval Aware Self-Attentive Sequential Recommendation.

Reference: Li et al., WSDM 2020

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
from model import TiSASRec
from trainer import Trainer
from evaluator import evaluate, print_results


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


def main():
    args = get_config()
    set_seed(args.seed)
    device = get_device(args.device)
    print(f"Using device: {device}")

    if args.wandb:
        os.environ['WANDB_SILENT'] = 'true'
        import wandb
        wandb.init(project=args.wandb_project, name=f"TiSASRec_{args.dataset}",
                   config=vars(args), dir="/tmp")

    train_loader, dataset_info = get_data_loaders(args)
    model = TiSASRec(dataset_info['num_items'], args).to(device)
    print(f"Model: TiSASRec (dim={args.dim}, blocks={args.blocks}, time_span={args.time_span})")

    trainer = Trainer(model, train_loader, args, device)
    best_ndcg, best_model, best_epoch = 0.0, None, 0

    for epoch in range(1, args.epochs + 1):
        loss = trainer.train_epoch()

        if epoch % args.eval_every == 0:
            results = evaluate(model, dataset_info, args, device)
            print(f"Epoch {epoch}: Loss={loss:.4f}, Val NDCG@10={results['ndcg@10']:.4f}, HR@10={results['hr@10']:.4f}")

            if args.wandb:
                wandb.log({"epoch": epoch, "loss": loss, "val/ndcg10": results['ndcg@10'], "val/hr10": results['hr@10']})

            if results['ndcg@10'] > best_ndcg:
                best_ndcg = results['ndcg@10']
                best_model = copy.deepcopy(model.state_dict())
                best_epoch = epoch

    print("\n" + "=" * 60)
    print(f"TEST RESULTS: TiSASRec | {args.dataset}")
    print("=" * 60)

    if best_model:
        model.load_state_dict(best_model)
    test_results = evaluate(model, dataset_info, args, device, user_eval=dataset_info['user_test'])
    print(f"Best epoch: {best_epoch}")
    print_results(test_results)

    if args.wandb:
        wandb.log({"test/ndcg10": test_results['ndcg@10'], "test/hr10": test_results['hr@10'], "best_epoch": best_epoch})
        run_url = wandb.run.get_url() if wandb.run else None
        wandb.finish(quiet=True)
        if run_url:
            print(f"\nwandb: {run_url}")


if __name__ == '__main__':
    main()
