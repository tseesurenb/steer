"""Shared configuration for all baseline models.

Each baseline's config.py is a thin wrapper that calls get_config with the model name.
"""
import os
import argparse
from datetime import datetime

# Default data directory (relative to any baseline folder)
_BASELINES_DIR = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_DATA_DIR = os.path.join(_BASELINES_DIR, '..', 'data', 'gold')


def add_common_args(parser):
    """Add arguments common to all models."""
    # Data
    parser.add_argument('--dataset', type=str, default='ml-1m')
    parser.add_argument('--data_dir', type=str, default=_DEFAULT_DATA_DIR)
    parser.add_argument('--split', type=int, nargs=3, default=[90, 5, 5], help='train/val/test percentages')

    # Model (standardized for fair comparison)
    parser.add_argument('--dim', type=int, default=64, help='Embedding dimension')

    # Training (standardized defaults for fair comparison)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=512)
    parser.add_argument('--lr', type=float, default=0.0001)
    parser.add_argument('--l2_decay', type=float, default=0.0)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--maxlen', type=int, default=100)
    parser.add_argument('--eval_every', type=int, default=5)
    # Default 0 = each baseline takes its best-validation checkpoint whenever it occurs.
    parser.add_argument('--warmup', type=int, default=0, help='min epoch eligible for checkpoint selection')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--runs', type=int, default=1, help='Number of runs for benchmark')

    # Device
    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cpu', 'cuda', 'mps'])

    # Logging
    parser.add_argument('--wandb', action='store_true', help='Enable wandb logging')
    parser.add_argument('--wandb_project', type=str, default=None)


# =============================================================================
# Model-specific arguments
# =============================================================================

def add_sasrec_args(parser):
    """SASRec: Self-Attentive Sequential Recommendation (ICDM'18)."""
    parser.add_argument('--blocks', type=int, default=2)
    parser.add_argument('--heads', type=int, default=1)


def add_tisasrec_args(parser):
    """TiSASRec: Time Interval Aware SASRec (WSDM'20)."""
    parser.add_argument('--blocks', type=int, default=2)
    parser.add_argument('--heads', type=int, default=1)
    parser.add_argument('--time_span', type=int, default=512, help='Max time interval for embedding')


def add_caser_args(parser):
    """Caser: Personalized Top-N Sequential Recommendation (WSDM'18)."""
    parser.add_argument('--nh', type=int, default=16, help='Horizontal filters')
    parser.add_argument('--nv', type=int, default=4, help='Vertical filters')


def add_lightgcn_args(parser):
    """LightGCN: Simplifying and Powering GCN (SIGIR'20)."""
    parser.add_argument('--num_layers', type=int, default=3, help='GCN layers')


def add_tale_args(parser):
    """TALE: Time-Aware Logarithmic Embedding (CIKM'21)."""
    parser.add_argument('--min_count', type=int, default=0, help='Min interactions per item')
    parser.add_argument('--reg', type=float, default=200.0, help='L2 regularization')
    parser.add_argument('--tau_train', type=float, default=0.001, help='Training time decay')
    parser.add_argument('--tau_inf', type=float, default=256.0, help='Inference position decay')
    parser.add_argument('--c', type=float, default=0.3, help='Minimum weight threshold')
    parser.add_argument('--beta', type=float, default=0.01, help='Popularity exponent')
    parser.set_defaults(device='cpu')  # TALE runs on CPU


def add_glintru_args(parser):
    """GLINT-RU: Gated Linear Attention with Rotary Position (2024)."""
    parser.add_argument('--hidden_size', type=int, default=64)
    parser.add_argument('--num_layers', type=int, default=1)
    parser.add_argument('--n_heads', type=int, default=2)
    parser.add_argument('--attn_dropout', type=float, default=0.5)
    parser.add_argument('--layer_norm_eps', type=float, default=1e-12)
    parser.add_argument('--loss', type=str, default='bpr', choices=['bpr', 'ce'])
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--warmup', type=int, default=10, help='Min epochs before checkpoint selection')


def add_diffrec_args(parser):
    """DiffRec: Diffusion Recommender Model (SIGIR'23)."""
    parser.add_argument('--dims', type=int, nargs='+', default=[300], help='DNN hidden dimensions')
    parser.add_argument('--emb_size', type=int, default=10, help='Timestep embedding size')
    parser.add_argument('--norm', action='store_true', help='Normalize input')
    # Diffusion parameters
    parser.add_argument('--steps', type=int, default=5, help='Diffusion steps')
    parser.add_argument('--noise_schedule', type=str, default='linear-var', choices=['linear', 'linear-var', 'cosine', 'binomial'])
    parser.add_argument('--noise_scale', type=float, default=0.1)
    parser.add_argument('--noise_min', type=float, default=0.0001)
    parser.add_argument('--noise_max', type=float, default=0.02)
    parser.add_argument('--sampling_noise', action='store_true', help='Add noise during sampling')
    parser.add_argument('--sampling_steps', type=int, default=0, help='0 = use training steps')
    parser.add_argument('--reweight', action='store_true', help='Reweight loss')
    parser.add_argument('--mean_type', type=str, default='x0', choices=['x0', 'eps'])


# =============================================================================
# Registry and main config function
# =============================================================================

MODEL_ARGS = {
    'sasrec': add_sasrec_args,
    'tisasrec': add_tisasrec_args,
    'caser': add_caser_args,
    'lightgcn': add_lightgcn_args,
    'tale': add_tale_args,
    'glintru': add_glintru_args,
    'diffrec': add_diffrec_args,
}


def get_config(model_name):
    """Get config for a specific model."""
    model_name = model_name.lower()
    if model_name not in MODEL_ARGS:
        raise ValueError(f"Unknown model: {model_name}. Available: {list(MODEL_ARGS.keys())}")

    parser = argparse.ArgumentParser(prog=model_name.upper())
    add_common_args(parser)
    MODEL_ARGS[model_name](parser)

    args = parser.parse_args()

    # Set default wandb project
    if args.wandb and args.wandb_project is None:
        args.wandb_project = f"baselines_{datetime.now().strftime('%m%d')}"

    # Validate split
    if sum(args.split) != 100:
        parser.error(f'--split must sum to 100, got {sum(args.split)}')
    args.train_ratio = args.split[0] / 100.0
    args.val_ratio = args.split[1] / 100.0

    # DiffRec-specific post-processing
    if model_name == 'diffrec':
        if args.sampling_steps == 0:
            args.sampling_steps = args.steps

    return args
