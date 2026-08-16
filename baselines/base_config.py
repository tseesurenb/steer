"""Shared configuration for all baseline models.

Usage (from within a baseline folder):
    from base_config import get_config
    args = get_config('sasrec')  # or 'caser', 'gru4rec', etc.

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
    parser.add_argument('--split', type=int, nargs=3, default=[90, 5, 5],
                        help='Train/val/test split percentages (must sum to 100)')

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
    # Global warmup: minimum epoch eligible for best-val checkpoint selection. Default 0 preserves the
    # published behaviour (each baseline takes its best checkpoint whenever it occurs -- DiffRec may peak
    # in a few epochs, SASRec peaks early on sparse data). Set >0 to measure the effect of the rule our
    # own pipeline applies to STEER. GLINT-RU and TiM4Rec define their own --warmup and are unaffected.
    parser.add_argument('--warmup', type=int, default=0,
                        help='Min epoch eligible for best-val checkpoint selection (0 = no restriction)')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--runs', type=int, default=1, help='Number of runs for benchmark')

    # Device
    parser.add_argument('--device', type=str, default='auto',
                        choices=['auto', 'cpu', 'cuda', 'mps'])

    # Logging
    parser.add_argument('--wandb', action='store_true', help='Enable wandb logging')
    parser.add_argument('--wandb_project', type=str, default=None,
                        help='Wandb project name (default: baselines_MMDD)')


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


def add_gru4rec_args(parser):
    """GRU4Rec: Session-based Recommendations with RNNs (ICLR'16)."""
    parser.add_argument('--num_layers', type=int, default=2, help='GRU layers')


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
    parser.add_argument('--loss', type=str, default='bpr', choices=['bpr', 'ce'],
                        help='Loss function: bpr (BPR loss) or ce (CrossEntropy)')
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--warmup', type=int, default=10, help='Min epochs before checkpoint selection')


def add_tim4rec_args(parser):
    """TiM4Rec: Time-aware Mamba for Sequential Recommendation (2024)."""
    parser.add_argument('--hidden_size', type=int, default=64)
    parser.add_argument('--num_layers', type=int, default=2)
    parser.add_argument('--time_dropout', type=float, default=0.0)
    # SSD layer hyperparameters
    parser.add_argument('--d_state', type=int, default=32)
    parser.add_argument('--d_conv', type=int, default=4)
    parser.add_argument('--expand', type=int, default=2)
    parser.add_argument('--head_dim', type=int, default=32)
    parser.add_argument('--chunk_size', type=int, default=32)
    parser.add_argument('--norm_eps', type=float, default=1e-5)
    # Feature flags
    parser.add_argument('--is_ffn', action='store_true', default=True)
    parser.add_argument('--no_ffn', action='store_false', dest='is_ffn')
    parser.add_argument('--is_time', action='store_true', default=True)
    parser.add_argument('--no_time', action='store_false', dest='is_time')
    parser.add_argument('--p2p_residual', action='store_true', default=True)
    parser.add_argument('--no_p2p_residual', action='store_false', dest='p2p_residual')
    parser.add_argument('--is_kai_ming_init', action='store_true', default=False)
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--warmup', type=int, default=5, help='Min epochs before checkpoint selection')
    parser.set_defaults(batch_size=2048, lr=0.001, dropout=0.4, eval_every=1)


def add_diffrec_args(parser):
    """DiffRec: Diffusion Recommender Model (SIGIR'23)."""
    parser.add_argument('--dims', type=int, nargs='+', default=[300],
                        help='Hidden dimensions for DNN')
    parser.add_argument('--emb_size', type=int, default=10, help='Timestep embedding size')
    parser.add_argument('--norm', action='store_true', help='Normalize input')
    # Diffusion parameters
    parser.add_argument('--steps', type=int, default=5, help='Diffusion steps')
    parser.add_argument('--noise_schedule', type=str, default='linear-var',
                        choices=['linear', 'linear-var', 'cosine', 'binomial'])
    parser.add_argument('--noise_scale', type=float, default=0.1)
    parser.add_argument('--noise_min', type=float, default=0.0001)
    parser.add_argument('--noise_max', type=float, default=0.02)
    parser.add_argument('--sampling_noise', action='store_true', help='Add noise during sampling')
    parser.add_argument('--sampling_steps', type=int, default=0,
                        help='Sampling steps (0 = use training steps)')
    parser.add_argument('--reweight', action='store_true', help='Reweight loss')
    parser.add_argument('--mean_type', type=str, default='x0', choices=['x0', 'eps'],
                        help='Model predicts x0 or epsilon')


def add_tgcl4sr_args(parser):
    """TGCL4SR: Temporal Graph Contrastive Learning (AAAI'24)."""
    parser.add_argument('--num_heads', type=int, default=2)
    parser.add_argument('--num_tit_layers', type=int, default=2)
    parser.add_argument('--num_seq_layers', type=int, default=2)
    parser.add_argument('--max_time_pos', type=int, default=512)
    parser.add_argument('--time_scale', type=float, default=86400.0, help='Seconds per day')
    # Log-based temporal position
    parser.add_argument('--a', type=float, default=100.0, help='Temporal position scale')
    parser.add_argument('--c', type=float, default=60000.0, help='Temporal position offset')
    # Subgraph sampling
    parser.add_argument('--num_graph_layers', type=int, default=2, help='Sample depth M')
    parser.add_argument('--num_neighbors', type=int, default=20, help='Sample size N per node')
    # Caching
    parser.add_argument('--use_cache', action='store_true', help='Use pre-sampled subgraphs')
    parser.add_argument('--num_cache_samples', type=int, default=10)
    parser.add_argument('--edge_dropout', type=float, default=0.3)
    # Contrastive learning
    parser.add_argument('--tau', type=float, default=0.5, help='SGCL temperature')
    parser.add_argument('--tau_p', type=float, default=0.5, help='DGCL temperature')
    parser.add_argument('--lambda1', type=float, default=1.0, help='TGCL loss weight')
    parser.add_argument('--lambda2', type=float, default=0.1, help='MMD loss weight')
    parser.add_argument('--sigma', type=float, default=0.1, help='Timestamp perturbation std')
    parser.add_argument('--disturb_p', type=float, default=0.5, help='Perturbation probability')
    parser.add_argument('--use_graphsage', type=bool, default=True)
    parser.add_argument('--max_samples', type=int, default=0, help='Max samples per epoch (0=all)')


def add_ticoserec_args(parser):
    """TiCoSeRec: Time-aware Contrastive Sequential Recommendation (2022)."""
    parser.add_argument('--hidden_size', type=int, default=64)
    parser.add_argument('--n_layers', type=int, default=2)
    parser.add_argument('--n_heads', type=int, default=2)
    parser.add_argument('--inner_size', type=int, default=256)
    parser.add_argument('--hidden_dropout_prob', type=float, default=0.5)
    parser.add_argument('--attn_dropout_prob', type=float, default=0.5)
    parser.add_argument('--hidden_act', type=str, default='gelu')
    parser.add_argument('--layer_norm_eps', type=float, default=1e-12)
    parser.add_argument('--initializer_range', type=float, default=0.02)
    parser.add_argument('--max_seq_length', type=int, default=50)
    # Data Augmentation
    parser.add_argument('--augment_threshold', type=int, default=4)
    parser.add_argument('--augment_type_for_short', type=str, default='SIM')
    parser.add_argument('--crop_mode', type=str, default='minimum', choices=['minimum', 'maximum'])
    parser.add_argument('--crop_rate', type=float, default=0.4)
    parser.add_argument('--mask_mode', type=str, default='maximum', choices=['minimum', 'maximum', 'random'])
    parser.add_argument('--mask_rate', type=float, default=0.7)
    parser.add_argument('--reorder_mode', type=str, default='minimum', choices=['minimum', 'maximum'])
    parser.add_argument('--reorder_rate', type=float, default=0.5)
    parser.add_argument('--substitute_mode', type=str, default='minimum', choices=['minimum', 'maximum'])
    parser.add_argument('--substitute_rate', type=float, default=0.2)
    parser.add_argument('--insert_mode', type=str, default='maximum', choices=['minimum', 'maximum'])
    parser.add_argument('--insert_rate', type=float, default=0.4)
    parser.add_argument('--max_insert_num_per_pos', type=int, default=1)
    parser.add_argument('--n_views', type=int, default=5)
    parser.add_argument('--similarity_model_name', type=str, default='ItemCF_IUF')
    # Contrastive Learning
    parser.add_argument('--temperature', type=float, default=1.0)
    parser.add_argument('--rec_weight', type=float, default=1.0)
    parser.add_argument('--cf_weight', type=float, default=0.1)
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--augmentation_warm_up_epochs', type=int, default=350)
    parser.set_defaults(epochs=300, batch_size=256, lr=0.001, l2_decay=0.0, eval_every=10)


# =============================================================================
# Registry and main config function
# =============================================================================

MODEL_ARGS = {
    'sasrec': add_sasrec_args,
    'tisasrec': add_tisasrec_args,
    'caser': add_caser_args,
    'gru4rec': add_gru4rec_args,
    'lightgcn': add_lightgcn_args,
    'tale': add_tale_args,
    'glintru': add_glintru_args,
    'tim4rec': add_tim4rec_args,
    'diffrec': add_diffrec_args,
    'tgcl4sr': add_tgcl4sr_args,
    'ticoserec': add_ticoserec_args,
}


def get_config(model_name):
    """Get config for a specific model.

    Args:
        model_name: Model name (sasrec, caser, gru4rec, etc.)

    Returns:
        Parsed arguments namespace
    """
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
