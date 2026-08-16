import argparse

DATASET_MAP = {
    'ml-1m': 'ml-1m',
    'beauty': 'aws-beauty',
    'health': 'aws-health',
    '30m': '30m',
}


def get_config():
    parser = argparse.ArgumentParser(prog="Sequential Recommendation Framework")

    # Data
    parser.add_argument('--dataset', type=str, default='ml-1m', choices=list(DATASET_MAP))
    parser.add_argument('--split', type=int, nargs=3, default=[90, 5, 5], help='train/val/test percentages')

    # Model
    parser.add_argument('--model', type=str, default='steer', choices=['steer', 'sasrec'])
    parser.add_argument('--dim', type=int, default=64)
    parser.add_argument('--maxlen', type=int, default=35)
    parser.add_argument('--dropout', type=float, default=0.7)
    parser.add_argument('--blocks', type=int, default=2)
    parser.add_argument('--heads', type=int, default=1)

    # Training
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=512)
    parser.add_argument('--lr', type=float, default=0.0001)
    parser.add_argument('--l2_decay', type=float, default=0.001)
    parser.add_argument('--eval', type=int, default=5, help='evaluate every N epochs')
    parser.add_argument('--warmup', type=int, default=20, help='min epochs before checkpoint selection')
    parser.add_argument('--early', type=int, default=None, help='early-stopping patience')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--runs', type=int, default=3, help='seeds per benchmark')
    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cpu', 'cuda', 'mps'])

    # Temporal signals
    parser.add_argument('--i_idx', action='store_true', help='item adoption rank, sinusoidal')
    parser.add_argument('--u_tsabs', action='store_true', help='absolute interaction time, sinusoidal')
    parser.add_argument('--u_tsrel', type=str, default='none', choices=['none', 'gap', 'tenure', 'both'])
    parser.add_argument('--i_tsabs', action='store_true', help='item first-adoption time, sinusoidal')
    parser.add_argument('--i_tsrel', action='store_true', help='item age, log-linear')
    parser.add_argument('--no_pos', action='store_true', help='disable positional encoding')
    parser.add_argument('--add_pos_all', action='store_true', help='position embedding on Q, K and V')
    parser.add_argument('--add_pos_q', action='store_true', help='position embedding on Q (default)')
    parser.add_argument('--add_pos_k', action='store_true', help='position embedding on K')
    parser.add_argument('--add_pos_v', action='store_true', help='position embedding on V')
    parser.add_argument('--uniform_routing', action='store_true', help='uniform 1/3 weights instead of learned')
    parser.add_argument('--t_mode', type=str, default='lnAC_WHYM', help='feature string, e.g. flnAC_HWYM')

    # Output
    parser.add_argument('--dump_per_user', type=str, default=None, help='prefix for per-user metric dumps')
    parser.add_argument('--wandb', action='store_true')
    parser.add_argument('--wandb_project', type=str, default=None)

    args = parser.parse_args()

    if sum(args.split) != 100:
        parser.error(f'--split must sum to 100, got {sum(args.split)}')
    args.train_ratio = args.split[0] / 100.0
    args.val_ratio = args.split[1] / 100.0
    args.test_ratio = args.split[2] / 100.0

    args.t_tau = 86400.0  # one day in seconds
    args.dataset_folder = DATASET_MAP[args.dataset]

    return args
