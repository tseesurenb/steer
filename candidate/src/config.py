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
    parser.add_argument('--split', type=int, nargs=3, default=[90, 5, 5],
                        metavar=('TRAIN', 'VAL', 'TEST'), help='split percentages, must sum to 100')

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
    parser.add_argument('--warmup', type=int, default=20,
                        help='minimum epochs before checkpoint selection')
    parser.add_argument('--early', type=int, default=None,
                        help='early-stopping patience, default runs all epochs')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--runs', type=int, default=3, help='seeds per benchmark')
    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cpu', 'cuda', 'mps'])

    # Temporal signal toggles
    parser.add_argument('--i_idx', action='store_true',
                        help='encode item adoption rank as a sinusoidal position')
    parser.add_argument('--u_tsabs', action='store_true',
                        help='sinusoidal encoding of interaction absolute time')
    parser.add_argument('--u_tsrel', type=str, default='none',
                        choices=['none', 'gap', 'tenure', 'both'],
                        help='user-relative time: inter-event gap, tenure, or both')
    parser.add_argument('--i_tsabs', action='store_true',
                        help='sinusoidal encoding of item first-adoption time')
    parser.add_argument('--i_tsrel', action='store_true',
                        help='log-linear encoding of item age')

    # Temporal encoding
    parser.add_argument('--no_pos', action='store_true', help='disable positional encoding')
    parser.add_argument('--add_pos_all', action='store_true', help='position embedding on Q, K and V')
    parser.add_argument('--add_pos_q', action='store_true', help='position embedding on Q (default)')
    parser.add_argument('--add_pos_k', action='store_true', help='position embedding on K')
    parser.add_argument('--add_pos_v', action='store_true', help='position embedding on V')
    parser.add_argument('--uniform_routing', action='store_true',
                        help='uniform 1/3 feature-to-path weights instead of learned')
    parser.add_argument('--t_mode', type=str, default='lnAC_WHYM',
                        help='temporal features, e.g. flnAC_HWYM: f first, l last, n users, '
                             'A age, C count, then cyclic H hour, W week, M month, Y year')

    # Output
    parser.add_argument('--dump_per_user', type=str, default=None,
                        help='directory prefix for per-user test metric dumps, one .npz per seed')
    parser.add_argument('--wandb', action='store_true')
    parser.add_argument('--wandb_project', type=str, default=None)

    args = parser.parse_args()

    if sum(args.split) != 100:
        parser.error(f'--split must sum to 100, got {sum(args.split)}')
    args.train_ratio = args.split[0] / 100.0
    args.val_ratio = args.split[1] / 100.0
    args.test_ratio = args.split[2] / 100.0

    args.t_tau = 86400.0  # base period: one day in seconds
    args.dataset_folder = DATASET_MAP[args.dataset]

    return args
