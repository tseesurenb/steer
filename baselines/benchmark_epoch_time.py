"""Time Analysis: Compare training and test time across all baselines.

Runs 1 epoch of training + test evaluation for each model.

Usage:
    python baselines/time_analysis.py --dataset ml-1m
    python baselines/time_analysis.py --dataset aws-beauty
    python baselines/time_analysis.py --dataset aws-health --epochs 3
"""
import os
import sys
import time
import argparse
import importlib.util
import torch
import random
import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
_DEFAULT_DATA_DIR = os.path.join(_PROJECT_ROOT, 'data', 'gold')

# Best configs per dataset (from hyperparameter search / papers)
BEST_CONFIGS = {
    'steer': {
        'ml-1m': {'maxlen': 35, 'dropout': 0.15, 't_mode': 'lnAC_WHYM'},
        'aws-beauty': {'maxlen': 10, 'dropout': 0.6, 't_mode': 'lnAC_WHYM'},
        'aws-health': {'maxlen': 10, 'dropout': 0.7, 't_mode': 'lnAC_WHYM'},
    },
    'sasrec': {
        'ml-1m': {'maxlen': 200, 'dropout': 0.5, 'blocks': 3, 'lr': 0.0001},
        'aws-beauty': {'maxlen': 50, 'dropout': 0.5, 'lr': 0.0001},
        'aws-health': {'maxlen': 100, 'dropout': 0.5, 'blocks': 2, 'lr': 0.0005},
    },
    'tisasrec': {
        'ml-1m': {'maxlen': 100, 'time_span': 256, 'dropout': 0.3, 'lr': 0.0001},
        'aws-beauty': {'maxlen': 50, 'time_span': 256, 'dropout': 0.2, 'lr': 0.0001},
        'aws-health': {'maxlen': 50, 'time_span': 512, 'dropout': 0.2, 'lr': 0.0005},
    },
    'caser': {
        'ml-1m': {'maxlen': 50, 'nh': 8, 'nv': 2, 'dropout': 0.2, 'lr': 0.0005},
        'aws-beauty': {'maxlen': 50, 'nh': 16, 'nv': 4, 'dropout': 0.2, 'lr': 0.0005},
        'aws-health': {'maxlen': 25, 'nh': 8, 'nv': 8, 'dropout': 0.5, 'lr': 0.0005},
    },
    'gru4rec': {
        'ml-1m': {'maxlen': 100, 'num_layers': 3, 'dropout': 0.2, 'lr': 0.0001},
        'aws-beauty': {'maxlen': 25, 'num_layers': 3, 'dropout': 0.2, 'lr': 0.0001},
        'aws-health': {'maxlen': 25, 'num_layers': 3, 'dropout': 0.1, 'lr': 0.0001},
    },
    'glintru': {
        'ml-1m': {'maxlen': 150, 'hidden_size': 128, 'n_heads': 2, 'dropout': 0.2, 'lr': 0.0001},
        'aws-beauty': {'maxlen': 150, 'hidden_size': 32, 'n_heads': 1, 'dropout': 0.5, 'lr': 0.0005},
        'aws-health': {'maxlen': 150, 'hidden_size': 32, 'n_heads': 1, 'dropout': 0.5, 'lr': 0.0005},
    },
    'tim4rec': {
        'ml-1m': {'maxlen': 200, 'dropout': 0.2, 'time_dropout': 0.2, 'p2p_residual': False},
        'aws-beauty': {'maxlen': 50, 'dropout': 0.4, 'time_dropout': 0.0, 'p2p_residual': True},
        'aws-health': {'maxlen': 50, 'dropout': 0.4, 'time_dropout': 0.0, 'p2p_residual': True},
    },
    'diffrec': {
        'ml-1m': {'dims': [500], 'lr': 2.5e-05, 'dropout': 0.0, 'steps': 5, 'noise_scale': 0.001},
        'aws-beauty': {'dims': [300], 'lr': 1.25e-05, 'dropout': 0.4, 'steps': 5, 'noise_scale': 0.005},
        'aws-health': {'dims': [300], 'lr': 0.0001, 'dropout': 0.1, 'steps': 10, 'noise_scale': 0.01},
    },
}

# Models to test (excluding TALE and TGCL4SR which is too slow)
MODELS = [
    'caser',
    'gru4rec',
    'lightgcn',
    'glintru',
    'sasrec',
    'tisasrec',
    'ticoserec',
    'tim4rec',
    'diffrec',
    'steer',
    # 'tgcl4sr',  # Excluded: too slow (per-sample graph processing)
]


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def format_time(seconds):
    if seconds < 1:
        return f"{seconds:.3f}s"
    elif seconds < 60:
        return f"{seconds:.2f}s"
    elif seconds < 3600:
        return f"{seconds/60:.2f}m"
    else:
        return f"{seconds/3600:.2f}h"


def run_steer(args, device):
    """Run STEER model."""
    # Clean up any cached modules from baselines
    for mod_name in list(sys.modules.keys()):
        if mod_name in ('data', 'evaluator') or mod_name.startswith('models'):
            del sys.modules[mod_name]

    src_path = os.path.join(_PROJECT_ROOT, 'src')
    if src_path not in sys.path:
        sys.path.insert(0, src_path)

    from data import get_data_loaders
    from models.steer import STEER
    from evaluator import evaluate

    # Get best config for dataset
    cfg = BEST_CONFIGS.get('steer', {}).get(args.dataset, {})

    # Create args for data loader
    class SteerArgs:
        model = 'steer'
        dataset = args.dataset
        data_dir = args.data_dir
        split = [90, 5, 5]
        train_ratio = 0.9
        val_ratio = 0.05
        maxlen = cfg.get('maxlen', 35)
        batch_size = 256
        dim = 64
        heads = 2
        blocks = 2
        dropout = cfg.get('dropout', 0.2)
        t_mode = cfg.get('t_mode', 'lnAC_WHYM')
        t_tau = 86400.0
        t_cyclic = ''
        log_sin = ''

    steer_args = SteerArgs()
    data_path = os.path.join(args.data_dir, args.dataset, f'{args.dataset}-time.txt')
    train_loader, dataset_info = get_data_loaders(data_path, steer_args)

    model = STEER(dataset_info['num_items'], steer_args).to(device)
    model.set_item_features(dataset_info.get('item_features'), device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # Train
    model.train()
    train_start = time.time()
    for batch in train_loader:
        user_ids, seq, pos, neg = batch[:4]
        seq, pos, neg = seq.to(device), pos.to(device), neg.to(device)
        user_ids = user_ids.to(device)

        seq_count = batch[4].to(device) if len(batch) > 4 else None
        seq_age = batch[5].to(device) if len(batch) > 5 else None

        optimizer.zero_grad()
        loss = model.compute_loss(user_ids, seq, pos, neg, seq_count=seq_count, seq_age=seq_age)
        loss.backward()
        optimizer.step()
    train_time = time.time() - train_start

    # Test
    test_start = time.time()
    eval_result = evaluate(model, dataset_info, steer_args.maxlen, device, user_eval=dataset_info['user_test'])
    test_time = time.time() - test_start

    # Handle both return formats: (ndcg, hr, recall) tuple or dict
    if isinstance(eval_result, tuple):
        ndcg, hr, recall = eval_result
        results = {
            'hr@10': hr.get(10, 0) if isinstance(hr, dict) else hr[10] if 10 in hr else 0,
            'ndcg@10': ndcg.get(10, 0) if isinstance(ndcg, dict) else ndcg[10] if 10 in ndcg else 0,
        }
    else:
        results = eval_result
    return train_time, test_time, results


def run_sasrec(args, device):
    """Run SASRec baseline."""
    baseline_dir = os.path.join(_SCRIPT_DIR, 'sasrec')
    sys.path.insert(0, baseline_dir)

    from data import get_data_loaders
    from model import SASRec
    from evaluator import evaluate

    cfg = BEST_CONFIGS.get('sasrec', {}).get(args.dataset, {})

    class SasrecArgs:
        dataset = args.dataset
        data_dir = args.data_dir
        split = [90, 5, 5]
        train_ratio = 0.9
        val_ratio = 0.05
        maxlen = cfg.get('maxlen', 200)
        batch_size = 256
        dim = 64
        heads = 2
        blocks = cfg.get('blocks', 2)
        dropout = cfg.get('dropout', 0.5)

    sasrec_args = SasrecArgs()
    train_loader, dataset_info = get_data_loaders(sasrec_args)

    model = SASRec(dataset_info['num_items'], sasrec_args).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.get('lr', 0.0001))

    # Train
    model.train()
    train_start = time.time()
    for batch in train_loader:
        user_ids, seq, pos, neg = batch[:4]
        seq, pos, neg = seq.to(device), pos.to(device), neg.to(device)

        optimizer.zero_grad()
        loss = model.compute_loss(seq, pos, neg)
        loss.backward()
        optimizer.step()
    train_time = time.time() - train_start

    # Test
    test_start = time.time()
    results = evaluate(model, dataset_info, sasrec_args, device, user_eval=dataset_info['user_test'])
    test_time = time.time() - test_start

    return train_time, test_time, results


def run_gru4rec(args, device):
    """Run GRU4Rec baseline."""
    baseline_dir = os.path.join(_SCRIPT_DIR, 'gru4rec')
    sys.path.insert(0, baseline_dir)

    from data import get_data_loaders
    from model import GRU4Rec
    from evaluator import evaluate

    cfg = BEST_CONFIGS.get('gru4rec', {}).get(args.dataset, {})

    class Gru4recArgs:
        dataset = args.dataset
        data_dir = args.data_dir
        split = [90, 5, 5]
        train_ratio = 0.9
        val_ratio = 0.05
        maxlen = cfg.get('maxlen', 100)
        batch_size = 256
        dim = 64
        num_layers = cfg.get('num_layers', 3)
        dropout = cfg.get('dropout', 0.2)

    gru_args = Gru4recArgs()
    train_loader, dataset_info = get_data_loaders(gru_args)

    model = GRU4Rec(dataset_info['num_items'], gru_args).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.get('lr', 0.0001))

    # Train
    model.train()
    train_start = time.time()
    for batch in train_loader:
        user_ids, seq, pos, neg = batch[:4]
        seq, pos, neg = seq.to(device), pos.to(device), neg.to(device)

        optimizer.zero_grad()
        loss = model.compute_loss(seq, pos, neg)
        loss.backward()
        optimizer.step()
    train_time = time.time() - train_start

    # Test
    test_start = time.time()
    results = evaluate(model, dataset_info, gru_args, device, user_eval=dataset_info['user_test'])
    test_time = time.time() - test_start

    return train_time, test_time, results


def run_caser(args, device):
    """Run Caser baseline."""
    baseline_dir = os.path.join(_SCRIPT_DIR, 'caser')
    sys.path.insert(0, baseline_dir)

    from data import get_data_loaders
    from model import Caser
    from evaluator import evaluate

    cfg = BEST_CONFIGS.get('caser', {}).get(args.dataset, {})

    class CaserArgs:
        dataset = args.dataset
        data_dir = args.data_dir
        split = [90, 5, 5]
        train_ratio = 0.9
        val_ratio = 0.05
        maxlen = cfg.get('maxlen', 50)
        batch_size = 256
        dim = 64
        nh = cfg.get('nh', 8)
        nv = cfg.get('nv', 2)
        dropout = cfg.get('dropout', 0.2)

    caser_args = CaserArgs()
    train_loader, dataset_info = get_data_loaders(caser_args)

    model = Caser(dataset_info['num_items'], caser_args).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.get('lr', 0.0005))

    # Train
    model.train()
    train_start = time.time()
    for batch in train_loader:
        user_ids, seq, pos, neg = batch[:4]
        seq, pos, neg = seq.to(device), pos.to(device), neg.to(device)

        optimizer.zero_grad()
        loss = model.compute_loss(seq, pos, neg)
        loss.backward()
        optimizer.step()
    train_time = time.time() - train_start

    # Test
    test_start = time.time()
    results = evaluate(model, dataset_info, caser_args, device, user_eval=dataset_info['user_test'])
    test_time = time.time() - test_start

    return train_time, test_time, results


def run_glintru(args, device):
    """Run GLinTRU baseline."""
    baseline_dir = os.path.join(_SCRIPT_DIR, 'glintru')
    sys.path.insert(0, baseline_dir)

    from data import get_data_loaders
    from model import GLINTRU
    from evaluator import evaluate

    cfg = BEST_CONFIGS.get('glintru', {}).get(args.dataset, {})

    class GlintruArgs:
        dataset = args.dataset
        data_dir = args.data_dir
        split = [90, 5, 5]
        train_ratio = 0.9
        val_ratio = 0.05
        maxlen = cfg.get('maxlen', 150)
        batch_size = 256
        hidden_size = cfg.get('hidden_size', 128)
        num_layers = 2
        n_heads = cfg.get('n_heads', 2)
        dropout = cfg.get('dropout', 0.2)
        attn_dropout = cfg.get('dropout', 0.2)
        loss_type = 'bpr'

    glintru_args = GlintruArgs()
    train_loader, dataset_info = get_data_loaders(glintru_args)

    model = GLINTRU(dataset_info['num_items'], glintru_args).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.get('lr', 0.0001))

    # Train
    model.train()
    train_start = time.time()
    for batch in train_loader:
        user_ids, seq, pos, neg = batch[:4]
        seq, pos, neg = seq.to(device), pos.to(device), neg.to(device)

        optimizer.zero_grad()
        loss = model.compute_loss(seq, pos, neg)
        loss.backward()
        optimizer.step()
    train_time = time.time() - train_start

    # Test
    test_start = time.time()
    results = evaluate(model, dataset_info, glintru_args, device, user_eval=dataset_info['user_test'])
    test_time = time.time() - test_start

    return train_time, test_time, results


def run_tisasrec(args, device):
    """Run TiSASRec baseline."""
    baseline_dir = os.path.join(_SCRIPT_DIR, 'tisasrec')
    sys.path.insert(0, baseline_dir)

    from data import get_data_loaders
    from model import TiSASRec
    from evaluator import evaluate

    cfg = BEST_CONFIGS.get('tisasrec', {}).get(args.dataset, {})

    class TisasrecArgs:
        dataset = args.dataset
        data_dir = args.data_dir
        split = [90, 5, 5]
        train_ratio = 0.9
        val_ratio = 0.05
        maxlen = cfg.get('maxlen', 100)
        batch_size = 256
        dim = 64
        heads = 2
        blocks = 2
        dropout = cfg.get('dropout', 0.3)
        time_span = cfg.get('time_span', 256)

    tisasrec_args = TisasrecArgs()
    train_loader, dataset_info = get_data_loaders(tisasrec_args)

    model = TiSASRec(dataset_info['num_items'], tisasrec_args).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.get('lr', 0.0001))

    # Train
    model.train()
    train_start = time.time()
    for batch in train_loader:
        user_ids, seq, pos, neg, seq_ts = batch[:5]
        seq, pos, neg = seq.to(device), pos.to(device), neg.to(device)
        seq_ts = seq_ts.to(device)

        optimizer.zero_grad()
        loss = model.compute_loss(seq, pos, neg, seq_ts)
        loss.backward()
        optimizer.step()
    train_time = time.time() - train_start

    # Test
    test_start = time.time()
    results = evaluate(model, dataset_info, tisasrec_args, device, user_eval=dataset_info['user_test'])
    test_time = time.time() - test_start

    return train_time, test_time, results


def run_lightgcn(args, device):
    """Run LightGCN baseline."""
    baseline_dir = os.path.join(_SCRIPT_DIR, 'lightgcn')
    sys.path.insert(0, baseline_dir)

    from data import get_data_loaders
    from model import LightGCN
    from evaluator import evaluate

    class LightgcnArgs:
        dataset = args.dataset
        data_dir = args.data_dir
        split = [90, 5, 5]
        train_ratio = 0.9
        val_ratio = 0.05
        maxlen = 50
        batch_size = 256
        dim = 64
        num_layers = 2

    lgcn_args = LightgcnArgs()
    train_loader, dataset_info = get_data_loaders(lgcn_args)

    model = LightGCN(
        dataset_info['num_users'],
        dataset_info['num_items'],
        lgcn_args
    ).to(device)
    model.set_graph(dataset_info['edge_index'], dataset_info['edge_weight'], device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # Train
    model.train()
    train_start = time.time()
    for batch in train_loader:
        user_ids, seq, pos, neg = batch[:4]
        user_ids = user_ids.to(device)
        pos, neg = pos.to(device), neg.to(device)

        optimizer.zero_grad()
        loss = model.compute_loss(user_ids, seq, pos, neg)
        loss.backward()
        optimizer.step()
    train_time = time.time() - train_start

    # Test
    test_start = time.time()
    results = evaluate(model, dataset_info, lgcn_args, device, user_eval=dataset_info['user_test'])
    test_time = time.time() - test_start

    return train_time, test_time, results


def run_ticoserec(args, device):
    """Run TiCoSeRec baseline."""
    baseline_dir = os.path.join(_SCRIPT_DIR, 'ticoserec')
    sys.path.insert(0, baseline_dir)

    from data import get_data_loaders
    from models import SASRec
    from trainer import Trainer
    from evaluator import evaluate

    class TicoserecArgs:
        dataset = args.dataset
        data_dir = args.data_dir
        split = [90, 5, 5]
        train_ratio = 0.9
        val_ratio = 0.05
        max_seq_length = 50
        batch_size = 256
        hidden_size = 64
        inner_size = 256
        n_layers = 2
        n_heads = 2
        hidden_dropout_prob = 0.2
        attn_dropout_prob = 0.2
        hidden_act = 'gelu'
        layer_norm_eps = 1e-12
        initializer_range = 0.02
        lr = 0.001
        weight_decay = 0.0
        adam_beta1 = 0.9
        adam_beta2 = 0.999
        temperature = 1.0
        rec_weight = 1.0
        cf_weight = 0.1
        augment_threshold = 4
        augment_type_for_short = 'SIM'
        similarity_model_name = 'ItemCF_IUF'
        crop_mode = 'minimum'
        crop_rate = 0.4
        mask_mode = 'maximum'
        mask_rate = 0.7
        reorder_mode = 'minimum'
        reorder_rate = 0.5
        substitute_mode = 'minimum'
        substitute_rate = 0.2
        insert_mode = 'maximum'
        insert_rate = 0.4
        max_insert_num_per_pos = 1
        n_views = 5
        topk = [5, 10, 20]

    tico_args = TicoserecArgs()
    train_loader, dataset_info = get_data_loaders(tico_args)

    model = SASRec(tico_args).to(device)
    trainer = Trainer(model, train_loader, tico_args, device)

    # Train
    train_start = time.time()
    trainer.train_epoch()
    train_time = time.time() - train_start

    # Test
    test_start = time.time()
    results = evaluate(model, dataset_info, tico_args, device, user_eval=dataset_info['user_test'])
    test_time = time.time() - test_start

    return train_time, test_time, results


def run_tim4rec(args, device):
    """Run TiM4Rec baseline."""
    baseline_dir = os.path.join(_SCRIPT_DIR, 'tim4rec')
    sys.path.insert(0, baseline_dir)

    from data import get_data_loaders
    from model import TiM4Rec
    from evaluator import evaluate

    cfg = BEST_CONFIGS.get('tim4rec', {}).get(args.dataset, {})

    class Tim4recArgs:
        dataset = args.dataset
        data_dir = args.data_dir
        split = [90, 5, 5]
        train_ratio = 0.9
        val_ratio = 0.05
        maxlen = cfg.get('maxlen', 200)
        batch_size = 256
        hidden_size = 64
        num_layers = 2
        dropout = cfg.get('dropout', 0.2)
        time_dropout = cfg.get('time_dropout', 0.2)
        d_state = 32
        d_conv = 4
        expand = 2
        head_dim = 32
        chunk_size = 32
        norm_eps = 1e-5
        is_ffn = True
        is_time = True
        p2p_residual = cfg.get('p2p_residual', False)
        is_kai_ming_init = True if args.dataset == 'ml-1m' else False

    tim4rec_args = Tim4recArgs()
    train_loader, dataset_info = get_data_loaders(tim4rec_args)

    model = TiM4Rec(dataset_info['num_items'], tim4rec_args).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # Train
    model.train()
    train_start = time.time()
    for batch in train_loader:
        optimizer.zero_grad()
        loss = model.compute_loss(batch, device)
        loss.backward()
        optimizer.step()
    train_time = time.time() - train_start

    # Test
    test_start = time.time()
    results = evaluate(model, dataset_info, tim4rec_args, device, user_eval=dataset_info['user_test'])
    test_time = time.time() - test_start

    return train_time, test_time, results


def run_diffrec(args, device):
    """Run DiffRec baseline."""
    baseline_dir = os.path.join(_SCRIPT_DIR, 'diffrec')
    sys.path.insert(0, baseline_dir)

    from data import get_data_loaders
    from model import DNN, GaussianDiffusion, ModelMeanType
    from trainer import Trainer
    from evaluator import evaluate

    cfg = BEST_CONFIGS.get('diffrec', {}).get(args.dataset, {})

    class DiffrecArgs:
        dataset = args.dataset
        data_dir = args.data_dir
        split = [90, 5, 5]
        train_ratio = 0.9
        val_ratio = 0.05
        batch_size = 400
        dims = cfg.get('dims', [500])
        emb_size = 10
        norm = False
        dropout = cfg.get('dropout', 0.0)
        steps = cfg.get('steps', 5)
        noise_schedule = 'linear-var'
        noise_scale = cfg.get('noise_scale', 0.001)
        noise_min = 0.0001
        noise_max = 0.02
        sampling_noise = False
        sampling_steps = cfg.get('steps', 5)
        reweight = False
        mean_type = 'x0'
        mean_type_enum = ModelMeanType.START_X
        lr = cfg.get('lr', 2.5e-05)
        l2_decay = 0.0

    diffrec_args = DiffrecArgs()
    train_loader, dataset_info = get_data_loaders(diffrec_args)
    num_items = dataset_info['num_items']

    # Build model and diffusion
    in_dims = [num_items + 1] + diffrec_args.dims
    out_dims = diffrec_args.dims[::-1] + [num_items + 1]

    model = DNN(
        in_dims=in_dims,
        out_dims=out_dims,
        emb_size=diffrec_args.emb_size,
        time_type="cat",
        norm=diffrec_args.norm,
        dropout=diffrec_args.dropout
    ).to(device)

    diffusion = GaussianDiffusion(
        mean_type=diffrec_args.mean_type_enum,
        noise_schedule=diffrec_args.noise_schedule,
        noise_scale=diffrec_args.noise_scale,
        noise_min=diffrec_args.noise_min,
        noise_max=diffrec_args.noise_max,
        steps=diffrec_args.steps,
        device=device
    )

    trainer = Trainer(model, diffusion, train_loader, diffrec_args, device)

    # Train
    train_start = time.time()
    trainer.train_epoch()
    train_time = time.time() - train_start

    # Test
    test_start = time.time()
    results = evaluate(model, diffusion, dataset_info, diffrec_args, device, user_eval=dataset_info['user_test'])
    test_time = time.time() - test_start

    return train_time, test_time, results


def run_tgcl4sr(args, device):
    """Run TGCL4SR baseline."""
    baseline_dir = os.path.join(_SCRIPT_DIR, 'tgcl4sr')
    sys.path.insert(0, baseline_dir)

    from data import get_data
    from model import TGCL4SR
    from trainer import TGCL4SRTrainer
    from evaluator import evaluate

    class Tgcl4srArgs:
        dataset = args.dataset
        data_dir = args.data_dir
        split = [90, 5, 5]
        train_ratio = 0.9
        val_ratio = 0.05
        maxlen = 50
        batch_size = 64  # Smaller batch due to per-sample processing
        max_samples = 1000  # Limit samples for timing
        dim = 64
        num_heads = 2
        num_tit_layers = 2
        num_seq_layers = 2
        max_time_pos = 512
        time_scale = 86400.0
        a = 100.0
        c = 60000.0
        num_graph_layers = 2
        num_neighbors = 20
        use_graphsage = True
        tau = 0.5
        tau_p = 0.5
        lambda1 = 1.0
        lambda2 = 0.1
        sigma = 0.1
        disturb_p = 0.5
        lr = 0.001
        l2_decay = 0.0
        dropout = 0.2
        seed = 42

    tgcl_args = Tgcl4srArgs()
    dataset_info = get_data(tgcl_args)

    model = TGCL4SR(
        num_items=dataset_info['num_items'],
        num_users=dataset_info['num_users'],
        args=tgcl_args
    ).to(device)

    trainer = TGCL4SRTrainer(
        model=model,
        args=tgcl_args,
        device=device,
        user_train=dataset_info['user_train'],
        user_train_ts=dataset_info['user_train_ts'],
        cache_data=None,
    )

    # Train (limited samples)
    train_start = time.time()
    trainer.train_epoch()
    train_time = time.time() - train_start

    # Test
    test_start = time.time()
    results = evaluate(model, dataset_info, tgcl_args, device, user_eval=dataset_info['user_test'])
    test_time = time.time() - test_start

    # Scale train time to full epoch estimate
    full_samples = len(trainer.train_samples)
    train_time_scaled = train_time * (full_samples / tgcl_args.max_samples) if tgcl_args.max_samples > 0 else train_time

    return train_time_scaled, test_time, results


# Model runner mapping
MODEL_RUNNERS = {
    'steer': run_steer,
    'sasrec': run_sasrec,
    'gru4rec': run_gru4rec,
    'caser': run_caser,
    'glintru': run_glintru,
    'tisasrec': run_tisasrec,
    'lightgcn': run_lightgcn,
    'ticoserec': run_ticoserec,
    'tim4rec': run_tim4rec,
    'diffrec': run_diffrec,
    'tgcl4sr': run_tgcl4sr,
}


def main():
    parser = argparse.ArgumentParser(prog="Time Analysis")
    parser.add_argument('--dataset', type=str, default='ml-1m',
                        choices=['ml-1m', 'aws-beauty', 'aws-health'])
    parser.add_argument('--data_dir', type=str, default=_DEFAULT_DATA_DIR)
    parser.add_argument('--models', type=str, nargs='+', default=None,
                        help='Models to test (default: all)')
    parser.add_argument('--exclude', type=str, nargs='+', default=[],
                        help='Models to exclude')

    args = parser.parse_args()
    device = get_device()

    print("=" * 70)
    print(f"TIME ANALYSIS: {args.dataset}")
    print(f"Device: {device}")
    print("=" * 70)

    # Determine models to run
    models_to_run = args.models if args.models else MODELS
    models_to_run = [m for m in models_to_run if m not in args.exclude]

    results = []

    for model_name in models_to_run:
        if model_name not in MODEL_RUNNERS:
            print(f"\n[{model_name}] SKIPPED - no runner defined")
            continue

        print(f"\n[{model_name}] Running...", flush=True)
        set_seed(42)

        # Clear module cache to avoid conflicts
        modules_to_remove = [k for k in sys.modules.keys()
                           if k.startswith(('data', 'model', 'trainer', 'evaluator', 'models'))]
        for m in modules_to_remove:
            del sys.modules[m]

        try:
            train_time, test_time, metrics = MODEL_RUNNERS[model_name](args, device)
            results.append({
                'model': model_name,
                'train_time': train_time,
                'test_time': test_time,
                'hr@10': metrics.get('hr@10', 0),
                'ndcg@10': metrics.get('ndcg@10', 0),
                'status': 'OK'
            })
            print(f"[{model_name}] Train: {format_time(train_time)}, Test: {format_time(test_time)}, "
                  f"HR@10: {metrics.get('hr@10', 0):.4f}, NDCG@10: {metrics.get('ndcg@10', 0):.4f}")
        except Exception as e:
            results.append({
                'model': model_name,
                'train_time': 0,
                'test_time': 0,
                'hr@10': 0,
                'ndcg@10': 0,
                'status': f'ERROR: {str(e)[:50]}'
            })
            print(f"[{model_name}] ERROR: {e}")

    # Print summary table
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"{'Model':<12} {'Train':<10} {'Test':<10} {'HR@10':<10} {'NDCG@10':<10} {'Status'}")
    print("-" * 70)

    # Sort by train time
    results.sort(key=lambda x: x['train_time'] if x['status'] == 'OK' else float('inf'))

    for r in results:
        train_str = format_time(r['train_time']) if r['status'] == 'OK' else '-'
        test_str = format_time(r['test_time']) if r['status'] == 'OK' else '-'
        hr_str = f"{r['hr@10']:.4f}" if r['status'] == 'OK' else '-'
        ndcg_str = f"{r['ndcg@10']:.4f}" if r['status'] == 'OK' else '-'
        status = 'OK' if r['status'] == 'OK' else r['status'][:20]
        print(f"{r['model']:<12} {train_str:<10} {test_str:<10} {hr_str:<10} {ndcg_str:<10} {status}")

    print("=" * 70)


if __name__ == '__main__':
    main()
