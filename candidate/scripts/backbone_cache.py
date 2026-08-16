"""Cache trained backbones so candidate-side experiments don't retrain them."""
import hashlib
import json
import os
import sys

import torch

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src')
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

PROTOCOL_VERSION = 'v1.0'      # bump when src/protocol.py selection logic changes
CACHE_DIR = os.path.join('cache', 'backbones')


def _key(model, dataset, seed, cfg, epochs, t_mode, dpath, variant, overrides):
    """Hash EVERYTHING that can change the trained weights."""
    st = os.stat(dpath)
    payload = {
        'protocol': PROTOCOL_VERSION, 'model': model, 'dataset': dataset, 'seed': seed,
        'epochs': epochs, 't_mode': t_mode, 'variant': variant,
        'cfg': {k: cfg[k] for k in sorted(cfg)},
        'overrides': {k: repr(overrides[k]) for k in sorted(overrides)},
        'data': [os.path.abspath(dpath), st.st_size, int(st.st_mtime)],
    }
    blob = json.dumps(payload, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:24], blob


# Fields make_args() fixes internally. If any of them ever stops being constant, it must move into the
# key (or be passed via overrides, which IS in the key).
_ASSUMED_CONSTANT = dict(dim=64, batch_size=512, t_tau=86400.0, no_pos=False, i_idx=False,
                         u_tsabs=False, u_tsrel='none', i_tsabs=False, i_tsrel=False,
                         eval=5, warmup=20, early=None, split=[90, 5, 5])


def get_backbone(model, dataset, folder, seed, cfg, epochs, t_mode, device, dpath,
                 verbose=False, use_cache=True, variant='', **overrides):
    """Return (model, dataset_info, args) with the best-validation checkpoint restored."""
    from protocol import train_select, make_args
    from utils import set_seed, get_model, setup_model
    from data import get_data_loaders

    h, blob = _key(model, dataset, seed, cfg, epochs, t_mode, dpath, variant, overrides)
    path = os.path.join(CACHE_DIR, f'{model}_{dataset}_s{seed}_{h}.pt')

    def _args():
        a = make_args(model, dataset, folder, seed, epochs, dict(cfg), t_mode=t_mode, **overrides)
        for k, v in _ASSUMED_CONSTANT.items():          # guard: constants must still be constant
            if k not in overrides and getattr(a, k, v) != v:
                raise RuntimeError(f"backbone_cache: '{k}' is {getattr(a, k)!r}, expected {v!r}. It is "
                                   f"NOT in the cache key — pass it via overrides or add it to _key().")
        return a

    if use_cache and os.path.exists(path):
        set_seed(seed)                                  # same RNG stream as the training path
        a = _args()
        _, di = get_data_loaders(dpath, a)
        a.num_users = di['num_users']
        m = get_model(model, di['num_items'], a).to(device)
        setup_model(m, a, di, device)
        m.load_state_dict(torch.load(path, map_location=device))
        m.eval()
        if verbose:
            print(f"    [cache HIT ] {os.path.basename(path)}", flush=True)
        return m, di, a

    a = _args()
    m, di, a = train_select(a, device, data_path=dpath, verbose=verbose)
    if use_cache:
        os.makedirs(CACHE_DIR, exist_ok=True)
        torch.save(m.state_dict(), path)
        with open(path + '.json', 'w') as f:
            f.write(blob)
        if verbose:
            print(f"    [cache MISS] trained + stored {os.path.basename(path)}", flush=True)
    return m, di, a
