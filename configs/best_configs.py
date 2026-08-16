"""Best hyperparameters per baseline per dataset -- GENERATED, do not hand-edit.

The exact benchmark commands behind the baseline rows in Table 2.

Every entry is the argument string to append to
    python baselines/<model>/benchmark.py --dataset <dataset>
so a reported number can always be reproduced exactly. Where a (model, dataset) pair has more
than one recorded command the list holds all of them, newest last, and the caller must choose
deliberately rather than guess.
"""

BEST = {
    ('caser', '30m'): [
        '--lr 0.0005 --l2_decay 0.001 --dropout 0.1 --maxlen 50 --nh 16 --nv 8 --epochs 300 --batch_size 512 --runs 5',
    ],
    ('caser', 'aws-beauty'): [
        '--lr 0.0005 --l2_decay 0.0 --dropout 0.2 --nh 16 --nv 4 --maxlen 50 --epochs 50 --runs 10',
    ],
    ('caser', 'aws-health'): [
        '--lr 0.0005 --l2_decay 0.00001 --dropout 0.5 --nh 8 --nv 8 --maxlen 25 --epochs 50 --runs 10',
    ],
    ('caser', 'ml-1m'): [
        '--lr 0.0005 --l2_decay 0.0 --dropout 0.2 --nh 8 --nv 2 --maxlen 50 --epochs 100 --runs 10',
    ],
    ('diffrec', '30m'): [
        '--lr 0.0001 --l2_decay 0.001 --dropout 0.3 --steps 5 --noise_scale 0.01 --dims 300 --epochs 60 --run 5',
    ],
    ('diffrec', 'aws-beauty'): [
        '--lr 1.25e-05 --l2_decay 0.0 --dropout 0.4 --steps 5 --noise_scale 0.005 --dims 300 --epochs 40 --runs 3',
    ],
    ('diffrec', 'aws-health'): [
        '--lr 0.0001 --l2_decay 0.0 --dropout 0.1 --steps 10 --noise_scale 0.01 --dims 300 --epochs 60 --runs 5',
    ],
    ('diffrec', 'ml-1m'): [
        '--lr 2.5e-05 --l2_decay 0.0 --dropout 0.0 --steps 5 --noise_scale 0.001 --dims 500 --epochs 100 --runs 5',
    ],
    ('glintru', '30m'): [
        '--lr 0.0005 --l2_decay 0.001 --dropout 0.3 --maxlen 50 --num_layers 2 --n_heads 4 --epochs 300 --batch_size 512 --runs 5',
    ],
    ('glintru', 'aws-beauty'): [
        '--loss bpr --lr 0.0005 --l2_decay 1e-06 --dropout 0.5 --attn_dropout 0.5 --hidden_size 32 --num_layers 2 --n_heads 1 --maxlen 150 --runs 5',
    ],
    ('glintru', 'aws-health'): [
        '--run 15 --lr 0.0001 --l2_decay 0.0 --dropout 0.6 --hidden_size 32 --num_layers 2 --n_heads 2 --maxlen 50',
    ],
    ('glintru', 'ml-1m'): [
        '--loss bpr --lr 0.0005 --l2_decay 0.0001 --dropout 0.1 --attn_dropout 0.1 --hidden_size 128 --num_layers 2 --n_heads 4 --maxlen 150 --runs 15',
    ],
    ('gru4rec', 'aws-beauty'): [
        '--lr 0.0001 --l2_decay 0.0 --dropout 0.2 --num_layers 3 --maxlen 25 --epochs 50 --runs 10',
    ],
    ('gru4rec', 'aws-health'): [
        '--lr 0.0001 --l2_decay 0.0001 --dropout 0.1 --num_layers 3 --maxlen 25 --epochs 50 --runs 10',
    ],
    ('gru4rec', 'ml-1m'): [
        '--lr 0.0001 --l2_decay 0.00001 --dropout 0.2 --num_layers 3 --maxlen 100 --epochs 100 --runs 10',
    ],
    ('lightgcn', 'aws-beauty'): [
        '--epochs 200 --runs 3',
    ],
    ('lightgcn', 'aws-health'): [
        '--epochs 200 --runs 3',
    ],
    ('lightgcn', 'ml-1m'): [
        '--epochs 200 --runs 3',
    ],
    ('rote', '30m'): [
        '--lr 0.000952 --l2_decay 0.0 --dropout 0.5805 --maxlen 200 --epochs 200 --runs 10',
    ],
    ('rote', 'aws-beauty'): [
        '--lr 0.000242 --l2_decay 0.001 --dropout 0.5873 --maxlen 10 --epochs 200 --runs 10',
    ],
    ('rote', 'aws-health'): [
        '--lr 0.000563 --l2_decay 0.01 --dropout 0.3182 --maxlen 20 --epochs 200 --runs 10',
    ],
    ('rote', 'ml-1m'): [
        '--lr 0.000952 --l2_decay 0.0 --dropout 0.5805 --maxlen 200 --epochs 200 --runs 10',
    ],
    ('sasrec', 'aws-beauty'): [
        '--lr 0.0001 --l2_decay 0.0001 --dropout 0.5 --maxlen 50 --epochs 50 --runs 10',
    ],
    ('sasrec', 'aws-health'): [
        '--lr 0.0005 --l2_decay 0.0001 --dropout 0.5 --maxlen 100 --blocks 2 --epochs 50 --runs 10',
    ],
    ('sasrec', 'ml-1m'): [
        '--lr 0.0001 --l2_decay 0.0001 --dropout 0.5 --maxlen 200 --blocks 3 --epochs 100 --runs 15',
    ],
    ('tale', 'aws-beauty'): [
        '--runs 3',
    ],
    ('tale', 'aws-health'): [
        '--runs 3',
    ],
    ('tale', 'ml-1m'): [
        '--runs 3',
    ],
    ('tgcl4sr', 'aws-beauty'): [
        '--epochs 200 --runs 3',
    ],
    ('tgcl4sr', 'aws-health'): [
        '--epochs 200 --runs 3',
    ],
    ('tgcl4sr', 'ml-1m'): [
        '--epochs 200 --runs 3',
    ],
    ('tim4rec', 'aws-beauty'): [
        '--lr 0.005 --l2_decay 0.0001 --dropout 0.5 --num_layers 3 --maxlen 50 --epochs 50 --runs 5',
    ],
    ('tim4rec', 'aws-health'): [
        '--lr 0.001 --l2_decay 1e-05 --dropout 0.5 --num_layers 3 --maxlen 50 --epochs 150 --runs 5',
    ],
    ('tim4rec', 'ml-1m'): [
        '--lr 0.0005 --l2_decay 0.0 --dropout 0.3 --num_layers 3 --maxlen 100 --epochs 100 --runs 5',
    ],
    ('tisasrec', '30m'): [
        '--lr 0.0005 --l2_decay 0.001 --dropout 0.1 --maxlen 50 --blocks 2 --heads 1 --epochs 100 --batch_size 512 --runs 5',
    ],
    ('tisasrec', 'aws-beauty'): [
        '--lr 0.0001 --l2_decay 0.0001 --dropout 0.2 --maxlen 50 --time_span 256 --epochs 50 --runs 10',
    ],
    ('tisasrec', 'aws-health'): [
        '--lr 0.0005 --l2_decay 0.0001 --dropout 0.2 --maxlen 50 --time_span 512 --epochs 50 --runs 10',
    ],
    ('tisasrec', 'ml-1m'): [
        '--lr 0.0001 --l2_decay 0.00001 --dropout 0.3 --maxlen 100 --time_span 256 --epochs 100 --runs 10',
    ],
}

MISSING = [
    ('gru4rec', '30m'),
    ('lightgcn', '30m'),
    ('sasrec', '30m'),
    ('tale', '30m'),
    ('tgcl4sr', '30m'),
    ('tim4rec', '30m'),
]



def command(model, dataset, index=-1):
    """Exact reproduction command for a reported cell. Raises if the config was never recorded."""
    key = (model, dataset)
    if key not in BEST:
        raise KeyError('no recorded config for %s on %s -- it cannot be reproduced; see MISSING'
                       % (model, dataset))
    return 'python baselines/%s/benchmark.py --dataset %s %s' % (model, dataset, BEST[key][index])

