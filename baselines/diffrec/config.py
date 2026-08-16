"""DiffRec configuration - imports from shared baselines config."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from base_config import get_config as _get_config


def get_config():
    args = _get_config('diffrec')
    # Set mean_type_enum (requires local import)
    from model import ModelMeanType
    args.mean_type_enum = ModelMeanType.START_X if args.mean_type == 'x0' else ModelMeanType.EPSILON
    return args
