"""TiCoSeRec configuration - imports from shared baselines config."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from base_config import get_config as _get_config


def get_config():
    return _get_config('ticoserec')
