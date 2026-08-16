"""Shared utilities for baseline models."""
import os
import re
import sys
from datetime import datetime


class Logger:
    """Logger that writes to both console and file."""

    def __init__(self, log_path):
        self.terminal = sys.stdout
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        self.log_file = open(log_path, 'w')
        self.log_path = log_path
        self._closed = False

    def write(self, message):
        self.terminal.write(message)
        if not self._closed:
            # Strip ANSI color codes for file
            clean_message = re.sub(r'\x1b\[[0-9;]*m', '', message)
            self.log_file.write(clean_message)
            self.log_file.flush()

    def flush(self):
        self.terminal.flush()
        if not self._closed:
            self.log_file.flush()

    def close(self):
        if not self._closed:
            self._closed = True
            self.log_file.close()
            sys.stdout = self.terminal


def get_run_name(args, model_name):
    """Generate run name for logging.

    Returns filename starting with timestamp.
    Model name is excluded since it's in the directory path.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    parts = [timestamp]

    # Learning rate
    lr = getattr(args, 'lr', None)
    if lr is not None:
        lr_str = f"{lr:.0e}".replace('-', '')
        parts.append(f"lr{lr_str}")

    # Dropout
    dropout = getattr(args, 'dropout', None)
    if dropout is not None:
        parts.append(f"d{int(dropout*10)}")

    # L2/weight decay
    l2 = getattr(args, 'l2_decay', None) or getattr(args, 'reg', None) or 0
    if l2 > 0:
        l2_str = f"{l2:.0e}".replace('-', '')
        parts.append(f"l2{l2_str}")

    # Number of runs
    runs = getattr(args, 'runs', 1)
    if runs > 1:
        parts.append(f"r{runs}")

    return "_".join(parts)


def setup_logging(args, model_name):
    """Setup logging to file and console.

    Logs are saved to: runs/{model}/{dataset}/{timestamp}_....log

    Args:
        args: Argument namespace with dataset, lr, dropout, etc.
        model_name: Name of the model (e.g., 'sasrec', 'lightgcn')

    Returns:
        (log_path, logger) tuple
    """
    run_name = get_run_name(args, model_name)
    # Go up from baselines/ to project root
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    log_path = os.path.join(project_root, 'runs', model_name, args.dataset, f'{run_name}.log')
    logger = Logger(log_path)
    sys.stdout = logger
    return log_path, logger
