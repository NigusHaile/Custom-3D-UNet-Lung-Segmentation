"""Config loading, seeding, logging and small helpers."""
import copy
import json
import logging
import platform
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "config.yaml"

# the model used for the hidden test and shown first in the demo app
FINAL_RUN = "E4_cr3d_unet_full_data"
PATH_KEYS = {"paths": ["experiments_dir", "results_dir"],
             "data": ["train_dir", "metadata_csv", "cache_dir"],
             "split": ["split_file"]}


def project_path(path):
    """Resolve a path relative to the current directory, or else to the project root."""
    path = Path(path)
    if path.is_absolute() or path.exists():
        return path.resolve()
    return (PROJECT_ROOT / path).resolve()


def merge(base, override):
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path, overrides=None):
    """Load a YAML config; an experiment file names its `base` config and overrides part of it."""
    path = project_path(path)
    config = yaml.safe_load(path.read_text())
    if "base" in config:
        config = merge(load_config(path.parent / config.pop("base")), config)
    if overrides:
        config = merge(config, overrides)
    for section, keys in PATH_KEYS.items():
        for key in keys:
            value = config.get(section, {}).get(key)
            if value and not Path(value).is_absolute():
                config[section][key] = str(PROJECT_ROOT / value)
    return config


def with_local_paths(config):
    """Replace the data and output paths stored in a checkpoint (absolute, from the computer it was
    trained on) by those of this copy of the project."""
    config, local = copy.deepcopy(config), load_config(DEFAULT_CONFIG)
    for section, keys in PATH_KEYS.items():
        for key in keys:
            if key in local.get(section, {}):
                config.setdefault(section, {})[key] = local[section][key]
    return config


def setup_logging(log_file=None):
    handlers = [logging.StreamHandler(sys.stdout)]
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=handlers, force=True)


def set_seed(seed, deterministic=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def get_device(preference="auto"):
    if preference == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return preference


def environment_info():
    info = {"python": sys.version.split()[0], "platform": platform.platform(), "torch": torch.__version__,
            "numpy": np.__version__, "cuda": torch.cuda.is_available()}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    return info


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v)))
