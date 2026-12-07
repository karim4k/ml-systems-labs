"""Shared helpers for the individual project (paths, config, seeds). Run every script from the repo root."""
import os
import random

import numpy as np
import yaml

ROOT = "project"
CONFIG = os.path.join(ROOT, "config.yaml")
RESULTS = os.path.join(ROOT, "results")
MODELS = os.path.join(ROOT, "models")
PROCESSED = os.path.join("data", "bank", "processed")


def load_config():
    with open(CONFIG) as f:
        return yaml.safe_load(f)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)


def raw_path(cfg):
    return os.path.join(cfg["data"]["raw_dir"], cfg["data"]["raw_file"])
