"""Small, explicit configuration; paths are relative to the repository root."""
import os
from pathlib import Path
from dataclasses import dataclass, asdict
import json
import random
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / '.local'
os.environ.setdefault('HF_HOME', str(LOCAL / 'huggingface'))
os.environ.setdefault('MPLCONFIGDIR', str(LOCAL / 'matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME', str(LOCAL / 'cache'))
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')


@dataclass
class Config:
    seed: int = 42
    model: str = 'distilbert/distilgpt2'
    model_revision: str = '2290a62682d06624634c1f46a6ad5be0f47f38aa'
    dataset_revision: str = '740312add88f781978c0658806c59bc2815b9866'
    n_samples: int = 600
    calibration_per_class: int = 100
    max_length: int = 512
    batch_size: int = 4
    accumulation_steps: int = 4
    learning_rate: float = 5e-5
    weight_decay: float = 0.01
    epochs: int = 5
    checkpoints: tuple = (0, 1, 3, 5)
    ks: tuple = (10, 20, 30, 50)
    bootstrap_samples: int = 1000


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    torch.set_num_threads(min(8, os.cpu_count() or 1))


def choose_device(requested='auto'):
    if requested != 'auto':
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def save_config(path, config):
    write_json(path, asdict(config))
