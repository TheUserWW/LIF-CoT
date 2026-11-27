"""Seeds, structured metrics, complete resumable checkpoints, and token setup."""
import json
import os
import random
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import yaml
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]


def load_config(path):
    with Path(path).open(encoding='utf-8') as source:
        return yaml.safe_load(source)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def tokenizer_for(config, special=False):
    tokenizer = AutoTokenizer.from_pretrained(config['backbone'], local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    if special:
        tokenizer.add_special_tokens({'additional_special_tokens':
                                      ['<|start-latent|>', '<|end-latent|>', '<|latent|>']})
    return tokenizer


def autocast_context(config):
    precision = config.get('precision', 'bf16')
    if precision == 'fp32' or not torch.cuda.is_available():
        return nullcontext()
    if precision != 'bf16':
        raise ValueError('Supported precision: fp32 or bf16 (no unscaled fp16).')
    return torch.autocast('cuda', dtype=torch.bfloat16)


def log_event(path, **values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(values, ensure_ascii=False)
    with path.open('a', encoding='utf-8') as output:
        output.write(line + '\n')
    print(line, flush=True)


def save_checkpoint(path, model, architecture, optimizer=None, progress=None, extra=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {'format_version': 1, 'model': model.state_dict(), 'architecture': architecture,
               'progress': progress or {}, 'extra': extra or {}}
    if optimizer is not None:
        payload.update(optimizer=optimizer.state_dict(), rng={
            'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all(),
        })
    temporary = path.with_suffix('.tmp')
    torch.save(payload, temporary)
    os.replace(temporary, path)


def read_checkpoint(path):
    # Only load locally produced research checkpoints. They include RNG state.
    return torch.load(path, map_location='cpu', weights_only=False)


def restore_checkpoint(payload, model, optimizer=None):
    model.load_state_dict(payload['model'], strict=True)
    if optimizer is not None:
        optimizer.load_state_dict(payload['optimizer'])
        rng = payload['rng']
        random.setstate(rng['python'])
        np.random.set_state(rng['numpy'])
        torch.set_rng_state(rng['torch'])
        if torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rng['cuda'])
    return payload['progress']


def example_indices(update, micro_index, batch_size, accumulation, size, seed):
    """Stateless shuffled epochs: checkpointed update determines exact next data."""
    first = (update * accumulation + micro_index) * batch_size
    cache = {}
    result = []
    for offset in range(batch_size):
        epoch, index = divmod(first + offset, size)
        if epoch not in cache:
            cache[epoch] = torch.randperm(size, generator=torch.Generator().manual_seed(seed + epoch)).tolist()
        result.append(cache[epoch][index])
    return result
