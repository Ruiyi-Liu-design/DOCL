"""Author DDPM with the registered fixed100/full-row loader adaptations."""
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from vendor.DTE import ddpm as native

PARAMETERS = dict(epochs=100, batch_size=64, learning_rate=0.0001, weight_decay=0.0005,
                  T=1000, reconstruction_t=250, full_path=False,
                  d_main=128, n_blocks=3, d_hidden=256, dropout_first=0.4, dropout_second=0.1)


def full_row_loader(*args, **kwargs):
    kwargs['drop_last'] = False
    loader = DataLoader(*args, **kwargs)
    original = loader.batch_sampler
    n = len(loader.dataset)
    class Sampler:
        def __len__(self):
            return len(original) - int(n > 1 and n % original.batch_size == 1 and len(original) > 1)
        def __iter__(self):
            seen = np.zeros(n, np.int64); pending = None
            for ids in original:
                ids = list(ids)
                if pending is None: pending = ids; continue
                if len(ids) == 1: pending += ids
                else:
                    np.add.at(seen, pending, 1); yield pending; pending = ids
            if pending: np.add.at(seen, pending, 1); yield pending
            if not (seen == 1).all(): raise ValueError('DDPM loader coverage mismatch')
    loader.__dict__['batch_sampler'] = Sampler()
    return loader


def train(train_data, test_data, seed, batch_size, device):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    model = native.DDPM(seed=seed, epochs=100, device=torch.device(device))
    original = native.DataLoader
    try:
        native.DataLoader = full_row_loader
        model.fit(train_data)
    finally:
        native.DataLoader = original
    if not all(torch.isfinite(p).all() for p in model.model.parameters()):
        raise FloatingPointError('Non-finite DDPM weights')
    return model, None


def score(model, scheduler, test_data, noise_seed, device):
    python_state, numpy_state = random.getstate(), np.random.get_state()
    devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
    try:
        with torch.random.fork_rng(devices=devices):
            random.seed(noise_seed); np.random.seed(noise_seed); torch.manual_seed(noise_seed)
            if torch.cuda.is_available(): torch.cuda.manual_seed_all(noise_seed)
            with torch.no_grad():
                return np.asarray(model.predict_score(test_data), np.float64).reshape(-1)
    finally:
        random.setstate(python_state); np.random.set_state(numpy_state)


def checkpoint(model, scheduler):
    return dict(model=model.model.state_dict(), parameters=PARAMETERS)
