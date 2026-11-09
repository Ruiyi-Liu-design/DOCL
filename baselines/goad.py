"""GOAD using the archived main-table tabular implementation."""

import random

import numpy as np
import torch

from vendor.GOAD.implementation import GOAD


PARAMETERS = {
    "d_out": 32,
    "m": 1,
    "n_rots": 256,
    "n_epoch": 100,
    "ndf": 8,
    "batch_size": 64,
    "lmbda": 0.1,
    "eps": 0,
    "lr": 0.001,
}


def train(train_data, test_data, seed, batch_size, device, *, dataset_id=None):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = GOAD(seed=seed, device=torch.device(device), **PARAMETERS)
    model.fit(train_data)
    if model.model.executed_epochs != PARAMETERS["n_epoch"]:
        raise RuntimeError("GOAD did not complete the full training budget")
    return model, None


@torch.no_grad()
def score(model, scheduler, test_data, noise_seed, device):
    return np.asarray(model.predict_score(test_data), dtype=np.float64).reshape(-1)


def checkpoint(model, scheduler):
    return {
        "parameters": PARAMETERS,
        "model.netC": {name: tensor.detach().cpu() for name, tensor in model.model.netC.state_dict().items()},
        "rotations": torch.from_numpy(model.rots_trans.copy()),
        "means": model.model.means.detach().cpu(),
    }
