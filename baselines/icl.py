"""ICL using the archived main-table tabular implementation."""

import random
from pathlib import Path

import numpy as np
import torch

from vendor.ICL.implementation import ICL
from vendor.ICL.storage import fit_with_disk_views


PARAMETERS = {
    "num_epochs": 100,
    "no_batchs": 3000,
    "no_negatives": 1000,
    "temperature": 0.1,
    "lr": 0.001,
}
SCORE_SEED_OFFSETS = {"A": 3_000_000, "B": 13_000_000}


def train(train_data, test_data, seed, batch_size, device, *, dataset_id=None, scratch_dir=None):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = ICL(seed=seed, device=torch.device(device), **PARAMETERS)
    scratch_dir = Path(scratch_dir) if scratch_dir is not None else Path(__file__).resolve().parents[1] / "results"
    fit_with_disk_views(model, train_data, scratch_dir)
    return model, None


@torch.no_grad()
def score(model, scheduler, test_data, noise_seed, device):
    device = torch.device(device)
    cuda_devices = []
    if device.type == "cuda":
        cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()]
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    try:
        with torch.random.fork_rng(devices=cuda_devices):
            random.seed(noise_seed)
            np.random.seed(noise_seed)
            torch.random.default_generator.manual_seed(noise_seed)
            if cuda_devices:
                with torch.cuda.device(cuda_devices[0]):
                    torch.cuda.manual_seed(noise_seed)
            return np.asarray(model.predict_score(test_data), dtype=np.float64).reshape(-1)
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def checkpoint(model, scheduler):
    return {
        "parameters": PARAMETERS,
        "features": model.models[0].fc1.in_features + model.models[0].kernel_size,
        "models": [
            {name: tensor.detach().cpu() for name, tensor in encoder.state_dict().items()}
            for encoder in model.models
        ],
        "permutations": [indices.detach().cpu() for indices in model.perms],
    }
