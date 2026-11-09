"""Nonparametric diffusion-time estimation used for the paper's main tables."""

import random

import numpy as np
import torch

from vendor.DTE_NP.non_param_dte import DTENonParametric


DEVICE = "cpu"
PARAMETERS = {
    "K": 5,
    "T": 1000,
    "score_batch_size": 256,
}


def train(train_data, test_data, seed, batch_size, device):
    random.seed(seed)
    np.random.seed(seed)
    model = DTENonParametric(seed=seed, K=PARAMETERS["K"], T=PARAMETERS["T"])
    return model.fit(train_data), None


def score(model, scheduler, test_data, noise_seed, device):
    batch_size = PARAMETERS["score_batch_size"]
    parts = [
        model.predict_score(test_data[start : start + batch_size])
        for start in range(0, len(test_data), batch_size)
    ]
    return np.concatenate(parts).astype(np.float64)


def checkpoint(model, scheduler):
    return {
        "fit_rows": torch.from_numpy(model.neigh._fit_X),
        "alphas_cumprod": model.alphas_cumprod,
        "seed": model.seed,
        "K": model.K,
        "T": model.T,
    }
