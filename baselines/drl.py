"""Prototype-network DRL adapter used for the paper's main tables."""

import math
import random

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from model.training import TOTAL_EPOCHS
from vendor.DRL.model import PN


PARAMETERS = {
    "lr": 0.05,
    "batch_size": 512,
    "hidden_dim": 128,
    "en_nlayers": 3,
    "de_nlayers": 3,
    "prototype_num": 5,
    "diversity": True,
    "plearn": False,
    "input_info": True,
    "input_info_ratio": 0.1,
    "cl": True,
    "cl_ratio": 0.06,
    "weight_decay": 1e-5,
    "learning_rate_decay": 0.98,
}


def training_loss(model, batch):
    loss = model(batch).mean()
    reconstruction = model.decoder(model.encoder(batch))
    alignment = (1 - F.cosine_similarity(reconstruction, batch, dim=-1)).mean()
    loss = loss + PARAMETERS["input_info_ratio"] * alignment

    coefficients = model.phi(batch)
    selected = np.random.choice(len(batch), int(len(batch) * 0.8), replace=False)
    coefficients = coefficients[selected]
    if len(coefficients):
        products = coefficients @ coefficients.T
        left_norm = coefficients.square().sum(-1, keepdim=True).sqrt()
        right_norm = coefficients.T.square().sum(0, keepdim=True).sqrt()
        similarity = products / (left_norm @ right_norm)
        mask = 1 - torch.eye(len(coefficients), device=batch.device)
        penalty = (mask * similarity).sum() / len(coefficients) / len(coefficients)
        loss = loss + PARAMETERS["cl_ratio"] * penalty
    return loss


def train(train_data, test_data, seed, batch_size, device):
    device = torch.device(device)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    config = dict(PARAMETERS, data_dim=train_data.shape[1], device=str(device))
    model = PN(config).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=PARAMETERS["lr"], weight_decay=PARAMETERS["weight_decay"]
    )
    decay = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=PARAMETERS["learning_rate_decay"])
    samples = TensorDataset(torch.from_numpy(train_data), torch.arange(len(train_data)))
    loader = DataLoader(samples, batch_size=PARAMETERS["batch_size"], shuffle=False, drop_last=False)
    for _ in range(TOTAL_EPOCHS):
        model.train()
        total_loss = 0.0
        for cpu_batch, _ in loader:
            batch = cpu_batch.to(device)
            loss = training_loss(model, batch)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite DRL training loss")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(batch)
        decay.step()
        if not math.isfinite(total_loss / len(train_data)):
            raise FloatingPointError("Non-finite DRL epoch loss")
    return model, optimizer


@torch.no_grad()
def score(model, optimizer, test_data, noise_seed, device):
    model.eval()
    parts = []
    batch_size = PARAMETERS["batch_size"]
    for start in range(0, len(test_data), batch_size):
        batch = torch.as_tensor(test_data[start : start + batch_size], device=device)
        encoded = model.encoder(batch)
        projection = model.phi(batch) @ model.prototype
        error = F.mse_loss(encoded, projection, reduction="none").mean(-1)
        parts.append(error.cpu().numpy())
    return np.concatenate(parts)


def checkpoint(model, optimizer):
    return {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "config": model.model_config,
    }
