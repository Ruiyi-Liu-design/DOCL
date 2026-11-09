import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from model.scoring import SCORE_BATCH_SIZE
from model.training import TOTAL_EPOCHS


PARAMETERS = {"learning_rate": 0.001, "hidden_widths": [512, 512]}


def train_ae(train_data, test_data, seed, batch_size, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    width = train_data.shape[1]
    first, second = PARAMETERS["hidden_widths"]
    model = nn.Sequential(
        nn.Linear(width, first),
        nn.LeakyReLU(),
        nn.Linear(first, second),
        nn.LeakyReLU(),
        nn.Linear(second, width),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=PARAMETERS["learning_rate"])
    loader = DataLoader(torch.from_numpy(train_data), batch_size=batch_size, shuffle=True, drop_last=False)

    for _ in range(TOTAL_EPOCHS):
        model.train()
        for cpu_batch in loader:
            batch = cpu_batch.to(device)
            loss = nn.functional.mse_loss(model(batch), batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    return model, None


@torch.no_grad()
def score_ae(model, scheduler, test_data, noise_seed, device):
    model.eval()
    parts = []
    for start in range(0, len(test_data), SCORE_BATCH_SIZE):
        batch = torch.from_numpy(test_data[start : start + SCORE_BATCH_SIZE]).to(device)
        parts.append(torch.linalg.vector_norm(model(batch) - batch, dim=1).cpu().numpy())
    return np.concatenate(parts).astype(np.float64)
