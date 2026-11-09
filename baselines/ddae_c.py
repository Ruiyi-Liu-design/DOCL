import random

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from model.scoring import SCORE_BATCH_SIZE
from model.training import DIFFUSION_STEPS, TOTAL_EPOCHS, replay_evaluation_noise
from vendor.AnoDDAE.src.model import DiffusionDenoiser, DiffusionScheduler


PARAMETERS = {"learning_rate": 0.001, "alpha": 0.5, "positive_seed_offset": 1_000_000}


def encode(model, samples, timesteps):
    embedding = model.sine_cosine_transform_timesteps(timesteps)
    return model.network[:-1](torch.cat([samples, embedding], dim=1))


def contrastive_loss(model, samples, positives, noisy_samples, timesteps):
    clean = encode(model, samples, timesteps)
    positive = encode(model, positives, timesteps)
    noisy = encode(model, noisy_samples, timesteps)
    positive_error = (clean - positive).square().sum(dim=1)
    margin = 1 + timesteps.float() / DIFFUSION_STEPS
    negative_error = F.relu(margin - torch.linalg.vector_norm(clean - noisy, dim=1)).square()
    return 0.5 * (positive_error.mean() + negative_error.mean())


def train_ddae_c(train_data, test_data, seed, batch_size, device):
    device = torch.device(device)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = DiffusionDenoiser(train_data.shape[1], [512, 512], time_emb_dim=4).to(device)
    scheduler = DiffusionScheduler(DIFFUSION_STEPS, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=PARAMETERS["learning_rate"])
    training = torch.from_numpy(train_data)
    dataset = TensorDataset(training, torch.arange(len(training)))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    positive_rng = torch.Generator().manual_seed(seed + PARAMETERS["positive_seed_offset"])
    alpha = PARAMETERS["alpha"]

    for epoch in range(1, TOTAL_EPOCHS + 1):
        model.train()
        for cpu_batch, _ in loader:
            batch = cpu_batch.to(device)
            timesteps = torch.randint(1, DIFFUSION_STEPS, (len(batch),), device=device).long()
            noisy, _ = scheduler.q_sample(batch, timesteps)
            reconstruction = F.mse_loss(model(noisy, timesteps.float()), batch)
            indices = torch.randint(len(training), (len(batch),), generator=positive_rng)
            positives = training[indices].to(device)
            contrastive = contrastive_loss(model, batch, positives, noisy, timesteps)
            loss = (1 - alpha) * reconstruction + alpha * contrastive
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite DDAE-C training loss")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if epoch % 10 == 0:
            replay_evaluation_noise(test_data, scheduler, device)

    return model, scheduler


@torch.no_grad()
def score_ddae_c(model, scheduler, test_data, noise_seed, device):
    model.eval()
    generator = torch.Generator(device=device).manual_seed(noise_seed)
    scores = np.zeros(len(test_data), np.float32)
    for timestep in range(1, scheduler.num_timesteps):
        for start in range(0, len(test_data), SCORE_BATCH_SIZE):
            batch = torch.as_tensor(test_data[start : start + SCORE_BATCH_SIZE], device=device)
            noise = torch.randn(batch.shape, device=device, generator=generator)
            signal = scheduler.alpha_bar[timestep]
            noisy = signal.sqrt() * batch + (1 - signal).sqrt() * noise
            times = torch.full((len(batch),), timestep, device=device, dtype=torch.int64)
            error = torch.linalg.vector_norm(batch - model(noisy, times), dim=1)
            scores[start : start + len(batch)] += error.cpu().numpy()
    return scores
