"""Fixed 100-epoch training protocol shared by the two denoisers."""

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from model.docl import DOCLDenoiser, ordered_contrastive_loss
from model.scoring import SCORE_BATCH_SIZE
from vendor.AnoDDAE.src.model import DiffusionScheduler


TOTAL_EPOCHS = 100
DIFFUSION_STEPS = 50
AUXILIARY_SEED_OFFSET = 1_000_000


@torch.no_grad()
def replay_evaluation_noise(test, scheduler, device):
    """Consume the draws made by the upstream evaluation every ten epochs."""
    for timestep in range(1, scheduler.num_timesteps):
        for start in range(0, len(test), SCORE_BATCH_SIZE):
            batch = torch.from_numpy(test[start : start + SCORE_BATCH_SIZE]).to(device)
            times = torch.full((len(batch),), timestep, device=device, dtype=torch.int64)
            scheduler.q_sample(batch, times)


def train(
    train,
    test,
    seed,
    batch_size,
    device,
    *,
    learning_rate,
    beta_min,
    beta_max,
    order_weight=0.0,
    margin_coefficient=0.0,
    warmup_epochs=0,
):
    """Train the fixed denoiser and return it with its scoring schedule."""
    device = torch.device(device)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = DOCLDenoiser(train.shape[1], [512, 512], 4, activation="lrelu").to(device)
    scheduler = DiffusionScheduler(DIFFUSION_STEPS, device, beta_start=beta_min, beta_end=beta_max)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    dataset = TensorDataset(torch.from_numpy(train), torch.arange(len(train)))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    auxiliary_generator = torch.Generator(device=device).manual_seed(seed + AUXILIARY_SEED_OFFSET)

    for epoch in range(1, TOTAL_EPOCHS + 1):
        model.train()
        total_loss = torch.zeros((), dtype=torch.float64, device=device)
        for cpu_batch, _ in loader:
            batch = cpu_batch.to(device)
            timesteps = torch.randint(1, scheduler.num_timesteps, (len(batch),), device=device).long()
            noisy_batch, _ = scheduler.q_sample(batch, timesteps)
            loss = F.mse_loss(model(noisy_batch, timesteps.float()), batch)
            if epoch > warmup_epochs and order_weight:
                order_loss, _ = ordered_contrastive_loss(
                    model, batch, scheduler, auxiliary_generator, margin_scale=margin_coefficient
                )
                loss = loss + order_weight * order_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.detach().double() * len(batch)

        if not torch.isfinite(total_loss).item():
            raise FloatingPointError(f"Non-finite training loss at epoch {epoch}")
        if epoch % 10 == 0:
            replay_evaluation_noise(test, scheduler, device)

    return model, scheduler
