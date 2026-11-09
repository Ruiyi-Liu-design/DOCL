"""R49 reconstruction scoring with an independent noise stream."""

import torch


SCORE_BATCH_SIZE = 8192


@torch.no_grad()
def reconstruct(model, scheduler, test, noise_seed, device):
    """Sum the unsquared L2 reconstruction errors over all 49 timesteps."""
    model.eval()
    samples = torch.from_numpy(test).to(device)
    generator = torch.Generator(device=device).manual_seed(noise_seed)
    scores = torch.zeros(len(samples), device=device)
    for timestep in range(1, scheduler.num_timesteps):
        for start in range(0, len(samples), SCORE_BATCH_SIZE):
            batch = samples[start : start + SCORE_BATCH_SIZE]
            noise = torch.randn(batch.shape, device=device, generator=generator)
            signal = scheduler.alpha_bar[timestep]
            noisy_batch = signal.sqrt() * batch + (1 - signal).sqrt() * noise
            times = torch.full((len(batch),), timestep, device=device, dtype=torch.int64)
            error = (batch - model(noisy_batch, times)).norm(dim=1)
            scores[start : start + len(batch)] += error
    return scores.cpu().numpy()
