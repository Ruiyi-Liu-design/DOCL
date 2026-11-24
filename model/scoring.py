"""Original R49 reconstruction score; independent A/B noise streams."""
import torch
from model.core import reconstruct as reconstruct_with_trace

SCORE_BATCH_SIZE = 8192


def reconstruct(model, scheduler, test, noise_seed, device):
    model.eval()
    score, _, _, rng_hash = reconstruct_with_trace(model, scheduler, test, noise_seed, torch.device(device))
    if not hasattr(model, 'scoring_rng'):
        model.scoring_rng = {}
    model.scoring_rng[str(noise_seed)] = rng_hash
    return score
