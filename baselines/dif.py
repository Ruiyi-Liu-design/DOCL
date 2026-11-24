"""Deep Isolation Forest with the frozen query-identity compatibility fix."""
import random
import numpy as np
import torch
from vendor.DIF.dif import DIF

PARAMETERS = dict(n_ensemble=50, n_estimators=6, max_samples=256, n_processes=1,
                  hidden_dims=[500, 100], rep_dim=20, hidden_activation='tanh',
                  gradient_training=False)


def train(train_data, test_data, seed, batch_size, device):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    model = DIF(seed=seed, random_state=seed, device=str(device), verbose=0, n_processes=1)
    model.fit(train_data)
    return model, None


@torch.no_grad()
def score(model, scheduler, test_data, noise_seed, device):
    return np.asarray(model.predict_score(test_data), dtype=np.float64).reshape(-1)


def checkpoint(model, scheduler):
    # Preserve both the random representations and fitted forests, required for inference.
    import pickle
    return dict(parameters=PARAMETERS, detector_pickle=pickle.dumps(model, protocol=5))
