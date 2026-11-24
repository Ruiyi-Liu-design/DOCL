"""Fixed Gaussian-noise DAE from the archived native7 benchmark."""
import random
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from vendor.AnoDDAE.src.model import DiffusionDenoiser

PARAMETERS = dict(learning_rate=0.001, sigma=0.1, hidden_widths=[512, 512], epochs=100)


def train(train_data, test_data, seed, batch_size, device):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    model = DiffusionDenoiser(train_data.shape[1], [512, 512], time_emb_dim=0).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=PARAMETERS['learning_rate'])
    loader = DataLoader(TensorDataset(torch.from_numpy(train_data), torch.arange(len(train_data))),
                        batch_size=batch_size, shuffle=True, drop_last=False)
    for _ in range(100):
        model.train()
        for cpu_x, _ in loader:
            x = cpu_x.to(device)
            noisy = x + PARAMETERS['sigma'] * torch.randn_like(x)
            loss = F.mse_loss(model(noisy, torch.zeros(len(x), device=device)), x)
            if not torch.isfinite(loss): raise FloatingPointError('Non-finite DAE loss')
            optimizer.zero_grad(); loss.backward(); optimizer.step()
    return model, {'batch_size': batch_size, 'optimizer': optimizer.state_dict()}


@torch.no_grad()
def score(model, state, test_data, noise_seed, device):
    model.eval(); parts = []
    for start in range(0, len(test_data), state['batch_size']):
        x = torch.as_tensor(test_data[start:start+state['batch_size']], device=device)
        parts.append(torch.linalg.vector_norm(model(x, torch.zeros(len(x), device=device))-x, dim=1).cpu().numpy())
    return np.concatenate(parts)


def checkpoint(model, state):
    return dict(model=model.state_dict(), optimizer=state['optimizer'], parameters=PARAMETERS)
