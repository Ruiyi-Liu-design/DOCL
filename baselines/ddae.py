from model.training import train


PARAMETERS = {
    "learning_rate": 2e-4,
    "beta_min": 1e-4,
    "beta_max": 0.005,
    "order_weight": 0.0,
    "margin_coefficient": 0.0,
    "warmup_epochs": 0,
}


def train_ddae(train_data, test_data, seed, batch_size, device):
    return train(train_data, test_data, seed, batch_size, device, **PARAMETERS)
