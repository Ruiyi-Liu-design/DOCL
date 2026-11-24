"""Stable entry point for the current main-table DOCL recipe."""
from model.core import train100, replay_evaluation_noise

TOTAL_EPOCHS = 100
DIFFUSION_STEPS = 50
PARAMETERS = dict(learning_rate=0.002, beta_min=0.0001, beta_max=0.02,
                  hidden_widths=[1024, 512], order_weight=0.1,
                  margin_coefficient=0.25, warmup_epochs=20)


def train(train_data, test_data, seed, batch_size, device, *, learning_rate=0.002,
          beta_min=0.0001, beta_max=0.02, hidden_widths=(1024, 512),
          order_weight=0.1, margin_coefficient=0.25, warmup_epochs=20):
    if beta_min != 0.0001 or warmup_epochs != 20:
        raise ValueError('The frozen core requires beta_min=.0001 and 20 warm-up epochs.')
    model, scheduler, optimizer, trace = train100(
        train_data, test_data, seed, batch_size, device, order_weight, margin_coefficient,
        hidden=tuple(hidden_widths), learning_rate=learning_rate,
        beta_recon=beta_max, beta_aux=beta_max)
    model.training_record = trace
    model.optimizer_record = optimizer.state_dict()
    return model, scheduler
