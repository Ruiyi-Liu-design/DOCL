from baselines.pyod_runtime import run_isolated


MODEL_OPTIONS = {"epochs": 100, "batch_size": 32, "preprocessing": False, "validation_size": 0, "verbose": 0}
PARAMETERS = {
    **MODEL_OPTIONS,
    "encoder_width_multipliers": [4, 2, 1],
    "decoder_width_multipliers": [1, 2, 4],
    "score_seed_offsets": {"A": 3000000, "B": 13000000},
}


def fit(train_data, seed):
    from pyod.models.vae import VAE

    width = train_data.shape[1]
    options = {
        **MODEL_OPTIONS,
        "encoder_neurons": [width * scale for scale in PARAMETERS["encoder_width_multipliers"]],
        "decoder_neurons": [width * scale for scale in PARAMETERS["decoder_width_multipliers"]],
        "random_state": seed,
    }
    model = VAE(**options)
    model.fit(train_data)
    return model, options


def checkpoint(model, train_data):
    return {f"weight_{index}": weight for index, weight in enumerate(model.model_.get_weights())}


def run(train_data, test_data, seed, banks, *, python, workspace):
    return run_isolated("VAE", train_data, test_data, seed, banks, python=python, workspace=workspace)
