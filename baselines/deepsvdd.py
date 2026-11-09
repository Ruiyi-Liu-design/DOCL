import numpy as np

from baselines.pyod_runtime import run_isolated


MODEL_OPTIONS = {"epochs": 100, "batch_size": 32, "preprocessing": False, "validation_size": 0, "verbose": 0}
PARAMETERS = {**MODEL_OPTIONS, "score_seed_offsets": {"A": 3000000, "B": 3000000}}


def fit(train_data, seed):
    from pyod.models.deep_svdd import DeepSVDD

    options = {**MODEL_OPTIONS, "random_state": seed}
    model = DeepSVDD(**options)
    model.fit(train_data)
    return model, options


def checkpoint(model, train_data):
    weights = {f"weight_{index}": weight for index, weight in enumerate(model.model_.get_weights())}
    return {**weights, "center": np.asarray(model.c)}


def run(train_data, test_data, seed, banks, *, python, workspace):
    return run_isolated("DeepSVDD", train_data, test_data, seed, banks, python=python, workspace=workspace)
