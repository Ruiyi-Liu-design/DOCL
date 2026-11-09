from baselines.pyod_runtime import run_isolated


PARAMETERS = {
    "n_neighbors": 5,
    "method": "largest",
    "radius": 1.0,
    "algorithm": "auto",
    "leaf_size": 30,
    "metric": "minkowski",
    "p": 2,
    "metric_params": None,
    "contamination": 0.1,
    "n_jobs": 1,
}


def fit(train_data, seed):
    from pyod.models.knn import KNN

    model = KNN(**PARAMETERS)
    model.fit(train_data)
    return model, PARAMETERS


def checkpoint(model, train_data):
    # The training reference and constructor parameters fully determine the neighbor index.
    return {"reference": train_data}


def run(train_data, test_data, seed, banks, *, python, workspace):
    return run_isolated("kNN", train_data, test_data, seed, banks, python=python, workspace=workspace)
