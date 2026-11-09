"""Isolated CPU worker for the pinned main-table PyOD implementations."""

import argparse
import json
import math
import platform
import random
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter


def inspect_runtime():
    python = platform.python_version()
    if not python.startswith("3.12."):
        raise RuntimeError(f"The PyOD worker requires Python 3.12, found {python}")
    requirements = Path(__file__).with_name("requirements.txt")
    packages = {}
    for line in requirements.read_text(encoding="utf-8").splitlines():
        name, expected = line.split("==")
        try:
            actual = version(name)
        except PackageNotFoundError:
            actual = None
        if actual != expected:
            raise RuntimeError(f"Expected {name}=={expected} in the PyOD environment, found {actual}")
        packages[name] = actual
    return {"python": python, "platform": platform.platform(), "device": "cpu", "packages": packages}


@contextmanager
def legacy_keras_seed_bound():
    # Legacy Keras passes an integral float to randint. Preserve the archived integer bound.
    randrange = random.Random.randrange

    def integer_seed_bound(self, start, stop=None, step=1):
        if start == 1 and isinstance(stop, float) and stop == 1_000_000_001:
            stop = 1_000_000_001
        return randrange(self, start, stop, step)

    random.Random.randrange = integer_seed_bound
    try:
        yield
    finally:
        random.Random.randrange = randrange


def training_record(model, train_data):
    import numpy as np

    losses = model.history_["loss"]
    steps = int(model.model_.optimizer.iterations.numpy())
    expected = 100 * math.ceil(len(train_data) / model.batch_size)
    if len(losses) != 100 or steps != expected or not np.isfinite(losses).all():
        raise RuntimeError("The PyOD optimizer did not complete the expected finite full-array updates")
    return {
        "epochs": len(losses),
        "optimizer_steps": steps,
        "batch_size": model.batch_size,
        "all_original_normal_rows": len(train_data),
    }


def run(work):
    import numpy as np
    from threadpoolctl import threadpool_limits

    from baselines import deepsvdd, knn, vae

    config = json.loads((work / "config.json").read_text(encoding="utf-8"))
    method, seed, banks = config["method"], config["seed"], config["banks"]
    module = {"VAE": vae, "DeepSVDD": deepsvdd, "kNN": knn}[method]
    with np.load(work / "inputs.npz", allow_pickle=False) as arrays:
        train_data, test_data = arrays["train"], arrays["test"]

    tf = None
    if method != "kNN":
        import tensorflow as tf

        tf.config.threading.set_intra_op_parallelism_threads(2)
        tf.config.threading.set_inter_op_parallelism_threads(2)

    timing = {}
    with threadpool_limits(limits=2), legacy_keras_seed_bound():
        random.seed(seed)
        np.random.seed(seed)
        if tf is not None:
            tf.keras.utils.set_random_seed(seed)
        start = perf_counter()
        model, parameters = module.fit(train_data, seed)
        timing["train_seconds"] = perf_counter() - start
        training = {"epochs": None, "all_original_normal_rows": len(train_data)}
        if tf is not None:
            training.update(training_record(model, train_data))

        scores = {}
        for bank in (banks if method == "VAE" else ("A",)):
            if tf is not None:
                tf.random.set_seed(banks[bank])
            start = perf_counter()
            scores[bank] = np.asarray(model.decision_function(test_data), dtype=np.float64).reshape(-1)
            timing[f"score_{bank}_seconds"] = perf_counter() - start
        if method != "VAE":
            scores["B"] = scores["A"]

    if any(score.shape != (len(test_data),) or not np.isfinite(score).all() for score in scores.values()):
        raise ValueError("PyOD scores are non-finite or do not cover the full test split")

    training["n_features"] = train_data.shape[1]
    np.savez(work / "scores.npz", **scores)
    np.savez(work / "checkpoint.npz", **module.checkpoint(model, train_data))
    (work / "result.json").write_text(
        json.dumps({"training": training, "parameters": parameters, "timing": timing}, allow_nan=False),
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect", action="store_true")
    parser.add_argument("work", type=Path, nargs="?")
    args = parser.parse_args()
    runtime = inspect_runtime()
    if args.inspect:
        print(json.dumps(runtime))
    else:
        run(args.work)


if __name__ == "__main__":
    main()
