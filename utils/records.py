import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    with path.open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def write_json(path, value):
    with TemporaryDirectory(dir=path.parent) as work:
        temporary = Path(work) / path.name
        temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(path)


def bind_json(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"Existing record does not match the current run: {path}")
    else:
        write_json(path, value)


@contextmanager
def experiment_lock(path):
    lock = path / ".run.lock"
    try:
        handle = lock.open("x", encoding="utf-8")
    except FileExistsError as error:
        raise ValueError(f"Experiment is locked: {lock}") from error
    try:
        yield
    finally:
        handle.close()
        lock.unlink()


@contextmanager
def method_output(path):
    # Publish a completed method directory in one rename on the same filesystem.
    with TemporaryDirectory(dir=path.parent, prefix=f".{path.name}-") as work:
        staging = Path(work) / path.name
        staging.mkdir()
        yield staging
        staging.rename(path)


def metrics_for(y, score):
    if score.shape != y.shape or not np.isfinite(score).all():
        raise ValueError("Scores must be finite and aligned with the test labels")
    precision, recall, _ = precision_recall_curve(y, score)
    return {
        "AP": float(average_precision_score(y, score)),
        "ROC-AUC": float(roc_auc_score(y, score)),
        "PR-AUC": float(auc(recall, precision)),
    }


def score_seeds(config, seed, method):
    overrides = config.get("method_scoring_seed_offsets", {})
    offsets = overrides.get(method, config["scoring_seed_offsets"])
    return {bank: seed + offset for bank, offset in offsets.items()}


def verify_method(path, split_path):
    record = read_json(path / "metrics.json")
    if record["split_sha256"] != sha256(split_path):
        raise ValueError(f"Split checksum mismatch: {path}")
    artifacts = record["artifacts"]
    if set(artifacts) != {"model.pt", "scores.npz", "timing.json"}:
        raise ValueError(f"Invalid method artifact inventory: {path}")
    for filename, checksum in artifacts.items():
        if sha256(path / filename) != checksum:
            raise ValueError(f"Artifact checksum mismatch: {path / filename}")
    split = read_json(split_path)
    with np.load(path / "scores.npz", allow_pickle=False) as data:
        if not np.array_equal(data["labels"], split["test_labels"]):
            raise ValueError(f"Labels differ from the shared split: {path}")
        if not np.array_equal(data["test_indices"], split["test_indices"]):
            raise ValueError(f"Test row IDs differ from the shared split: {path}")
    return record
