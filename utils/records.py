import hashlib
import json
import os
import traceback
from datetime import datetime, timezone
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
        handle.write(json.dumps(dict(pid=os.getpid(), utc=datetime.now(timezone.utc).isoformat())))
        handle.flush()
        yield
    finally:
        handle.close()
        lock.unlink()


@contextmanager
def method_output(path):
    # Preserve failed/interrupted work. Resume never silently retries an attempt.
    staging = path.with_name(f'.{path.name}.inprogress')
    if staging.exists():
        raise FileExistsError(f'Existing interrupted/failed attempt requires review: {staging}')
    staging.mkdir()
    try:
        yield staging
        staging.rename(path)
    except BaseException as error:
        write_json(staging/'failure.json', dict(status='FAILED_OR_INTERRUPTED_PRESERVED',
            utc=datetime.now(timezone.utc).isoformat(), error_type=type(error).__name__,
            error=str(error), traceback=traceback.format_exc()))
        raise


def metrics_for(y, score):
    if score.shape != y.shape or not np.isfinite(score).all():
        raise ValueError("Scores must be finite and aligned with the test labels")
    precision, recall, _ = precision_recall_curve(y, score)
    actual = {
        "AP": float(average_precision_score(y, score)),
        "ROC-AUC": float(roc_auc_score(y, score)),
        "PR-AUC": float(auc(recall, precision)),
    }
    order = np.argsort(-score, kind='stable')
    ends = np.r_[np.flatnonzero(np.diff(score[order]) != 0), len(y)-1]
    tp = np.cumsum(y[order], dtype=np.int64)[ends]
    precision = tp / (ends+1)
    recall = tp / tp[-1]
    fpr = (ends+1-tp) / (len(y)-tp[-1])
    def trap(a, x): return float(np.sum(np.diff(x)*(a[1:]+a[:-1])/2))
    independent = {
        'AP': float(np.sum(np.diff(np.r_[0, recall])*precision)),
        'PR-AUC': trap(np.r_[1, precision], np.r_[0, recall]),
        'ROC-AUC': trap(np.r_[0, recall], np.r_[0, fpr]),
    }
    if any(abs(actual[k]-independent[k]) > 1e-12 for k in actual):
        raise ArithmeticError('Independent metric implementation disagrees with sklearn')
    return actual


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
