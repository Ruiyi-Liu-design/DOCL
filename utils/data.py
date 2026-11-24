import hashlib

import numpy as np
from scipy.io import loadmat

from utils.records import read_json, sha256
from vendor.AnoDDAE.src.utils import get_batch_size, normalize_data


def catalog(data_dir):
    records = read_json(data_dir / "schemas" / "datasets.json")["datasets"]
    entries = {item["id"]: item for item in records}
    if len(entries) != len(records):
        raise ValueError("Duplicate dataset IDs in the manifest")
    return entries


def array_sha256(values):
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def load_dataset(data_dir, entry):
    path = data_dir / entry["file"]
    if sha256(path) != entry["sha256"]:
        raise ValueError(f"Data checksum mismatch: {path}")
    arrays = loadmat(path, variable_names=("X", "y", "source_row_id"))
    raw_x = arrays["X"]
    y = arrays["y"].reshape(-1)
    source_ids = arrays["source_row_id"].reshape(-1).astype(np.int64)
    if raw_x.shape != (entry["rows"], entry["features"]) or len(y) != len(raw_x) or len(source_ids) != len(y):
        raise ValueError(f"Invalid X/y shapes: {path}")
    if not np.isfinite(raw_x).all() or set(np.unique(y)) != {0, 1}:
        raise ValueError(f"Expected finite features and binary 0/1 labels: {path}")
    # Preserve the original layout before the scaler's floating-point reductions.
    raw_x = np.asarray(raw_x, order=entry["x_order"])
    y = y.astype(np.int64)
    if str(raw_x.dtype) != entry["x_dtype"] or array_sha256(raw_x) != entry["raw_x_sha256"]:
        raise ValueError(f"Raw X does not match the recorded benchmark input: {path}")
    if array_sha256(y) != entry["y_sha256"]:
        raise ValueError(f"Labels do not match the recorded benchmark input: {path}")
    if array_sha256(source_ids) != entry["source_row_id_sha256"]:
        raise ValueError(f"Source row IDs do not match the recorded benchmark input: {path}")
    x = np.ascontiguousarray(normalize_data(raw_x), dtype=np.float32)
    normalized_hash = array_sha256(x)
    if normalized_hash != entry["normalized_x_sha256"]:
        raise ValueError(f"Normalized X does not match the recorded benchmark input: {path}")
    return x, y, source_ids, {
        "name": "AnoDDAE.normalize_data",
        "fit_scope": "all raw X rows before splitting",
        "source_sha256": entry["sha256"],
        "input_dtype": str(raw_x.dtype),
        "input_order": entry["x_order"],
        "model_dtype": str(x.dtype),
        "normalized_x_sha256": normalized_hash,
    }


def split_indices(y, seed):
    normals = np.flatnonzero(y == 0)
    np.random.RandomState(seed).shuffle(normals)
    half = len(normals) // 2
    return normals[:half], np.r_[normals[half:], np.flatnonzero(y == 1)]


def split_record(entry, y, source_ids, seed, preprocessing):
    train, test = split_indices(y, seed)
    dataset = entry["id"]
    if not len(train):
        raise ValueError(f"{dataset} has too few normal samples to split")
    actual = {
        "train_indices_sha256": array_sha256(train.astype(np.int64)),
        "test_indices_sha256": array_sha256(test.astype(np.int64)),
        "labels_sha256": array_sha256(y[test]),
    }
    expected = entry["splits"][str(seed)]
    if any(expected[key] != checksum for key, checksum in actual.items()):
        raise ValueError(f"Row IDs or labels differ from the recorded split: {dataset}, seed {seed}")
    return {
        "dataset": dataset,
        "seed": seed,
        "index_base": 0,
        "batch_size": get_batch_size(len(y)),
        "train_indices": train.tolist(),
        "test_indices": test.tolist(),
        "train_source_row_ids": source_ids[train].tolist(),
        "test_source_row_ids": source_ids[test].tolist(),
        "test_labels": y[test].tolist(),
        "preprocessing": preprocessing,
    }
