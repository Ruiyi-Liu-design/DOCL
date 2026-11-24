"""Run one frozen K04 or paired reconstruction-only model on canonical binary data."""

from argparse import ArgumentParser
from pathlib import Path
import json

import core
import numpy as np
import torch

from vendor.AnoDDAE.src.utils import evaluate_anomaly_detection, get_batch_size, normalize_data

BANK_OFFSETS = {"A": 2_000_000, "B": 12_000_000}


def read_canonical(path):
    with np.load(path, allow_pickle=False) as archive:
        x = archive["X"]
        labels = archive["y"].reshape(-1)
    if x.ndim != 2 or x.shape[1] == 0 or len(x) != len(labels) or not np.isfinite(x).all():
        raise ValueError("Expected a finite two-dimensional X and one label per row.")
    if not np.array_equal(np.unique(labels), [0, 1]):
        raise ValueError("Expected binary labels 0 (normal) and 1 (anomaly).")
    if np.count_nonzero(labels == 0) < 2:
        raise ValueError("At least two normal rows are required.")
    return x, labels.astype(np.int64)


def split_ids(labels, seed):
    normal = np.flatnonzero(labels == 0)
    np.random.RandomState(seed).shuffle(normal)
    midpoint = len(normal) // 2
    train = normal[:midpoint]
    test = np.concatenate((normal[midpoint:], np.flatnonzero(labels == 1)))
    return train, test


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Canonical .npz containing X and binary y.")
    parser.add_argument("output", type=Path, help="New directory for weights, scores and metrics.")
    parser.add_argument("--method", required=True, choices=("DOCL", "DDAE"))
    parser.add_argument("--seed", required=True, type=int, choices=(42, 43, 44))
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu for a smoke test.")
    core.configure()
    raw, labels = read_canonical(args.input)
    standardized = normalize_data(raw)
    train_ids, test_ids = split_ids(labels, args.seed)
    train = np.ascontiguousarray(standardized[train_ids], dtype=np.float32)
    test = np.ascontiguousarray(standardized[test_ids], dtype=np.float32)
    truth = labels[test_ids]
    batch = get_batch_size(len(raw))
    args.output.mkdir(parents=True, exist_ok=False)
    weight, margin = (0.1, 0.25) if args.method == "DOCL" else (0.0, 0.0)
    model, scheduler, _, trace = core.train100(
        train, test, args.seed, batch, args.device, weight, margin,
        hidden=(1024, 512), learning_rate=0.002, beta_recon=0.02, beta_aux=0.02,
    )
    model.eval()
    scores = {}
    metrics = {}
    stream_hashes = {}
    for bank, offset in BANK_OFFSETS.items():
        vector, _, _, stream_hash = core.reconstruct(
            model, scheduler, test, args.seed + offset, torch.device(args.device)
        )
        if not np.isfinite(vector).all():
            raise ArithmeticError(f"Nonfinite R49 values in bank {bank}.")
        scores[f"R_{bank}"] = vector
        metrics[bank] = {
            key: float(value) for key, value in evaluate_anomaly_detection(vector, truth).items()
        }
        if abs(metrics[bank]["AP"] - core.independent_ap(truth, vector)) >= 1e-12:
            raise ArithmeticError(f"AP mismatch in bank {bank}.")
        stream_hashes[bank] = stream_hash
    torch.save(model.state_dict(), args.output / "model.pt")
    np.savez_compressed(
        args.output / "scores.npz", **scores, labels=truth,
        train_indices=train_ids, test_indices=test_ids,
    )
    result = {
        "method": args.method, "seed": args.seed, "device": args.device, "batch_size": batch,
        "training": trace, "metrics": metrics, "scoring_rng": stream_hashes,
    }
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
