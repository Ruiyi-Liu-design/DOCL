import argparse
import csv
import math
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from utils.records import metrics_for, read_json, score_seeds, verify_method, write_json

ROOT = Path(__file__).resolve().parent
METRICS = ("AP", "ROC-AUC", "PR-AUC")


def collect(root, config):
    rows = []
    times = []
    offsets = config["scoring_seed_offsets"]
    for dataset in config["datasets"]:
        for seed in config["training_seeds"]:
            split_dir = root / dataset / f"seed{seed}"
            split_path = split_dir / "split.json"
            split = read_json(split_path)
            if (split["dataset"], split["seed"]) != (dataset, seed):
                raise ValueError(f"Unexpected split identity: {split_path}")
            if split["preprocessing"]["source_sha256"] != config["input_sha256"][dataset]:
                raise ValueError(f"Unexpected dataset checksum: {split_path}")
            for method in config["methods"]:
                path = split_dir / method
                record = verify_method(path, split_path)
                expected_seeds = score_seeds(config, seed, method)
                expected_banks = ["A"] if method in config.get("single_score_methods", []) else list(offsets)
                if record["method"] != method or record["score_seeds"] != expected_seeds:
                    raise ValueError(f"Unexpected method or bank seeds: {path}")
                if record.get("computed_banks", list(offsets)) != expected_banks:
                    raise ValueError(f"Unexpected computed banks: {path}")
                timing = read_json(path / "timing.json")
                timing_keys = ("train_seconds", *(f"score_{bank}_seconds" for bank in offsets))
                if any(not math.isfinite(timing[key]) or timing[key] < 0 for key in timing_keys):
                    raise ValueError(f"Invalid timing record: {path}")
                identity = {"dataset": dataset, "seed": seed, "method": method}
                times.append({**identity, "computed_banks": " ".join(expected_banks),
                              **{key: timing[key] for key in timing_keys}})
                with np.load(path / "scores.npz", allow_pickle=False) as data:
                    if expected_banks == ["A"] and not np.array_equal(data["scores_A"], data["scores_B"]):
                        raise ValueError(f"Deterministic scoring banks differ: {path}")
                    for bank in offsets:
                        actual = metrics_for(data["labels"], data[f"scores_{bank}"])
                        if any(abs(actual[metric] - record["metrics"][bank][metric]) > 1e-12 for metric in METRICS):
                            raise ValueError(f"Saved metrics disagree with scores: {path}, bank {bank}")
                        rows.append({**identity, "bank": bank, **actual})
    return rows, times


def summarize(config, rows, times):
    by_bank = {(r["dataset"], r["seed"], r["method"], r["bank"]): r for r in rows}
    per_seed = {}
    per_dataset = []
    paired = []
    seeds, banks = config["training_seeds"], config["scoring_seed_offsets"]
    for dataset in config["datasets"]:
        for method in config["methods"]:
            for seed in seeds:
                per_seed[dataset, seed, method] = {
                    metric: mean(by_bank[dataset, seed, method, bank][metric] for bank in banks)
                    for metric in METRICS
                }
            per_dataset.append({
                "dataset": dataset,
                "method": method,
                **{metric: mean(per_seed[dataset, seed, method][metric] for seed in seeds) for metric in METRICS},
                **{f"{metric}_seed_sd": stdev(per_seed[dataset, seed, method][metric] for seed in seeds)
                   if len(seeds) > 1 else None for metric in METRICS},
            })
        if {"DDAE", "DOCL"}.issubset(config["methods"]):
            for seed in seeds:
                paired.append({
                    "dataset": dataset,
                    "seed": seed,
                    **{f"{metric}_DOCL_minus_DDAE_pp":
                       100 * (per_seed[dataset, seed, "DOCL"][metric] - per_seed[dataset, seed, "DDAE"][metric])
                       for metric in METRICS},
                })

    macro = {}
    for method in config["methods"]:
        method_rows = [r for r in per_dataset if r["method"] == method]
        method_times = [r for r in times if r["method"] == method]
        macro[method] = {
            "metrics_percent": {metric: 100 * mean(r[metric] for r in method_rows) for metric in METRICS},
            "macro_seed_sd_pp": {
                metric: 100 * stdev(
                    mean(per_seed[d, seed, method][metric] for d in config["datasets"]) for seed in seeds
                ) if len(seeds) > 1 else None for metric in METRICS
            },
            "mean_train_seconds_per_model": mean(r["train_seconds"] for r in method_times),
            "mean_score_seconds_per_bank": mean(
                r[f"score_{bank}_seconds"]
                for r in method_times for bank in r.get("computed_banks", " ".join(banks)).split()
            ),
        }
    summary = {
        "dataset_count": len(config["datasets"]),
        "training_seeds": seeds,
        "scoring_banks": list(banks),
        "epochs": config["epochs"],
        "methods": macro,
    }
    if paired:
        summary["DOCL_minus_DDAE_pp"] = {
            metric: mean(r[f"{metric}_DOCL_minus_DDAE_pp"] for r in paired) for metric in METRICS
        }
    return per_dataset, paired, summary


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Verify and summarize a completed paired benchmark")
    parser.add_argument("experiment", type=Path, help="Experiment directory under results/")
    args = parser.parse_args()
    root = args.experiment
    config = read_json(root / "config.json")
    read_json(root / "environment.json")
    rows, times = collect(root, config)
    per_dataset, paired, summary = summarize(config, rows, times)
    for filename, table in (
        ("metrics_by_seed_bank.csv", rows),
        ("timing_by_model.csv", times),
        ("metrics_by_dataset.csv", per_dataset),
        ("paired_deltas_by_seed.csv", paired),
    ):
        if table:
            write_csv(root / filename, table)
    write_json(root / "summary.json", summary)
    print(root / "summary.json")


if __name__ == "__main__":
    main()
