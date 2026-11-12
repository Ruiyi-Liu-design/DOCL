"""Check the manuscript's metric aggregations from the supplied CSV tables."""

from collections import defaultdict
import csv
from itertools import product
import json
from math import isfinite
from pathlib import Path
from statistics import mean, stdev


ROOT = Path(__file__).resolve().parent
METRICS = ("pr", "roc", "ap")
SEEDS = (42, 43, 44)
BANKS = ("A", "B")


def load(stem):
    with (ROOT / f"scores_{stem}.csv").open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def check(actual, expected, location):
    if not (isfinite(float(expected)) and abs(actual - float(expected)) <= 1e-10):
        raise ValueError(f"{location}: computed {actual}, exported {expected}")


def index_banks(rows, dataset_count, method_count):
    datasets = sorted({row["dataset_id"] for row in rows})
    methods = sorted({row["method"] for row in rows})
    if len(datasets) != dataset_count or len(methods) != method_count:
        raise ValueError("Unexpected number of datasets or methods")
    keyed = {
        (row["dataset_id"], row["method"], int(row["seed"]), row["bank"]): row
        for row in rows
    }
    if len(rows) != len(keyed) or set(keyed) != set(product(datasets, methods, SEEDS, BANKS)):
        raise ValueError("Duplicated or missing dataset/method/seed/bank row")
    return datasets, methods, keyed


def bank_score(keyed, dataset, method, seed, bank, metric):
    score = float(keyed[dataset, method, seed, bank][f"{metric}_pct"])
    if not 0 <= score <= 100:
        raise ValueError("Metric lies outside its percentage range")
    return score


def seed_score(keyed, dataset, method, seed, metric):
    return mean(bank_score(keyed, dataset, method, seed, bank, metric) for bank in BANKS)


def verify_main():
    datasets, methods, keyed = index_banks(load("main_seed_bank"), 52, 9)
    rows = load("main_dataset")
    values = {(row["dataset_id"], row["method"]): row for row in rows}
    if len(rows) != len(values) or set(values) != set(product(datasets, methods)):
        raise ValueError("Duplicated or missing main dataset result")
    selected = {row["dataset_id"] for row in rows if row["selected24"] == "1"}
    if len(selected) != 24:
        raise ValueError("Incorrect size of selected cohort")
    for (dataset, method), row in values.items():
        if row["selected24"] != str(int(dataset in selected)):
            raise ValueError(f"Inconsistent subset flag for {dataset}")
        for seed, bank in product(SEEDS, BANKS):
            if keyed[dataset, method, seed, bank]["selected24"] != row["selected24"]:
                raise ValueError(f"Inconsistent subset flag in score bank for {dataset}")
        for metric in METRICS:
            seed_scores = [seed_score(keyed, dataset, method, seed, metric) for seed in SEEDS]
            gaps = [
                abs(
                    bank_score(keyed, dataset, method, seed, "A", metric)
                    - bank_score(keyed, dataset, method, seed, "B", metric)
                )
                for seed in SEEDS
            ]
            for suffix, score in (
                ("mean_pct", mean(seed_scores)),
                ("seed_sd_pp", stdev(seed_scores)),
                ("mean_abs_ab_gap_pp", mean(gaps)),
            ):
                check(score, row[f"{metric}_{suffix}"], (dataset, method, metric, suffix))

    scopes = {"full52": datasets, "selected24": sorted(selected)}
    rows = load("main_summary")
    if len(rows) != 18 or {(row["scope"], row["method"]) for row in rows} != set(product(scopes, methods)):
        raise ValueError("Duplicated or missing main summary")
    for row in rows:
        group, method = scopes[row["scope"]], row["method"]
        if int(row["dataset_count"]) != len(group):
            raise ValueError("Incorrect dataset count in main summary")
        for metric in METRICS:
            scores = {
                (d, m): float(values[d, m][f"{metric}_mean_pct"])
                for d, m in product(group, methods)
            }
            ranks, wins = [], []
            for dataset in group:
                ours = scores[dataset, method]
                others = [scores[dataset, m] for m in methods if m != method]
                ranks.append(1 + sum(s > ours for s in others) + sum(s == ours for s in others) / 2)
                wins.append(ours > max(others))
            seed_macros = [
                mean(seed_score(keyed, dataset, method, seed, metric) for dataset in group)
                for seed in SEEDS
            ]
            for suffix, score in (
                ("mean_pct", mean(scores[d, method] for d in group)),
                ("average_rank", mean(ranks)),
                ("strict_wins", sum(wins)),
                ("average_dataset_seed_sd_pp", mean(float(values[d, method][f"{metric}_seed_sd_pp"]) for d in group)),
                ("macro_seed_sd_pp", stdev(seed_macros)),
            ):
                check(score, row[f"{metric}_{suffix}"], (row["scope"], method, metric, suffix))


def verify_auxiliary(prefix, method_count):
    datasets, methods, keyed = index_banks(load(f"{prefix}_seed_bank"), 24, method_count)
    rows = load(f"{prefix}_summary")
    expected_scopes = (*map(str, SEEDS), "all")
    if len(rows) != len(methods) * 4 or {(r["method"], r["seed"]) for r in rows} != set(product(methods, expected_scopes)):
        raise ValueError(f"Duplicated or missing {prefix} summary")
    macro = defaultdict(dict)
    for row in rows:
        if int(row["dataset_count"]) != 24 or row["bank"] != "mean_A_B":
            raise ValueError(f"Incorrect dataset count or bank in {prefix} summary")
        method, scope = row["method"], row["seed"]
        for metric in METRICS:
            macros = [mean(seed_score(keyed, d, method, s, metric) for d in datasets) for s in SEEDS]
            score = mean(macros) if scope == "all" else macros[SEEDS.index(int(scope))]
            macro[(method, scope)][metric] = score
            check(score, row[f"{metric}_mean_pct"], (prefix, method, scope, metric))
            if scope == "all":
                check(stdev(macros), row[f"{metric}_macro_seed_sd_pp"], (prefix, method, metric, "SD"))

    if prefix == "ablation":
        matched = load("ablation_matched")
        if len(matched) != 4 or {r["seed"] for r in matched} != set(expected_scopes):
            raise ValueError("Duplicated or missing matched ablation summary")
        for row in matched:
            scope = row["seed"]
            for metric in METRICS:
                ddae = macro[("DDAE (matched)", scope)][metric]
                docl = macro[("DOCL (uniform)", scope)][metric]
                for suffix, score in (("ddae_pct", ddae), ("docl_pct", docl), ("docl_minus_ddae_pp", docl - ddae)):
                    check(score, row[f"{metric}_{suffix}"], (scope, metric, suffix))


def verify_k04_matched():
    rows = load("k04_matched_seed_bank")
    datasets = {r["dataset"] for r in rows}
    selected = {r["dataset_id"] for r in load("main_dataset") if r["selected24"] == "1"}
    if len(datasets) != 24:
        raise ValueError("Matched K04 requires 24 distinct datasets")
    if datasets != selected:
        raise ValueError("Matched K04 dataset scope differs from the main table")
    cells = {(r["dataset"], int(r["seed"]), r["bank"]): r for r in rows}
    if len(rows) != 144 or set(cells) != set(product(datasets, SEEDS, BANKS)):
        raise ValueError("Duplicated or missing matched K04 cell")
    summary = json.loads((ROOT / "scores_k04_matched_summary.json").read_text(encoding="utf-8"))
    if summary["completed_DDAE"] != 72 or summary["audited_reused_DOCL"] != 72 or summary["failures"]:
        raise ValueError("Matched K04 coverage or failure record differs")
    for metric in ("PR", "ROC", "AP"):
        for row in rows:
            check(float(row[f"DOCL_{metric}"]) - float(row[f"DDAE_{metric}"]), row[f"delta_{metric}"], metric)
        for method in ("DDAE", "DOCL", "delta"):
            key = f"{method}_{metric}"
            means = []
            for seed in SEEDS:
                current = mean(float(row[key]) for row in rows if int(row["seed"]) == seed)
                check(current, summary["full_24_seed_macro_percent"][str(seed)][key], (key, seed))
                means.append(current)
            check(mean(means), summary["macro_mean_percent_or_pp"][key], key)
            check(stdev(means), summary["macro_sample_sd_pp"][key], key)
        key = f"delta_{metric}"
        best = max(SEEDS, key=lambda seed: summary["full_24_seed_macro_percent"][str(seed)][key])
        if best != summary["best_paired_seed_by_metric"][metric]:
            raise ValueError(f"Incorrect best paired seed for {metric}")
        for seed, bank in product(SEEDS, BANKS):
            current = mean(float(row[key]) for row in rows if int(row["seed"]) == seed and row["bank"] == bank)
            check(current, summary["seed_bank_delta_pp"][f"{seed}{bank}"][metric], (metric, seed, bank))


if __name__ == "__main__":
    verify_main()
    verify_auxiliary("ablation", 7)
    verify_auxiliary("mixed", 3)
    verify_k04_matched()
    print("All main, matched K04, earlier ablation, and mixed-training aggregates passed.")
