import argparse
import os
import re
from contextlib import nullcontext
from importlib import import_module
from pathlib import Path

import numpy as np
import torch

from baselines.ddae import PARAMETERS as DDAE_PARAMETERS
from baselines.ddae import train_ddae
from model.scoring import reconstruct
from model.training import train
from model.training import PARAMETERS as DOCL_PARAMETERS
from utils.data import catalog, load_dataset, split_record
from utils.records import (
    bind_json, experiment_lock, method_output, metrics_for, read_json,
    score_seeds, sha256, verify_method, write_json,
)
from utils.runtime import configure_runtime, elapsed_seconds, environment, native_torch_context, resolve_device

ROOT = Path(__file__).resolve().parent
PAIRED_METHODS = ("DDAE", "DOCL")
TABLE_METHODS = ("DOCL", "AE", "VAE", "DeepSVDD", "DRL", "DIF", "DAE", "DDPM", "DDAE-C")
AVAILABLE_METHODS = (*TABLE_METHODS, "DDAE")
ADAPTERS = {
    "AE": "ae",
    "VAE": "vae",
    "DeepSVDD": "deepsvdd",
    "DRL": "drl",
    "DIF": "dif",
    "DAE": "dae",
    "DDPM": "ddpm",
    "DDAE-C": "ddae_c",
}
PYOD_METHODS = {"VAE", "DeepSVDD"}
CPU_METHODS = PYOD_METHODS
SINGLE_SCORE_METHODS = {"AE", "DeepSVDD", "DRL", "DIF", "DAE"}
NATIVE_SCORE_OFFSETS = {
    "DDPM": {"A": 3000000, "B": 13000000},
    "DIF": {"A": 3000000, "B": 3000000},
    "VAE": {"A": 3000000, "B": 13000000},
    "DeepSVDD": {"A": 3000000, "B": 3000000},
}


def fit_and_score(method, adapter, train_x, test_x, split, device, config, banks, workspace):
    seed, batch_size = split["seed"], split["batch_size"]
    scorer = reconstruct
    training_args = (train_x, test_x, seed, batch_size, device)
    timing = {}
    with elapsed_seconds(device, timing, "train_seconds"):
        if config.get('paper_study'):
            from model.paper_studies import train as train_study
            model, scheduler = train_study(*training_args, recipe=config['method_recipes'][method])
        elif method == "DDAE":
            model, scheduler = train_ddae(*training_args)
        elif method == "DOCL":
            model, scheduler = train(*training_args, **config["docl"])
        elif method == "AE":
            model, scheduler = adapter.train_ae(*training_args)
            scorer = adapter.score_ae
        elif method == "DDAE-C":
            model, scheduler = adapter.train_ddae_c(*training_args)
            scorer = adapter.score_ddae_c
        else:
            model, scheduler = adapter.train(*training_args)
            scorer = adapter.score

    scores = {}
    for bank, noise_seed in banks.items():
        with elapsed_seconds(device, timing, f"score_{bank}_seconds"):
            scores[bank] = scorer(model, scheduler, test_x, noise_seed, device)
    if config.get('paper_study') or method in (*PAIRED_METHODS, "AE", "DDAE-C"):
        checkpoint = {"model": model.state_dict()}
        if config.get('paper_study') or method in PAIRED_METHODS:
            checkpoint.update(training=model.training_record, optimizer=model.optimizer_record,
                              scoring_rng=model.scoring_rng)
    else:
        checkpoint = adapter.checkpoint(model, scheduler)
    return checkpoint, scores, timing


def run_method(path, split_path, method, adapter, train_x, test_x, split, device, config, pyod_python):
    banks = score_seeds(config, split["seed"], method)
    computed_banks = ["A"] if method in config["single_score_methods"] else list(banks)
    if path.exists():
        record = verify_method(path, split_path)
        if (record["method"] != method or record["score_seeds"] != banks
                or record["computed_banks"] != computed_banks):
            raise ValueError(f"Completed run does not match the requested method or banks: {path}")
        print(f"Verified {path.relative_to(ROOT)}", flush=True)
        return

    if method in CPU_METHODS:
        device = torch.device("cpu")
    requested_banks = {bank: banks[bank] for bank in computed_banks}
    with method_output(path) as output:
        if method in PYOD_METHODS:
            checkpoint, scores, timing = adapter.run(
                train_x, test_x, split["seed"], requested_banks,
                python=pyod_python, workspace=output,
            )
        else:
            flags = native_torch_context() if method in {"DIF", "DDPM"} else nullcontext()
            with flags:
                checkpoint, scores, timing = fit_and_score(
                    method, adapter, train_x, test_x, split, device, config, requested_banks, output
                )

        if set(scores) != set(computed_banks):
            raise ValueError(f"{method} returned unexpected scoring banks")
        if computed_banks == ["A"]:
            scores["B"] = scores["A"]
            timing["score_B_seconds"] = 0.0
        labels = np.asarray(split["test_labels"], dtype=np.int64)
        torch.save(checkpoint, output / "model.pt")
        np.savez_compressed(
            output / "scores.npz",
            labels=labels,
            test_indices=np.asarray(split["test_indices"], dtype=np.int64),
            **{f"scores_{bank}": score for bank, score in scores.items()},
        )
        write_json(output / "timing.json", timing)
        write_json(output / "metrics.json", {
            "method": method,
            "device": str(device),
            "split_sha256": sha256(split_path),
            "score_seeds": banks,
            "computed_banks": computed_banks,
            "metrics": {bank: metrics_for(labels, score) for bank, score in scores.items()},
            "artifacts": {
                name: sha256(output / name) for name in ("model.pt", "scores.npz", "timing.json")
            },
        })
    print(f"Saved {path.relative_to(ROOT)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Run the fixed DOCL main-table benchmark")
    parser.add_argument("--name", help="Output experiment name; defaults to the selected study")
    parser.add_argument("--study", choices=('main', 'ablation', 'sensitivity', 'paper'), default='main',
                        help="paper runs all six ablation arms and the 56-point grid, sharing DOCL once")
    parser.add_argument("--arm", action="append", help="Select a paper-study arm; repeat for several arms")
    parser.add_argument("--dataset", action="append", help="Dataset ID. Repeat to select multiple IDs.")
    parser.add_argument("--seed", action="append", type=int, choices=(42, 43, 44))
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--extra-method", action="append", choices=ADAPTERS,
                           help="Add a method to the default DDAE / DOCL pair")
    selection.add_argument("--method", action="append", choices=AVAILABLE_METHODS,
                           help="Run only the named methods. Repeat to select multiple methods.")
    selection.add_argument("--all-methods", action="store_true", help="Run the nine current main-table methods")
    parser.add_argument("--pyod-python", default=os.environ.get("DOCL_PYOD_PYTHON"),
                        help="Python executable from the pinned PyOD environment")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--list", action="store_true", help="List dataset IDs")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--run", action="store_true", help="Execute the benchmark. The default prints the plan.")
    action.add_argument("--verify", action="store_true", help="Check input hashes, scaling and split indices")
    parser.add_argument("--resume", action="store_true", help="Verify saved artifacts and finish a matching experiment")
    args = parser.parse_args()
    args.name = args.name or {'main':'main_table', 'paper':'paper_studies'}.get(args.study, 'paper_' + args.study)
    paper_protocol = None
    if args.study != 'main':
        from model.paper_studies import load_protocol, recipes, study_methods
        if args.method or args.extra_method or args.all_methods:
            parser.error("Use --arm to select methods within a paper study")
        paper_protocol = load_protocol()
    elif args.arm:
        parser.error("--arm requires --study ablation, sensitivity or paper")

    fixed = read_json(ROOT / "docl_fixed_params.json")
    if (fixed["epochs"], fixed["docl"]["warmup_epochs"]) != (100, 20):
        parser.error("The fixed protocol requires 100 total epochs and 20 DOCL warm-up epochs")
    if fixed['docl'] != DOCL_PARAMETERS:
        parser.error('Fixed configuration differs from the current model/training.py recipe')
    if args.resume and not args.run:
        parser.error("--resume requires --run")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.name):
        parser.error("--name must be a single directory name using letters, numbers, hyphens or underscores")
    data_dir = ROOT / "data"
    entries = catalog(data_dir)
    if paper_protocol and set(paper_protocol['datasets']) != set(entries):
        parser.error("The dataset catalog differs from the frozen paper cohort")
    if args.list:
        print(*entries, sep="\n")
        return
    datasets = list(dict.fromkeys(args.dataset or entries))
    if unknown := set(datasets) - entries.keys():
        parser.error(f"Unknown dataset IDs: {', '.join(sorted(unknown))}")
    seeds = list(dict.fromkeys(args.seed or fixed["training_seeds"]))
    if args.verify:
        configure_runtime()
        for dataset in datasets:
            _, y, source_ids, preprocessing = load_dataset(data_dir, entries[dataset])
            for seed in seeds:
                split_record(entries[dataset], y, source_ids, seed, preprocessing)
            print(f"Verified {dataset} ({len(seeds)} splits)", flush=True)
        return

    if paper_protocol:
        methods = list(dict.fromkeys(args.arm or study_methods(paper_protocol, args.study)))
        unknown = set(methods) - set(study_methods(paper_protocol, args.study))
        if unknown:
            parser.error(f"Unknown arms for {args.study}: {', '.join(sorted(unknown))}")
    elif args.all_methods:
        methods = list(TABLE_METHODS)
    else:
        methods = list(dict.fromkeys(args.method or [*PAIRED_METHODS, *(args.extra_method or [])]))
    print(f"{args.name}: {len(datasets)} datasets x {len(seeds)} seeds x {len(methods)} methods")
    print("Methods:", ", ".join(methods))
    if paper_protocol:
        print("Paper settings: 100 epochs (20 warmup), seeds 42/43/44, R49 A/B; grid anchor = DOCL")
    if not args.run:
        print("Plan only. Pass --run to train and score.")
        return

    configure_runtime()
    device = resolve_device("cpu" if CPU_METHODS.issuperset(methods) else args.device)
    runtime = environment(device)
    pyod_python = None
    if PYOD_METHODS.intersection(methods):
        from baselines.pyod_runtime import resolve_python, runtime_info

        pyod_python = resolve_python(args.pyod_python)
        runtime["pyod"] = runtime_info(pyod_python)
    adapters = {
        method: import_module(f"baselines.{ADAPTERS[method]}")
        for method in methods if method in ADAPTERS and not paper_protocol
    }
    config = {
        "experiment": args.name,
        "datasets": datasets,
        "input_sha256": {name: entries[name]["sha256"] for name in datasets},
        "training_seeds": seeds,
        "scoring_seed_offsets": fixed["scoring_seed_offsets"],
        "method_scoring_seed_offsets": {
            method: NATIVE_SCORE_OFFSETS[method] for method in methods if method in NATIVE_SCORE_OFFSETS
        },
        "single_score_methods": [method for method in methods if method in SINGLE_SCORE_METHODS],
        "epochs": fixed["epochs"],
        "methods": methods,
        "ddae": DDAE_PARAMETERS,
        "docl": fixed["docl"],
        "extra_method_parameters": {method: adapter.PARAMETERS for method, adapter in adapters.items()},
        "code_sha256": {
            path.relative_to(ROOT).as_posix(): sha256(path)
            for path in sorted([
                ROOT / "run_unified_benchmark.py",
                *([ROOT / 'docl_paper_studies.json'] if paper_protocol else []),
                *(path for folder in ("model", "baselines", "utils", "vendor")
                  for path in (ROOT / folder).rglob("*") if path.suffix in {".py", ".json", ".txt"}),
            ])
        },
    }
    if paper_protocol:
        config.update(paper_study=args.study, paper_protocol=paper_protocol,
                      method_recipes={m: recipes(paper_protocol)[m] for m in methods})
    output = ROOT / "results" / args.name
    output.mkdir(parents=True, exist_ok=args.resume)
    with experiment_lock(output):
        bind_json(output / "config.json", config)
        bind_json(output / "environment.json", runtime)
        failures = []
        for dataset in datasets:
            x, y, source_ids, preprocessing = load_dataset(data_dir, entries[dataset])
            for seed in seeds:
                split = split_record(entries[dataset], y, source_ids, seed, preprocessing)
                seed_dir = output / dataset / f"seed{seed}"
                seed_dir.mkdir(parents=True, exist_ok=True)
                split_path = seed_dir / "split.json"
                bind_json(split_path, split)
                train_x, test_x = x[split["train_indices"]], x[split["test_indices"]]
                for method in methods:
                    print(f'Running {dataset} / seed{seed} / {method}', flush=True)
                    try:
                        run_method(
                            seed_dir / method, split_path, method, adapters.get(method),
                            train_x, test_x, split, device, config, pyod_python,
                        )
                    except Exception as error:
                        failures.append(dict(dataset=dataset, seed=seed, method=method,
                                             error_type=type(error).__name__, error=str(error)))
                        write_json(output / 'failures.json', failures)
                        print(f'Preserved failure: {dataset}/{seed}/{method}: {error}', flush=True)
        write_json(output / 'status.json', dict(
            status='FINISHED_WITH_PRESERVED_FAILURES' if failures else 'FINISHED_REQUIRES_METRIC_AUDIT',
            requested=len(datasets)*len(seeds)*len(methods), failures=len(failures)))
    if failures:
        raise SystemExit('Queue finished with preserved failures; see failures.json and run analyze_results.py.')


if __name__ == "__main__":
    main()
