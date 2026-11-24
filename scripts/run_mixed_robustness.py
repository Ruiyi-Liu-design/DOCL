"""Fixed current24 transductive comparison; no labels enter model fitting."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import importlib.util
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from baselines import ddae_c
from model import core, training, scoring
from utils.data import catalog, load_dataset, array_sha256
from utils.records import (read_json, write_json, bind_json, sha256, metrics_for,
                           experiment_lock, method_output, verify_method)
from utils.runtime import configure_runtime, environment
from vendor.AnoDDAE.src.utils import get_batch_size

METHODS = ('DOCL', 'DDAE-C')
SEEDS = (42, 43, 44)
BANKS = {'A': 2000000, 'B': 12000000}


def now():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def observe_ddae_c(sink=None):
    """Record rows and optimizer state without changing draws or updates."""
    loader, adam = ddae_c.DataLoader, torch.optim.Adam
    record = {'epochs': 0, 'steps': 0, 'trace': []}
    class ObservedLoader(loader):
        def __iter__(self):
            n = len(self.dataset)
            visits = np.zeros(n, dtype=np.int64)
            for batch in super().__iter__():
                visits[batch[1].numpy()] += 1
                record['steps'] += 1
                yield batch
            assert np.all(visits == 1), 'Missing or duplicated training rows'
            record['epochs'] += 1
            record['rows_per_epoch'] = n
            row = {'epoch': record['epochs'], 'rows': n}
            record['trace'].append(row)
            if sink:
                sink(row)
    class ObservedAdam(adam):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            record['optimizer'] = self
    ddae_c.DataLoader, torch.optim.Adam = ObservedLoader, ObservedAdam
    try:
        yield record
    finally:
        ddae_c.DataLoader, torch.optim.Adam = loader, adam


def fit(method, x, seed, batch, device, sink=None):
    if method == 'DOCL':
        core._EPOCH_SINK = sink
        try:
            net, scheduler = training.train(x, x, seed, batch, device)
        finally:
            core._EPOCH_SINK = None
        info, optimizer = net.training_record, net.optimizer_record
        score_fn = scoring.reconstruct
    else:
        with observe_ddae_c(sink) as info:
            net, scheduler = ddae_c.train_ddae_c(x, x, seed, batch, device)
        optimizer = info.pop('optimizer').state_dict()
        info['visits_min'] = info['visits_max'] = info['epochs']
        score_fn = ddae_c.score_ddae_c
    assert info['epochs'] == info['visits_min'] == info['visits_max'] == 100
    assert info['steps'] == math.ceil(len(x) / batch) * 100
    assert {int(s['step']) for s in optimizer['state'].values()} == {info['steps']}
    net.eval()
    scores = {b: score_fn(net, scheduler, x, seed + off, device) for b, off in BANKS.items()}
    return net, scheduler, optimizer, info, scores


def same(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a.cpu(), b.cpu())
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            same(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            same(x, y)
    else:
        assert a == b


def preflight(output, protocol_sha):
    path = ROOT / 'tests/mixed_reference.py'
    spec = importlib.util.spec_from_file_location('mixed_reference', path)
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    x = np.random.RandomState(9126).normal(size=(19, 7)).astype(np.float32)
    x[-5:] += 4
    checks = []
    for dev in ('cpu', 'cuda'):
        device = torch.device(dev)
        for method in METHODS:
            net, sch, opt, info, scores = fit(method, x, 42, 8, device)
            oracle, reference_sch, reference_opt = ref.train100(
                method, x, 42, 8, device, lambda _: None,
                .002 if method == 'DOCL' else .001, .02, .1, .25)
            same(net.state_dict(), oracle.state_dict())
            same(opt, reference_opt.state_dict())
            saved = output / f'preflight_{dev}_{method}.pt'
            torch.save(net.state_dict(), saved)
            same(torch.load(saved, map_location=device, weights_only=True), oracle.state_dict())
            for bank, offset in BANKS.items():
                expected = ref.score(oracle, reference_sch, x, 42 + offset, device)
                assert np.array_equal(scores[bank], expected), (dev, method, bank)
                metrics_for(np.r_[np.zeros(14, dtype=int), np.ones(5, dtype=int)], scores[bank])
            checks.append(dict(device=dev, method=method, epochs=100,
                               rows_per_epoch=19, optimizer_steps=300,
                               model_optimizer_scores_bitwise_equal=True,
                               serialization_pass=True))
            print('PREFLIGHT PASS', dev, method, flush=True)
    result = dict(status='PASS', protocol_sha256=protocol_sha,
                  reference_sha256=sha256(path), checks=checks, utc=now())
    write_json(output / 'proof.json', result)
    torch.cuda.empty_cache()


def run(output):
    configure_runtime()
    device = torch.device('cuda')
    assert torch.cuda.is_available()
    entries = catalog(ROOT / 'data')
    assert len(entries) == 24
    code = [Path(__file__), ROOT / 'tests/mixed_reference.py', ROOT / 'docl_fixed_params.json']
    code += [p for folder in ('model', 'baselines', 'utils', 'vendor')
             for p in (ROOT / folder).rglob('*.py')]
    protocol = dict(setting='transductive_unsupervised_full_X',
        fit_and_score='Identical full unlabeled X, original row order; labels used only for metrics',
        datasets=list(entries), seeds=list(SEEDS), banks=BANKS, epochs=100,
        methods=list(METHODS), docl=training.PARAMETERS, ddae_c=ddae_c.PARAMETERS,
        ddae_c_shared=dict(hidden=[512,512], beta_min=.0001, beta_max=.02, T=50, warmup=0),
        scoring='R49', evaluation10='Replay on all full-X rows',
        input_manifest_sha256=sha256(ROOT / 'data/schemas/datasets.json'),
        inputs={n: dict(mat_sha256=e['sha256'], normalized_x_sha256=e['normalized_x_sha256'],
                       rows=e['rows'], features=e['features']) for n,e in entries.items()},
        code_sha256={p.relative_to(ROOT).as_posix(): sha256(p) for p in code},
        failure_policy='Preserve failures and interruptions; no automatic retries',
        total_model_cases=144, total_score_banks=288)
    output.mkdir(parents=True, exist_ok=True)
    with experiment_lock(output):
        bind_json(output / 'protocol.json', protocol)
        bind_json(output / 'environment.json', environment(device))
        digest = sha256(output / 'protocol.json')
        def status(state, **extra):
            write_json(output / 'status.json', dict(state=state, utc=now(), **extra))
        if not (output / 'proof.json').exists():
            status('CPU_CUDA_REFERENCE_PROOF')
            preflight(output, digest)
        assert read_json(output / 'proof.json')['protocol_sha256'] == digest
        finished, failures = 0, []
        for name, entry in sorted(entries.items(), key=lambda kv: kv[1]['rows']):
            x, y, source_ids, preprocessing = load_dataset(ROOT / 'data', entry)
            assert len(x) == len(y) == len(source_ids)
            batch = get_batch_size(len(x))
            for seed in SEEDS:
                folder = output / name / f'seed{seed}'
                folder.mkdir(parents=True, exist_ok=True)
                split = dict(dataset=name, seed=seed, index_base=0, setting=protocol['setting'],
                    batch_size=batch, train_indices=list(range(len(x))), test_indices=list(range(len(x))),
                    train_source_row_ids=source_ids.tolist(), test_source_row_ids=source_ids.tolist(),
                    test_labels=y.tolist(), preprocessing=preprocessing)
                bind_json(folder / 'split.json', split)
                for method in METHODS:
                    dest = folder / method
                    if dest.exists():
                        verify_method(dest, folder / 'split.json')
                        finished += 1
                        continue
                    if dest.with_name('.'+method+'.inprogress').exists():
                        failures.append(dict(dataset=name, seed=seed, method=method, reason='preserved_attempt'))
                        continue
                    # Share the device with other authorized work without starting a second worker.
                    while torch.cuda.mem_get_info()[0] < 3 * 1024**3:
                        status('WAITING_FOR_GPU_MEMORY', completed=finished, failures=len(failures),
                               dataset=name, seed=seed, method=method)
                        time.sleep(10)
                    status('TRAINING', completed=finished, failures=len(failures), dataset=name, seed=seed, method=method)
                    start = time.perf_counter()
                    def sink(row):
                        if row['epoch'] in (1,20,50,80,100):
                            write_json(output / 'latest_epoch.json', dict(dataset=name, seed=seed, method=method, utc=now(), **row))
                    try:
                        with method_output(dest) as work:
                            net, sch, opt, info, scores = fit(method, x, seed, batch, device, sink)
                            torch.save(dict(model=net.state_dict(), optimizer=opt, training=info), work / 'model.pt')
                            np.savez_compressed(work / 'scores.npz', labels=y, test_indices=np.arange(len(x)),
                                                scores_A=scores['A'], scores_B=scores['B'])
                            write_json(work / 'timing.json', dict(total_seconds=time.perf_counter()-start))
                            write_json(work / 'training.json', info)
                            write_json(work / 'metrics.json', dict(method=method, dataset=name, seed=seed,
                                protocol_sha256=digest, split_sha256=sha256(folder / 'split.json'),
                                score_seeds={b:seed+v for b,v in BANKS.items()}, computed_banks=['A','B'],
                                metrics={b: metrics_for(y,s) for b,s in scores.items()},
                                artifacts={f:sha256(work/f) for f in ('model.pt','scores.npz','timing.json')}))
                        finished += 1
                        print('COMPLETE', finished, '/144', method, name, seed, flush=True)
                        del net, sch, opt, info, scores
                    except (FloatingPointError, torch.cuda.OutOfMemoryError) as exc:
                        failures.append(dict(dataset=name, seed=seed, method=method, error=str(exc)))
                        print('PRESERVED FAILURE', failures[-1], flush=True)
                    torch.cuda.empty_cache()
        write_json(output / 'failures.json', failures)
        status('TRAINING_COMPLETE_AUDIT_PENDING', completed=finished, failures=len(failures))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.output.resolve())
