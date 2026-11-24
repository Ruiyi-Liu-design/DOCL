"""Full 100-epoch synthetic reference checks; no benchmark data or retraining."""
import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from model import core, ablation_adapter
from model.docl import DOCLDenoiser
from model.paper_studies import load_protocol, recipes, train_raw
from model.scoring import reconstruct
from utils.records import read_json, sha256, write_json
from utils.runtime import configure_runtime, environment

STREAM = ('epochs', 'steps', 'rows_per_epoch', 'visits_min', 'visits_max',
          'initial_parameter_hash', 'warmup_parameter_hash', 'warmup_rng', 'order_hash',
          'main_rng_after_training', 'evaluation_noise_replay', 'private_final_hash',
          'final_parameter_hash', 'trace')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cpu', 'cuda', 'both'), default='cpu')
    parser.add_argument('--output', type=Path, default=ROOT/'results/paper_studies_proof.json')
    args = parser.parse_args()
    configure_runtime()
    devices = ['cpu', 'cuda'] if args.device == 'both' else [args.device]
    if 'cuda' in devices and not torch.cuda.is_available():
        parser.error('CUDA proof requested, but CUDA is unavailable')
    protocol = load_protocol()
    all_recipes = recipes(protocol)
    bindings = read_json(ROOT/'notes/paper_studies_source.json')['current_files']
    for path, expected in bindings.items():
        if sha256(ROOT/path) != expected:
            raise ValueError('Source binding differs: ' + path)
    if ablation_adapter.fixed_margin(.25) != protocol['fixed_margin_value']:
        raise ValueError('Fixed margin differs from the published protocol')
    x = np.random.RandomState(881).normal(size=(17, 5)).astype('float32')
    test = np.random.RandomState(882).normal(size=(11, 5)).astype('float32')
    checks = []
    for dev in devices:
        for arm in (*protocol['ablation_arms'], 'l0.001_c0.0625', 'l3_c1'):
            a = train_raw(x, test, 42, 8, dev, all_recipes[arm], reference=False)
            b = train_raw(x, test, 42, 8, dev, all_recipes[arm], reference=True)
            for position in (0, 2):
                if not core.eq_state(a[position].state_dict(), b[position].state_dict()):
                    raise ValueError(f'Model/optimizer mismatch: {dev}, {arm}')
            for field in STREAM:
                if a[3][field] != b[3][field]:
                    raise ValueError(f'Training record mismatch: {dev}, {arm}, {field}')
            for field in ('pair_generator_final_hash', 'sampling_trace'):
                if a[3].get(field) != b[3].get(field):
                    raise ValueError(f'Curriculum record mismatch: {dev}, {arm}, {field}')
            if a[3]['epochs'] != 100 or a[3]['visits_min'] != 100 or a[3]['visits_max'] != 100:
                raise ValueError('Incomplete 100-epoch proof')
            with TemporaryDirectory() as temp:
                checkpoint = Path(temp)/'model.pt'
                torch.save(a[0].state_dict(), checkpoint)
                loaded = DOCLDenoiser(5, [1024,512], 4, activation='lrelu').to(dev)
                loaded.load_state_dict(torch.load(checkpoint, map_location=dev, weights_only=True), strict=True)
                for offset in protocol['scoring_seed_offsets'].values():
                    sa = reconstruct(a[0], a[1], test, 42+offset, dev)
                    sb = reconstruct(b[0], b[1], test, 42+offset, dev)
                    sc = reconstruct(loaded, a[1], test, 42+offset, dev)
                    if not np.array_equal(sa, sb) or not np.array_equal(sa, sc):
                        raise ValueError(f'R49/serialization mismatch: {dev}, {arm}')
                    if a[0].scoring_rng != b[0].scoring_rng or a[0].scoring_rng != loaded.scoring_rng:
                        raise ValueError('Scoring RNG mismatch')
            checks.append(dict(device=dev, arm=arm, epochs=100, hidden_widths=[1024,512],
                               model_optimizer_trace_exact=True, serialized_AB_scores_exact=True))
            print(f'PASS {dev} {arm}: 100 epochs, exact model/optimizer/trace and A/B', flush=True)
            del a, b, loaded
            if dev == 'cuda':
                torch.cuda.empty_cache()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, dict(status='PASS', scope='Synthetic reference and source-migration checks',
                                protocol_sha256=sha256(ROOT/'docl_paper_studies.json'),
                                source_sha256={p:sha256(ROOT/p) for p in bindings},
                                environment={d:environment(torch.device(d)) for d in devices}, checks=checks))
    print(args.output)


if __name__ == '__main__':
    main()
