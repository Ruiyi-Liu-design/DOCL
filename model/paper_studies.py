"""Frozen paper ablations and sensitivity grid, sharing the main-table recipe."""
from itertools import product
from pathlib import Path

from model import ablation_adapter, core, pair_sampling
from utils.records import read_json, sha256

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "docl_paper_studies.json"
CONTROLS = ("zero_margin", "fixed_margin", "independent_noise", "gapcurriculum")


def load_protocol():
    from model.training import PARAMETERS

    protocol = read_json(CONFIG)
    frozen = read_json(ROOT / "notes/paper_studies_source.json")
    if sha256(CONFIG) != frozen['current_files']['docl_paper_studies.json']:
        raise ValueError("Paper study configuration differs from the audited recipe")
    shared = dict(PARAMETERS)
    shared.pop('order_weight')
    shared.pop('margin_coefficient')
    shared.pop('warmup_epochs')
    if (protocol['shared'] != shared or protocol['epochs'] != 100
            or protocol['warmup_epochs'] != 20 or protocol['training_seeds'] != [42, 43, 44]
            or protocol['anchor'] != {'lambda': .1, 'c': .25, 'method': 'DOCL'}):
        raise ValueError("Paper studies no longer match the main-table recipe")
    return protocol


def recipes(protocol):
    anchor = protocol['anchor']
    result = {'DDAE': dict(kind='reconstruction', lam=0., c=0.),
              'DOCL': dict(kind='uniform', lam=anchor['lambda'], c=anchor['c'])}
    result.update({arm: dict(kind=arm, lam=anchor['lambda'], c=anchor['c']) for arm in CONTROLS})
    for lam, c in product(protocol['lambda_values'], protocol['c_values']):
        if (lam, c) != (anchor['lambda'], anchor['c']):
            result[f'l{lam:g}_c{c:g}'] = dict(kind='uniform', lam=lam, c=c)
    return result


def study_methods(protocol, study):
    all_recipes = recipes(protocol)
    if study == 'ablation':
        return list(protocol['ablation_arms'])
    if study == 'sensitivity':
        return ['DOCL', *(name for name in all_recipes if name.startswith('l'))]
    if study == 'paper':
        return list(all_recipes)
    raise ValueError(f"Unknown paper study: {study}")


def train_raw(train_data, test_data, seed, batch_size, device, recipe, reference=False):
    """Original final model, scheduler, optimizer and complete training trace."""
    kwargs = dict(hidden=(1024, 512), learning_rate=.002, reference=reference)
    args = (train_data, test_data, seed, batch_size, device, recipe['lam'], recipe['c'])
    if recipe['kind'] == 'gapcurriculum':
        return pair_sampling.train100(*args, method='gapcurriculum', **kwargs)
    if recipe['kind'] in CONTROLS:
        return ablation_adapter.train100(*args, method=recipe['kind'], **kwargs)
    if recipe['kind'] not in ('uniform', 'reconstruction'):
        raise ValueError(f"Unknown recipe kind: {recipe['kind']}")
    return core.train100(*args, beta_recon=.02, beta_aux=.02, **kwargs)


def train(*args, recipe):
    model, scheduler, optimizer, info = train_raw(*args, recipe=recipe)
    model.training_record = info
    model.optimizer_record = optimizer.state_dict()
    return model, scheduler
