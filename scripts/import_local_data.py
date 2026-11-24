"""Package the current 24 canonical local NPZ inputs as unpartitioned MAT files."""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.io import savemat, loadmat
from utils.data import array_sha256, split_indices
from utils.records import sha256
from vendor.AnoDDAE.src.utils import normalize_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source_dir', type=Path, help='Local canonical NPZ directory; no downloads')
    parser.add_argument('--split-dir', required=True, type=Path, help='Archived seed split NPZ directory')
    args = parser.parse_args()
    schemas = ROOT / 'data/schemas'
    with (schemas/'datasets.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    with (schemas/'input_audit.csv').open(encoding='utf-8-sig', newline='') as f:
        audits = {(r['dataset'], int(r['seed'])): r for r in csv.DictReader(f)}
    records = []
    for row in rows:
        name = row['dataset_id']; source = args.source_dir / f'{name}.npz'
        expected = audits[name, 42]['canonical_npz_sha256']
        if sha256(source) != expected: raise ValueError(f'Canonical input mismatch: {name}')
        with np.load(source, allow_pickle=False) as z:
            x, y = z['X'], z['y'].reshape(-1).astype(np.int64)
        if x.shape != (int(row['rows']), int(row['features'])): raise ValueError(name)
        order = 'F' if x.flags.f_contiguous and not x.flags.c_contiguous else 'C'
        normalized = np.ascontiguousarray(normalize_data(x), dtype=np.float32)
        source_ids = np.arange(len(y), dtype=np.int64)
        splits = {}
        for seed in (42, 43, 44):
            path = args.split_dir / f'{name}_{seed}.npz'
            if sha256(path) != audits[name, seed]['archived_split_npz_sha256']:
                raise ValueError(f'Archived split hash mismatch: {path}')
            train, test = split_indices(y, seed)
            with np.load(path, allow_pickle=False) as z:
                if not (np.array_equal(train, z['train_indices']) and np.array_equal(test, z['test_indices'])
                        and np.array_equal(y[test], z['test_labels'])): raise ValueError(f'Split mismatch: {name}/{seed}')
            splits[str(seed)] = dict(train_indices_sha256=array_sha256(train), test_indices_sha256=array_sha256(test),
                                     labels_sha256=array_sha256(y[test]), archived_npz_sha256=sha256(path))
        destination = ROOT / 'data' / f'{name}.mat'
        if destination.exists(): raise FileExistsError(f'Preserve existing data: {destination}')
        savemat(destination, dict(X=x, y=y[:, None], source_row_id=source_ids[:, None]), do_compression=True)
        # A stable MAT header makes re-packaging identical rather than timestamp-dependent.
        content = destination.read_bytes()
        header = b'MATLAB 5.0 MAT-file, DOCL current24 canonical inputs, original row order'
        destination.write_bytes(header.ljust(116, b' ') + content[116:])
        check = loadmat(destination)
        reloaded = np.asarray(check['X'], order=order)
        if not np.array_equal(x, reloaded) or not np.array_equal(y, check['y'].ravel()): raise ValueError(name)
        if not np.array_equal(normalized, np.ascontiguousarray(normalize_data(reloaded), dtype=np.float32)):
            raise ValueError(f'MAT round-trip preprocessing mismatch: {name}')
        records.append(dict(id=name, file=destination.name, sha256=sha256(destination),
            rows=len(y), features=x.shape[1], normal_rows=int((y==0).sum()), anomaly_rows=int((y==1).sum()),
            x_dtype=str(x.dtype), x_order=order, raw_x_sha256=array_sha256(x), y_sha256=array_sha256(y),
            source_row_id_sha256=array_sha256(source_ids), normalized_x_sha256=array_sha256(normalized),
            canonical_npz_sha256=expected, source_collection=row['source_collection'],
            upstream_url=row['upstream_url'], label_definition=row['label_rule_or_provenance_limit'], splits=splits))
    manifest = dict(format='MAT: X features, y binary (0 normal/1 anomaly), source_row_id zero-based',
                    dataset_count=len(records), datasets=records)
    (schemas/'datasets.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    print(f'Packaged {len(records)} current datasets; checked {len(records)*3} archived splits.')


if __name__ == '__main__': main()
