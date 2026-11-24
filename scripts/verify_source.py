"""Verify the current implementation and data-schema bindings."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]


def main():
    manifest = json.loads((ROOT/'notes/source_integrity.json').read_text(encoding='utf8'))
    for name, expected in manifest['current_files'].items():
        path = ROOT/name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Source checksum mismatch: {name}')
    print(f"Verified {len(manifest['current_files'])} source/configuration bindings.")


if __name__ == '__main__': main()
