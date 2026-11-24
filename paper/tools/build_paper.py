"""Build the stable IJAR manuscript from its LaTeX and vector SVG sources."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess

import pymupdf

ROOT = Path(__file__).resolve().parents[1]


def render_figures():
    folder = ROOT / 'figures'
    manifest = json.loads((folder / 'sources.json').read_text(encoding='utf-8'))
    for item in manifest['figures']:
        source = folder / (item['name'] + '.svg')
        if sha256(source.read_bytes()).hexdigest() != item['svg_sha256']:
            raise ValueError(f'SVG source hash changed: {source.name}')
        with pymupdf.open(source) as vector:
            pdf = vector.convert_to_pdf()
        with pymupdf.open(stream=pdf, filetype='pdf') as check:
            if len(check) != 1:
                raise ValueError(f'Expected one figure page: {source.name}')
            actual = (check[0].rect.width, check[0].rect.height)
            if any(abs(a - b) > 0.02 for a, b in zip(actual, item['page_size_pt'])):
                raise ValueError(f'Figure dimensions changed: {source.name}')
        source.with_suffix('.pdf').write_bytes(pdf)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT)
    parser.add_argument('--tectonic', default='tectonic')
    parser.add_argument('--figures-only', action='store_true')
    args = parser.parse_args()
    executable = None if args.figures_only else shutil.which(args.tectonic)
    if not args.figures_only and executable is None:
        parser.error('Install Tectonic on PATH or pass --tectonic /path/to/tectonic.')
    render_figures()
    if args.figures_only:
        print('Four figure PDFs generated from the checked SVG sources.')
        return
    destination = args.output_dir.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [executable, '--keep-logs', '--synctex', '--outdir', str(destination), 'IJAR.tex'],
        cwd=ROOT, check=True,
    )
    print(destination / 'IJAR.pdf')


if __name__ == '__main__':
    main()
