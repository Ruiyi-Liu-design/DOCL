"""Render the saved 24-dataset heatmaps for native LaTeX subfigures.

Reads existing scores only. No training or rescoring is performed. The Blues
normalization and the text contrast reproduce the approved heatmap colors.
"""
from pathlib import Path
import csv
import hashlib
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
import numpy as np
import pymupdf

ROOT = Path(__file__).resolve().parents[2]
PANEL_WIDTH = 170.0
PANEL_HEIGHT = 78.0
CELL_FONT_SIZE = 7.0
TICK_FONT_SIZE = 6.8


def render():
    data = ROOT / 'results/paper/figures/parameter_heatmap.csv'
    with data.open(encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    names = sorted({r['display_name'] for r in rows}, key=str.casefold)
    lambdas = sorted({float(r['lambda']) for r in rows})
    margins = sorted({float(r['c']) for r in rows}, reverse=True)
    lookup = {(r['display_name'], float(r['lambda']), float(r['c'])): r for r in rows}
    assert len(names) == 24 and len(lambdas) == 8 and len(margins) == 7
    regular = Path('C:/Windows/Fonts/times.ttf')
    bold = Path('C:/Windows/Fonts/timesbd.ttf')
    regular = regular if regular.exists() else Path(findfont('DejaVu Serif'))
    bold = bold if bold.exists() else Path(findfont(FontProperties(family='DejaVu Serif', weight='bold')))
    regular_font = FontProperties(fname=str(regular))
    bold_font = FontProperties(fname=str(bold))
    plt.rcParams.update({'svg.fonttype': 'path', 'svg.hashsalt': 'DOCL-parameter-subfigures',
                         'mathtext.fontset': 'stix', 'savefig.transparent': False})
    width, height = 3 * PANEL_WIDTH, 8 * PANEL_HEIGHT
    fig = plt.figure(figsize=(width/72, height/72), dpi=72)
    annotations = []
    expected_colors = []

    def text(x, y, label, **kwargs):
        return fig.text(x/width, 1-y/height, label, fontproperties=regular_font, **kwargs)

    for index, name in enumerate(names):
        column, row = index % 3, index // 3
        x0, y0 = column * PANEL_WIDTH, row * PANEL_HEIGHT
        left, top, plot_width, plot_height = x0+18, y0+8, 142.0, 52.5
        values = np.array([[float(lookup[name, l, c]['AUC_ROC_percent'])
                            for l in lambdas] for c in margins])
        norm = matplotlib.colors.Normalize(values.min(), values.max())
        expected_colors.append(matplotlib.colormaps['Blues'](norm(values), bytes=True)[:, :, :3])
        ax = fig.add_axes([left/width, 1-(top+plot_height)/height,
                           plot_width/width, plot_height/height])
        image = ax.imshow(values, cmap='Blues', norm=norm, aspect='auto',
                          interpolation='none', origin='upper')
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xticks(np.arange(0.5, 8, 1), minor=True)
        ax.set_yticks(np.arange(0.5, 7, 1), minor=True)
        ax.tick_params(which='minor', length=0)
        ax.grid(which='minor', color='#64717a', linewidth=0.22)
        for spine in ax.spines.values():
            spine.set_linewidth(0.35)
        for j, c in enumerate(margins):
            for i, l in enumerate(lambdas):
                record = lookup[name, l, c]
                label = f'{values[j, i]:.2f}'
                main = record['main_setting'] == 'True'
                annotation = ax.text(i, j, label, ha='center', va='center',
                                     fontsize=CELL_FONT_SIZE,
                                     fontproperties=bold_font if main else regular_font,
                                     color='white' if norm(values[j, i]) > 0.715 else 'black')
                annotation.set_gid(f'cell_{index:02d}_{j}_{i}')
                annotations.append((annotation, ax, j, i, main))
        xlabels = ['.001', '.003', '.01', '.03', '.1', '.3', '1', '3']
        ylabels = ['1', '.75', '.5', '.375', '.25', '.125', '.0625']
        for i, label in enumerate(xlabels):
            text(left+(i+.5)*plot_width/8, top+plot_height+1.75, label,
                 ha='center', va='top', fontsize=TICK_FONT_SIZE)
        for j, label in enumerate(ylabels):
            text(left-1, top+(j+.5)*plot_height/7, label,
                 ha='right', va='center', fontsize=TICK_FONT_SIZE)
        text(left+plot_width/2, y0+73.5, r'$\lambda$',
             ha='center', va='center', fontsize=8)
        if column == 0:
            text(x0+8.0, y0+3.8, r'$c$',
                 ha='center', va='center', fontsize=7.5)
        color_ax = fig.add_axes([(x0+163)/width, 1-(top+plot_height)/height,
                                 2.75/width, plot_height/height])
        colorbar = fig.colorbar(image, cax=color_ax, ticks=[])
        colorbar.outline.set_linewidth(0.35)
        text(x0+169.5, y0+7.0, f'{values.max():.2f}', ha='right', va='bottom',
             fontsize=TICK_FONT_SIZE)
        text(x0+169.5, top+plot_height+1.75, f'{values.min():.2f}',
             ha='right', va='top', fontsize=TICK_FONT_SIZE)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for annotation, ax, j, i, main in annotations:
        box = annotation.get_window_extent(renderer)
        # All five-digit numbers fit their own cells, including bold entries.
        assert box.width <= ax.bbox.width/8 + 0.02, (annotation.get_text(), box.width)
        assert box.height <= ax.bbox.height/7 + 0.05
    assert len(annotations) == 1344 and sum(a[-1] for a in annotations) == 24
    source = ROOT / 'paper/figures/parameter_sensitivity.svg'
    fig.savefig(source, metadata={'Date': None})
    # Keep byte-bound SVG sources identical across Windows and Git checkouts.
    source.write_bytes(source.read_bytes().replace(b'\r\n', b'\n'))
    plt.close(fig)
    with pymupdf.open(source) as vector:
        pdf = vector.convert_to_pdf()
    source.with_suffix('.pdf').write_bytes(pdf)
    with pymupdf.open(stream=pdf, filetype='pdf') as check:
        exported = []
        for item in check[0].get_images():
            if item[2:4] == (8, 7):
                for rect in check[0].get_image_rects(item[0]):
                    exported.append((int(rect.y0/PANEL_HEIGHT),
                                     int(rect.x0/PANEL_WIDTH), item[0]))
        exported.sort()
        assert len(exported) == 24
        for (_, _, xref), expected in zip(exported, expected_colors):
            pixels = pymupdf.Pixmap(check, xref)
            actual = np.frombuffer(pixels.samples, dtype=np.uint8).reshape(7, 8, pixels.n)[:, :, :3]
            assert np.array_equal(actual, expected), 'Export changed a heatmap color grid'
    registry = ROOT / 'paper/figures/sources.json'
    metadata = json.loads(registry.read_text(encoding='utf-8'))
    entry = next(f for f in metadata['figures'] if f['name'] == 'parameter_sensitivity')
    if entry['svg_sha256'] != hashlib.sha256(source.read_bytes()).hexdigest():
        entry['previous_svg_sha256'] = entry['svg_sha256']
    entry.update(svg_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                 page_size_pt=[width, height], generator='paper/tools/render_parameter_sensitivity.py',
                 data_sha256=hashlib.sha256(data.read_bytes()).hexdigest(),
                 layout='24 panels for native LaTeX subfigures; enlarged numbers and ticks; compact colorbars.',
                 source_font_sizes_pt={'values': CELL_FONT_SIZE, 'ticks': TICK_FONT_SIZE, 'lambda': 8})
    registry.write_text(json.dumps(metadata, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print('Rendered 24 panels and 1,344 existing values; 24 bold main-setting cells.')


if __name__ == '__main__':
    render()
