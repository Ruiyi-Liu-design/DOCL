"""Render the v8 Figure 4 parameter sensitivity grid from the bundled records."""

import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import mean
import csv
import json

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d import proj3d
from matplotlib.ticker import MaxNLocator
import numpy as np

TABLES = Path(__file__).resolve().parents[1] / 'tables'
STEM = 'DOCL_new24_parameter_sensitivity_20261109_v8'
MAIN = (.10, .25)
ELEVATION = 35
LAMBDA = (.05, .075, .10, .125)
MARGIN = (.125, .25, .375)
CONDITIONS = set(product((42, 43, 44), 'AB'))
METRICS = ('ROC', 'PR', 'AP')

def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))

def hash_file(path):
    return sha256(path.read_bytes()).hexdigest()

def assemble_grid(csv_path):
    protocol = json.loads((TABLES/'main_table_evidence.json').read_text('utf-8'))
    names = protocol['display_names']
    datasets = sorted(names, key=lambda d: names[d].casefold())
    index = defaultdict(dict)
    for row in read_rows(csv_path):
        key = (row['dataset'], float(row['lambda']), float(row['c']))
        condition = int(row['seed']), row['bank']
        assert condition not in index[key]
        index[key][condition] = {m: float(row[m]) for m in METRICS}
    assert set(index) == set(product(datasets, LAMBDA, MARGIN))
    assert all(set(cells) == CONDITIONS for cells in index.values())
    assert all(0 <= value <= 100 for cells in index.values()
               for values in cells.values() for value in values.values())
    original_anchor = {
        (r['dataset'], int(r['seed']), r['bank']): {m: float(r[m]) for m in METRICS}
        for r in read_rows(TABLES/'ablation/seed_bank.csv') if r['arm'] == 'uniform'
    }
    assert len(original_anchor) == 144
    for d in datasets:
        for s, b in CONDITIONS:
            assert all(abs(index[d, .1, .25][s,b][m] - original_anchor[d,s,b][m]) < 1e-8
                       for m in METRICS)
    results = {key:{m:mean(v[m] for v in cells.values()) for m in METRICS}
               for key, cells in index.items()}
    per_dataset = {
        (row['dataset'], float(row['lambda']), float(row['c'])):
        {m: float(row[m]) for m in METRICS}
        for row in read_rows(csv_path.with_name('per_dataset.csv'))
    }
    assert set(per_dataset) == set(results)
    assert all(abs(result[m]-per_dataset[key][m]) < 1e-10
               for key, result in results.items() for m in METRICS)
    return datasets, names, results

def local_ticks(heights):
    lo, hi = float(min(heights)), float(max(heights))
    center = (lo + hi) / 2
    window = max(1., (hi - lo) * 1.28)
    low, high = center - window / 2, center + window / 2
    if high > 100:
        low -= high - 100
        high = 100
    if low < 0:
        high -= low
        low = 0
    locator = MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10], min_n_ticks=3)
    ticks = locator.tick_values(low, high)
    ticks = ticks[(ticks >= 0) & (ticks <= 100)]
    assert 0 < ticks.min() <= lo <= hi <= ticks.max()
    return ticks

def plot_grid(datasets, names, results, target):
    palette = mpl.colormaps['viridis'](np.linspace(0, 1, 4))
    colors = [mpl.colors.to_hex(color) for color in palette]
    assert colors == ['#440154', '#31688e', '#35b779', '#fde725']
    grid_x, grid_y = np.meshgrid(np.arange(4), np.arange(3), indexing='ij')
    grid_x, grid_y = grid_x.ravel(), grid_y.ravel()
    panels = []
    markers = []
    main_index = list(product(LAMBDA, MARGIN)).index(MAIN)
    style = {'font.family':'Times New Roman', 'font.size':8, 'mathtext.fontset':'stix',
             'axes.linewidth':.65, 'savefig.facecolor':'white', 'pdf.fonttype':42}
    with mpl.rc_context(style):
        figure = plt.figure(figsize=(190/25.4, 250/25.4))
        figure.subplots_adjust(left=.012, right=.985, top=.963, bottom=.048, wspace=.10, hspace=.34)
        figure.text(.060, .980, 'AUC-ROC (%)', fontsize=9.0, va='center')
        figure.text(.948, .980, 'Spread across 12 settings', fontsize=8.5,
                    color='#404040', ha='right', va='center')
        key = Line2D([], [], marker='o', markersize=4.0, markerfacecolor='white',
                     markeredgecolor='#151515', markeredgewidth=.65, linestyle='none')
        figure.legend([key], [r'Main configuration ($\lambda=0.10$, $c=0.25$)'],
                      loc='upper center', bbox_to_anchor=(.5, .992), frameon=False,
                      fontsize=9.2, handlelength=1.0, handletextpad=.5, borderaxespad=0)
        for idx, dataset in enumerate(datasets):
            axis = figure.add_subplot(6, 4, idx+1, projection='3d')
            values = np.array([results[dataset, lam, c]['ROC'] for lam, c in product(LAMBDA, MARGIN)])
            ticks = local_ticks(values)
            base = ticks.min()
            axis.bar3d(grid_x, grid_y, np.full(12, base), .62, .62, values-base,
                       color=np.repeat(palette, 3, axis=0), edgecolor='#222222', linewidth=.22, shade=True)
            axis.set_xticks(np.arange(4)+.31, ['.05', '.075', '.10', '.125'])
            axis.set_yticks(np.arange(3)+.31, ['.125', '.25', '.375'])
            axis.set_zlim(ticks.min(), ticks.max())
            axis.set_zticks(ticks)
            axis.tick_params(axis='both', labelsize=6.7, pad=-3, length=1)
            axis.tick_params(axis='z', labelsize=6.8, pad=-1, length=1)
            axis.set_xlabel(r'$\lambda$', fontsize=8, labelpad=-8)
            axis.set_ylabel(r'$c$', fontsize=8, labelpad=-8)
            axis.view_init(elev=ELEVATION, azim=-65)
            for dim in (axis.xaxis, axis.yaxis, axis.zaxis):
                dim.pane.fill = False
                dim.pane.set_edgecolor('#bbbbbb')
                dim._axinfo['grid']['linewidth'] = .35
                dim._axinfo['grid']['color'] = (.7, .7, .7, 1)
            spread = float(values.max() - values.min())
            axis.text2D(.5, -.125, f'({chr(97+idx)}) {names[dataset]}', transform=axis.transAxes,
                        ha='center', va='top', fontsize=8.5)
            axis.text2D(.5, -.24, f'Spread {spread:.2f} pp', transform=axis.transAxes,
                        ha='center', va='top', fontsize=7.6, color='#404040')
            markers.append((axis, float(grid_x[main_index])+.11, float(grid_y[main_index])+.14,
                            float(values[main_index])))
            panels.append({'dataset':dataset, 'name':names[dataset], 'ROC_percent':values.tolist(),
                           'z_ticks':ticks.tolist(), 'spread_pp':spread,
                           'main_configuration_ROC_percent':float(values[main_index])})
        # Project an exposed point on each bar top to the page so the outline is legible at paper scale.
        # Verify the marker lands on an exposed green top rather than an occluding bar.
        figure.set_dpi(280)
        figure.canvas.draw()
        raster = np.asarray(figure.canvas.buffer_rgba())
        marked = []
        for panel, (axis, x, y, z) in zip(panels, markers, strict=True):
            x2, y2, _ = proj3d.proj_transform(x, y, z, axis.get_proj())
            px, py = axis.transData.transform((x2, y2))
            row, col = raster.shape[0] - 1 - round(py), round(px)
            patch = raster[row-2:row+3, col-2:col+3, :3].astype(float)
            r, g, b = np.moveaxis(patch, -1, 0)
            is_green = (g > r * 1.5) & (g > b * 1.25)
            if not np.all(is_green):
                raise ValueError(f'Default bar top obscured in {panel["name"]}: {patch[2, 2]}')
            marked.append(figure.transFigure.inverted().transform((px, py)))
        for x, y in marked:
            figure.add_artist(Line2D([x], [y], transform=figure.transFigure, zorder=10,
                                     marker='o', markersize=3.4, markerfacecolor='white',
                                     markeredgecolor='#151515', markeredgewidth=.65, linestyle='none'))
        figure.savefig(target.with_suffix('.png'), dpi=600)
        figure.savefig(target.with_suffix('.pdf'))
        plt.close(figure)
    return panels, colors

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    output = parser.parse_args().output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    source = TABLES/'sensitivity/seed_bank.csv'
    datasets, names, results = assemble_grid(source)
    target = output / STEM
    panels, colors = plot_grid(datasets, names, results, target)
    macros = [{ 'lambda':lam, 'c':c, **{m:mean(results[d,lam,c][m] for d in datasets) for m in METRICS}}
              for lam,c in product(LAMBDA, MARGIN)]
    summary = {
        'source':str(source), 'source_sha256':hash_file(source),
        'lambda':LAMBDA,'c':MARGIN,'color_by_lambda':dict(zip(LAMBDA,colors)),
        'count_datasets':24,'ROC_values':288,'raw_rows':1728,'macros':macros,'panels':panels,
        'main_configuration':{'lambda':MAIN[0], 'c':MAIN[1]},
        'spread_definition':'max minus min of the twelve mean AUC-ROC values, in percentage points',
        'elevation_degrees':ELEVATION,
        'figure_png':str(target.with_suffix('.png')),
        'figure_pdf':str(target.with_suffix('.pdf')),
    }
    target.with_suffix('.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n','utf-8')
    print(json.dumps(macros))
