"""Reproduce the approved 24-panel heatmap from the bundled CSV.

Requires Python 3.12, NumPy and Matplotlib. Inputs are read-only; all generated
files are written to the explicitly selected output directory. The measured
8-by-7 values, panel order, layout and styling match the archived renderer.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np

WORK = Path(__file__).resolve().parent
NAME = 'DOCL_sensitivity_K04_8x7_heatmap_20261116'
ANCHOR = (.1, .25)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_csv(source, panel_order):
    """Validate every cell and use the audited axis and panel ordering."""
    audit = json.loads(panel_order.read_text(encoding='utf-8-sig'))
    require(audit['all_hashes_match'] and not audit['coverage_anomalies'],
            'Bundled source audit is not complete')
    ls, cs = list(map(float, audit['lambdas'])), list(map(float, audit['margins']))
    names = {p['dataset']: p['label'] for p in audit['panel_order']}
    order = [p['dataset'] for p in audit['panel_order']]
    require(len(order) == len(names) == 24, 'Expected 24 unique panels')
    require(len(ls) == len(set(ls)) == 8 and len(cs) == len(set(cs)) == 7,
            'Expected an 8-by-7 parameter grid')
    require(ls == sorted(ls) and cs == sorted(cs), 'Parameter levels must be ordered')
    require(ANCHOR[0] in ls and ANCHOR[1] in cs, 'Missing main setting')
    scores = {dataset: {} for dataset in order}
    with source.open(newline='', encoding='utf-8-sig') as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == 24 * 8 * 7, 'Expected exactly 1344 CSV cells')
    for row in rows:
        dataset = row['dataset']
        pair = float(row['lambda']), float(row['c'])
        value = float(row['AUC_ROC_percent'])
        require(dataset in scores, f'Unexpected dataset: {dataset}')
        require(row['display_name'] == names[dataset], f'Panel label mismatch: {dataset}')
        require(pair[0] in ls and pair[1] in cs, f'Unexpected grid cell: {dataset}/{pair}')
        require(pair not in scores[dataset], f'Duplicate grid cell: {dataset}/{pair}')
        require(np.isfinite(value) and 0 <= value <= 100, f'Invalid ROC value: {dataset}/{pair}')
        require(row['main_setting'] in ('True', 'False') and
                (row['main_setting'] == 'True') == (pair == ANCHOR),
                f'Main-setting marker mismatch: {dataset}/{pair}')
        scores[dataset][pair] = value
    require(all(len(cells) == 56 for cells in scores.values()), 'Incomplete panel')
    return ls, cs, names, scores, order


def check_grid_alignment(fig, axes, output):
    """Measure the rendered equal-grid geometry without an external QA package."""
    renderer = fig.canvas.get_renderer()
    rects = np.array([a.get_window_extent(renderer).extents for a in axes]) / fig.dpi * 72
    widths, heights = rects[:, 2] - rects[:, 0], rects[:, 3] - rects[:, 1]
    deviations = [float(np.ptp(widths)), float(np.ptp(heights))]
    horizontal_gaps, vertical_gaps = [], []
    for row in range(8):
        cells = rects[row * 3:(row + 1) * 3]
        deviations.extend([float(np.ptp(cells[:, 1])), float(np.ptp(cells[:, 3]))])
        horizontal_gaps.extend(cells[1:, 0] - cells[:-1, 2])
    for col in range(3):
        cells = rects[col::3]
        deviations.extend([float(np.ptp(cells[:, 0])), float(np.ptp(cells[:, 2]))])
        vertical_gaps.extend(cells[:-1, 1] - cells[1:, 3])
    deviations.extend([float(np.ptp(horizontal_gaps)), float(np.ptp(vertical_gaps))])
    require(min(horizontal_gaps) > 0 and min(vertical_gaps) > 0, 'Panel overlap')
    require(max(deviations) <= 1.5, 'Panel alignment exceeds 1.5 pt')
    report = {'verdict': 'PASS', 'panels': 24, 'tolerance_pt': 1.5,
              'maximum_deviation_pt': max(deviations),
              'plot_rectangles_pt': rects.tolist(), 'colorbars_excluded': 24}
    output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=WORK / 'heatmap_source.csv')
    parser.add_argument('--panel-order', type=Path, default=WORK / 'independent_data_audit.json')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--name', default=NAME)
    parser.add_argument('--figure-skill', type=Path,
                        help='Optional nature-figure installation for its additional alignment audit')
    args = parser.parse_args()
    require(Path(args.name).name == args.name and args.name not in ('', '.', '..'),
            '--name must be a filename stem')
    out = args.output_dir.resolve()
    require(out != WORK, 'Use a separate output directory to preserve bundled evidence')
    out.mkdir(parents=True, exist_ok=True)
    for filename in [f'{args.name}.{ext}' for ext in ('png', 'pdf', 'svg')] + [
            'render_manifest.json', 'render.alignment.json', 'render.skill_alignment.json']:
        require(not (out / filename).exists(), f'Output exists; choose a new directory: {filename}')
    ls, cs, names, scores, order = load_csv(args.source, args.panel_order)
    plt.rcParams.update({
        'font.family': 'serif', 'font.serif': ['Times New Roman'], 'mathtext.fontset': 'stix',
        'font.size': 7, 'axes.linewidth': .45, 'pdf.fonttype': 42,
        'svg.fonttype': 'none', 'savefig.facecolor': 'white',
    })
    # Exact cells, no interpolation. Each dataset's color limits are printed.
    fig = plt.figure(figsize=(180/25.4, 215/25.4), facecolor='white')
    gs = fig.add_gridspec(8, 3, left=.070, right=.940, bottom=.048,
                          top=.972, wspace=.30, hspace=.59)
    axes, bars, panel_records = [], [], []
    rows = []
    for index, ds in enumerate(order):
        ax = fig.add_subplot(gs[index//3, index%3])
        axes.append(ax)
        values = np.array([[scores[ds][l,c] for l in ls] for c in cs])
        assert values.shape == (7,8) and np.isfinite(values).all()
        lo, hi = float(values.min()), float(values.max())
        assert hi > lo
        image = ax.imshow(values, origin='lower', interpolation='none',
                          cmap='Blues', norm=Normalize(lo,hi), aspect='auto')
        ax.set_xticks(range(8), [f'{v:g}'.removeprefix('0') for v in ls])
        ax.set_yticks(range(7), [f'{v:g}'.removeprefix('0') for v in cs])
        ax.tick_params(axis='both', labelsize=6.1, length=0, pad=1.2)
        ax.set_xlabel(r'$\lambda$', fontsize=7, labelpad=.1)
        if index%3==0:
            ax.set_ylabel(r'$c$', fontsize=7, labelpad=.8)
        ax.set_title(f'({chr(97+index)}) {names[ds]}', loc='left',
                     fontsize=7.4, fontweight='bold', pad=2.4)
        # The color tiles define the matrix. No interpolated values are displayed.
        ix, iy = ls.index(ANCHOR[0]), cs.index(ANCHOR[1])
        for i in range(7):
            for j in range(8):
                rgba=image.cmap(image.norm(values[i,j]))
                rgb=np.array(rgba[:3])
                linear=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
                luminance=float(np.dot(linear,[.2126,.7152,.0722]))
                textcolor='white' if luminance<.179 else '#101010'
                ax.text(j,i,f'{values[i,j]:.2f}',ha='center',va='center',
                        fontsize=5.7,color=textcolor,
                        fontweight='bold' if (j,i)==(ix,iy) else 'normal')
        bounds=ax.get_position()
        cbax=fig.add_axes([bounds.x1+.004, bounds.y0, .007, bounds.height])
        bars.append(cbax)
        cb=fig.colorbar(image,cax=cbax,ticks=[lo,hi])
        cb.set_ticklabels([f'{v:.2f}' for v in (lo,hi)])
        cb.ax.tick_params(labelsize=6.0,length=1.1,width=.35,pad=1.0)
        cb.ax.get_yticklabels()[0].set_verticalalignment('top')
        cb.outline.set_linewidth(.35)
        panel_records.append({'panel':chr(97+index),'dataset':ds,'label':names[ds],
                              'metric':'AUC-ROC (%)','min':lo,'max':hi,
                              'cells':56,'replicate_unit':'3 training seeds; 2 scoring banks per seed',
                              'summary':'Mean of seed-wise A/B means',
                              'uncertainty':'Not overlaid in the parameter map; seed/bank values retained in source',
                              'normalization':'dataset-specific linear min/max, printed colorbar'})
        for i,c in enumerate(cs):
            for j,l in enumerate(ls):
                rows.append({'dataset':ds,'display_name':names[ds],'lambda':l,'c':c,
                             'AUC_ROC_percent':float(values[i,j]),
                             'main_setting':(l,c)==ANCHOR})
    fig.text(.5,.010,'AUC-ROC (%)  |  Dataset-specific colour scales  |  Bold value: main setting',
             ha='center',fontsize=6.8,color='#222222')
    fig.canvas.draw()
    alignment = check_grid_alignment(fig, axes, out / 'render.alignment.json')
    if args.figure_skill is not None:
        sys.path.insert(0, str(args.figure_skill / 'scripts'))
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(fig, axes=axes,
            panel_ids=[chr(97+i) for i in range(24)], exclude_axes=bars,
            json_out=out / 'render.skill_alignment.json', strict=True)
    # Uniform title anchors, which include descriptive names rather than single letters.
    renderer=fig.canvas.get_renderer()
    title_y=[a._left_title.get_window_extent(renderer).y0/fig.dpi*72 for a in axes]
    assert max(np.ptp(title_y[r*3:(r+1)*3]) for r in range(8)) < .1
    fig.savefig(out/f'{args.name}.png',dpi=600)
    fig.savefig(out/f'{args.name}.pdf')
    fig.savefig(out/f'{args.name}.svg')
    plt.close(fig)
    report={'question':'How does DOCL AUC-ROC vary over the measured lambda/c grid within each selected dataset?',
            'archetype':'quantitative grid','backend':'Python/Matplotlib',
            'reference_style':'IJCAI 2024 Deep Hierarchical Graph Alignment Kernels, Figure 4; blue heatmap panels with per-panel colorbars',
            'reference_url':'https://www.ijcai.org/proceedings/2024/0549.pdf',
            'reference_scope':'visual layout only, all data are DOCL results',
            'figure_size_mm':[180,215], 'panel_grid':[8,3], 'grid':[8,7], 'datasets':24, 'cells':1344,
            'excluded_cells':0,'interpolation':False,'panels':panel_records,
            'source_csv_sha256':sha(args.source),
            'panel_order_sha256':sha(args.panel_order),
            'source_rows':len(rows), 'input_data_modified':False,
            'numpy_version':np.__version__, 'matplotlib_version':matplotlib.__version__,
            'outputs':{f:sha(out/f'{args.name}.{f}') for f in ('png','pdf','svg')},
            'title_row_alignment_max_pt':max(float(np.ptp(title_y[r*3:(r+1)*3])) for r in range(8))}
    (out/'render_manifest.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'png':str(out/f'{args.name}.png'),'panels':len(order),
                      'cells':len(rows),'alignment':alignment['verdict']}))


if __name__=='__main__':
    main()
