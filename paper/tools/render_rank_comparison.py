"""Render the rank comparison from the verified per-dataset analysis."""
from pathlib import Path
import hashlib
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pymupdf

ROOT = Path(__file__).resolve().parents[2]


def render():
    figures = ROOT / 'paper/figures'
    data = ROOT / 'results/paper/figures/critical_difference.json'
    stats = json.loads(data.read_text(encoding='utf-8'))
    plt.rcParams.update({'font.size': 9, 'svg.fonttype': 'path', 'svg.hashsalt': 'DOCL-Nemenyi'})
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.45), constrained_layout=True)
    for ax, metric in zip(axes, ('ROC', 'PR')):
        result = stats[metric]
        names = result['methods']
        ranks = np.array(result['mean_ranks'])
        order = np.argsort(ranks, kind='stable')
        half = result['nemenyi_CD'] / 2
        focal = ranks[names.index('DOCL')]
        # GBAE: paper/tools/statistics_20261123/criticaldifference3.m
        # Blue intensity runs from one to zero in ascending average-rank order.
        blue = np.linspace(1.0, 0.0, len(order))
        axis_color = (0.20, 0.20, 0.20)
        for edge in (focal-half, focal+half):
            # Explicit segments survive the SVG-to-PDF conversion used by the paper builder.
            starts = np.arange(-0.48, len(names)-0.5, 0.30)
            ax.vlines(np.full_like(starts, edge), starts, starts+0.16, color=(0.80, 0.49, 0.51), linewidth=.9)
        for y, j in enumerate(order):
            color = (0.0, 0.0, blue[y])
            ax.errorbar(ranks[j], y, xerr=half, fmt='o', ms=4, capsize=3, lw=1.4, color=color)
            if names[j] == 'DOCL':
                ax.annotate(f"CD = {result['nemenyi_CD']:.4f}", xy=(focal, y),
                            xytext=(0, 12), textcoords='offset points',
                            ha='center', va='bottom', color=(0.78, 0.20, 0.25), fontsize=9)
        ax.set(yticks=np.arange(len(names)), yticklabels=[names[j] for j in order],
               xlabel='Average rank', xlim=(0, 10), xticks=[1, 3, 5, 7, 9])
        ax.set_ylim(len(names)-.5, -.5)
        ax.tick_params(colors=axis_color)
        ax.xaxis.label.set_color(axis_color)
        for tick, j, b in zip(ax.get_yticklabels(), order, blue):
            tick.set_color((0.0, 0.0, b))
            if names[j] == 'DOCL':
                tick.set_fontweight('bold')
        ax.spines[['bottom','left']].set_color(axis_color)
        ax.spines[['top','right']].set_visible(False)
    svg = figures / 'critical_difference.svg'
    fig.savefig(svg, metadata={'Date': None})
    plt.close(fig)
    with pymupdf.open(svg) as vector:
        pdf = vector.convert_to_pdf()
    svg.with_suffix('.pdf').write_bytes(pdf)
    with pymupdf.open(stream=pdf, filetype='pdf') as check:
        size = list(check[0].rect)[2:]
    registry = figures / 'sources.json'
    manifest = json.loads(registry.read_text(encoding='utf-8'))
    rec = next(f for f in manifest['figures'] if f['name']=='critical_difference')
    rec.update(page_size_pt=size, svg_sha256=hashlib.sha256(svg.read_bytes()).hexdigest(),
               generator='paper/tools/render_rank_comparison.py',
               data_sha256=hashlib.sha256(data.read_bytes()).hexdigest())
    rec['historical_pdf_sha256'] = rec.pop('original_pdf_sha256', rec.get('historical_pdf_sha256'))
    registry.write_text(json.dumps(manifest, indent=2, ensure_ascii=False)+'\n',encoding='utf-8',newline='\n')


if __name__ == '__main__':
    render()
