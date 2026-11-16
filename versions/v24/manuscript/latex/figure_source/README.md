# Current v24 figures

The sensitivity figure is a two-dimensional numerical heatmap: lambda is the
horizontal axis, c is the vertical axis, and each cell reports AUC-ROC (%).
The 24 main-table datasets appear in an 8-row by 3-column panel grid. Every
panel contains all 8 by 7 measured parameter settings. Each value averages A/B
within a training seed and then seeds 42, 43 and 44. A separate linear blue
scale and its endpoints are shown for each dataset. The main setting
(lambda = 0.1, c = 0.25) is bold. Values are printed to two decimal places;
the CSV retains full precision.

The ROC grid uses the main-table datasets and nine methods for seed 42, with
scoring bank A where applicable: DOCL, AE, VAE, DeepSVDD, DRL, DIF, DAE, DDPM,
and DDAE-C. All ROC vertices are retained in the supplied CSV.

## Reproduce the figures

Run these commands from this `figure_source` directory with Python 3.12,
NumPy, and Matplotlib installed. The validated environment used Python
3.12.10, NumPy 2.5.3, and Matplotlib 3.11.2. Times New Roman is the approved figure's font; install
it for the closest visual reproduction. A different installed fallback font
can change text geometry. The commands use bundled data and require no
private experiment directory or skill installation.

```bash
python heatmap_2d/render_heatmaps.py --output-dir rendered_heatmap
python roc_main24/render_main24_roc.py --source roc_main24/roc_vertices.csv --output rendered_heatmap/main24_ROC_seed42_bankA
```

The first command writes PDF, SVG, 600 dpi PNG, a rendering manifest, and a
measured panel-alignment report. It validates all 1,344 cells and writes only
to the specified output directory. Choose a new directory for each run; it
refuses to overwrite an existing heatmap export. `--source` and `--panel-order`
can explicitly select copies of `heatmap_source.csv` and
`independent_data_audit.json`. The second command writes PDF and 600 dpi PNG
from the exact 216 recorded ROC curves. Omit `--study` when reproducing from
the bundled CSV; that option is reserved for rebuilding vertices from the
original raw-score archives. Both scripts offer an optional `--figure-skill`
argument for an additional external alignment audit.

The approved manuscript assets in `../figures` remain the versioned
publication files. Rendering into a new directory leaves those assets and
the supplied scientific data unchanged.

## Data and audit records

- `heatmap_2d/heatmap_source.csv`: all 1,344 plotted values and main-setting markers.
- `heatmap_2d/independent_data_audit.json`: axis levels, exact panel order, coverage,
  and independent aggregation checks.
- `heatmap_2d/heatmap_manifest.json`, `heatmap.alignment.json`,
  `heatmap.collisions.json`, and `independent_pdf_cell_audit.json`: evidence for
  the approved publication figure, kept separately from new rendering reports.
- `k04/final_report`: sensitivity per-dataset and seed/bank values, summary,
  and closeout; `k04/ablation_report`: the four one-factor ablation controls
  and their references. Both studies share `k04/protocol.json`.
- `roc_main24/roc_vertices.csv` and `roc_vertices.audit.json`: the plotted ROC
  vertices and their comparison with the original scores and audited AUCs.

`heatmap_2d/render_heatmaps_original.py.txt` preserves the original renderer
byte for byte as provenance. It contains local workflow dependencies; use
`render_heatmaps.py` for portable reproduction.

## Archived figures

The `sensitivity_8x7` directory contains the earlier-cohort results used in
v22. `k04/render_sensitivity_surface_color_projection.py` records the earlier
three-dimensional rendering workflow and its local experiment dependencies.
Neither is the current v24 heatmap entry point.

Run the following command with Python 3.12, NumPy and Matplotlib installed.

    python render_figures.py --output-dir rendered_figures

The renderer writes the paired difference plot and the wide orthographic 3D bar chart as
vector PDFs and 600 dpi PNGs. These plots are archived. The 16-setting parameter plot appeared as Figure 3 in v21. The paired-difference plot appeared as Figure 2 in v20.

Both figures use the earlier 24 selected datasets and the 512/512 encoder.
Figure 2 includes the AUC-ROC and AUC-PR means for full uniform DOCL and each
ablation control, and their paired differences in percentage points.
Figure 4 includes the absolute mean AUC-ROC for all 16 evaluated parameter settings on
each dataset, the reference mean, and the difference from that reference.
Every mean aggregates seeds 42, 43 and 44 and evaluation banks A and B.
In the archived parameter plot, bold axis tick labels identify the reference configuration for this sweep.
The v14 experimental supplement documents these historical figures. See the
v24 release README for the current experiment materials and their scope.

The source hashes and coverage checks are recorded in provenance.json.
