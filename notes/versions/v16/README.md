# DOCL v16 manuscript and reproducibility materials

Companion materials for **Diffusion-Ordered Contrastive Learning for Tabular Anomaly Detection**.

| Material | Location |
| --- | --- |
| Manuscript PDF | [DOCL v16](manuscript/DOCL_IJAR_new24_v02style_20261112_v16.pdf) |
| Editable manuscript, bibliography and four vector figures | [LaTeX source](manuscript/latex/) |
| Figure 4 and plotting inputs | [High-resolution PNG](manuscript/figures/DOCL_fig4_parameter_bars_v16.png) and [plotting source and data](manuscript/latex/figure_source/) |
| Journal highlights | [Highlights](manuscript/Highlights.docx) |
| Dataset identities, provenance and access notes | [Dataset manifest](reproducibility/datasets.csv) and [dataset notes](reproducibility/dataset_notes.md) |
| Settings and sources for all main-table methods | [Method documentation](reproducibility/methods.md) |
| Main-table metrics, ablations and mixed-training results | [Metric tables and definitions](reproducibility/scores_readme.md) |
| Matched-backbone DOCL and DDAE experiment | [Matched comparison](reproducibility/k04_matched_notes.md) and [training instructions](reproducibility/k04_source/README.md) |
| File integrity | [SHA-256 manifest](SHA256SUMS.txt) |

v16 revises the layout of Figure 4. Its 288 plotted AUC-ROC values, the reported results and the experimental supplement are unchanged from the preceding manuscript version.

## Experiment scope

The main comparison reports 24 selected datasets and the 52-dataset development pool. The 24 datasets were selected during development. The paper also reports a matched-backbone DOCL and DDAE comparison on the same 24 datasets and documents the datasets used for its other analyses.

The main-table DOCL configuration is K04, with ranking weight 0.1, margin scale 0.25, learning rate 0.002, terminal beta 0.02 and hidden widths 1024/512. Training uses 100 total epochs, including 20 reconstruction-only warm-up epochs. Evaluation uses R49, seeds 42, 43 and 44, and two evaluation noise banks per seed. The matched DDAE control shares the backbone, optimizer, diffusion and scoring settings and uses reconstruction alone.

## Reproduction

Run the dependency-free aggregation check from this directory.

    python reproducibility/scores_verify.py

The training entry point reproduces the K04 DOCL and matched DDAE arms one dataset and seed at a time given a canonical input. The other main-table methods have documented settings, source revisions and metric exports. Their full training pipelines, original datasets, per-row score arrays and trained weights are outside the scope of this package. See the [supplement guide](reproducibility/README.md) for coverage and provenance.

Build the manuscript from the LaTeX directory using Tectonic or XeLaTeX and BibTeX. The [build notes](manuscript/latex/README.txt) describe the included files. The [plotting instructions](manuscript/latex/figure_source/README.md) cover the regeneration of Figures 2 and 4.
