# DOCL v24 manuscript and figure materials

**Diffusion-Ordered Contrastive Learning for Tabular Anomaly Detection** — 16 November 2026.

| Material | Location |
| --- | --- |
| Manuscript PDF | [DOCL v24](manuscript/DOCL_IJAR_new24_v02style_20261116_v24.pdf) |
| Editable manuscript and bibliography | [LaTeX source](manuscript/latex/) |
| Figure 4, high-resolution PNG | [Numerical sensitivity heatmaps](manuscript/latex/figures/DOCL_sensitivity_K04_8x7_heatmap_20261116.png) |
| Current figure inputs and regeneration instructions | [Figure source guide](manuscript/latex/figure_source/README.md) |
| Current matched ablation results | [K04 ablation report](manuscript/latex/figure_source/k04/ablation_report/) |
| Full sensitivity results and protocol | [K04 report](manuscript/latex/figure_source/k04/final_report/) and [protocol](manuscript/latex/figure_source/k04/protocol.json) |
| Manuscript validation | [Validation record](audit/manuscript_validation.json) |
| File integrity | [SHA-256 manifest](SHA256SUMS.txt) |

## Changes in this version

Figure 4 presents the same audited 1,344 AUC-ROC values as numerical two-dimensional heatmaps: 24 datasets, eight loss weights and seven margin scales. Columns show the loss weight and rows show the margin scale. Each panel has its own labelled colour range; cell values are absolute AUC-ROC percentages. The main setting is bold. The plotting data are means over seeds 42, 43 and 44 after within-seed A/B averaging.

The mixed-training table and discussion compare DOCL with DDAE-C. The matched reconstruction-only ablation remains a separate control, identified as `DDAE_matched` in the experiment records and labelled **Reconstruction only** in the paper. It is not DDAE-C. No experiment values or main-table results were changed in this revision. The scoring implementation link now appears in Data and code availability rather than as a footnote adjoining a citation.

## Experiment scope and shared materials

The current main comparison uses 24 selected datasets and nine methods: DOCL, AE, VAE, DeepSVDD, DRL, DIF, DAE, DDPM and DDAE-C. The 24 datasets were selected during development from the documented local pool. The mixed-training analysis uses the earlier 24-dataset cohort, as stated in the manuscript.

The main-table K04 configuration uses ranking weight 0.1, margin scale 0.25, learning rate 0.002, terminal beta 0.02 and hidden widths 1024/512. Training lasts 100 total epochs, including 20 reconstruction-only warm-up epochs. Evaluation uses R49, three paired training seeds and two scoring banks. The matched reconstruction-only control shares the backbone, optimizer, diffusion and scoring settings.

The following unchanged materials are shared with the earlier archived supplement:

- [Dataset manifest](../v16/reproducibility/datasets.csv) and [dataset notes](../v16/reproducibility/dataset_notes.md).
- [Main-method settings and sources](../v16/reproducibility/methods.md).
- [Main-table metric summary](../v16/reproducibility/scores_main_summary.csv) and [mixed-training metric summary](../v16/reproducibility/scores_mixed_summary.csv). The mixed-training source retains the original three-method evidence; v24 displays DOCL and DDAE-C.
- [Matched-backbone training source and instructions](../v16/reproducibility/k04_source/README.md).

For v24's expanded sensitivity grid and matched ablations, use the **current K04 reports linked above**, rather than the older sensitivity or ablation figures in the historical supplement. Historical PDFs, source files and audit records are retained under their original version directories. The root training entry point describes the earlier v8 experiment.

This release includes plotted values, ROC vertices and metric-level evidence. The shared training source covers the matched backbone arms with canonical inputs. Original datasets, model checkpoints, complete per-row scores for every experiment and all other baseline training pipelines are not included in this manuscript package.

## Build and verify

From `manuscript/latex`, compile with Tectonic:

```sh
tectonic main.tex
```

The required Elsevier class, bibliography style and figure assets are included. See the [figure source guide](manuscript/latex/figure_source/README.md) for portable heatmap and ROC regeneration commands. Figure regeneration is separate from manuscript compilation; the approved figure assets are already included.

From `versions/v24`, verify file integrity with:

```sh
python verify_release.py
```

The original manuscript validation record retains local provenance paths and the original editable-archive hash. The GitHub package adds portable plotting instructions and release metadata; its file hashes are recorded separately in `SHA256SUMS.txt`. Author and submission-system details remain for the authors to complete.
