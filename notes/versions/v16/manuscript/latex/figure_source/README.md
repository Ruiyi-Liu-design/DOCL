# Figures 2 and 4

Run the following command with Python 3.12, NumPy and Matplotlib installed.

    python figure_source/render_figures.py --output-dir rendered_figures

The renderer writes the paired difference plot and the wide orthographic 3D bar chart as
vector PDFs and 600 dpi PNGs. The paper uses the PDFs in the figures directory.

Both figures use the earlier 24 selected datasets and the 512/512 encoder.
Figure 2 includes the AUC-ROC and AUC-PR means for full uniform DOCL and each
ablation control, and their paired differences in percentage points.
Figure 4 includes the absolute mean AUC-ROC for all 12 parameter settings on
each dataset, the reference mean, and the difference from that reference.
Every mean aggregates seeds 42, 43 and 44 and evaluation banks A and B.
In Figure 4, bold axis tick labels identify the reference configuration for this sweep.
The v14 experimental supplement remains the companion archive for the other results.

The source hashes and coverage checks are recorded in provenance.json.
