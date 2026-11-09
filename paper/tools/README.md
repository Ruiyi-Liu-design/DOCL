# Paper build and figures

Run these commands from the delivery root. The IJAR v8 manuscript uses the included Elsevier class and bibliography style. Install Tectonic on PATH or pass its executable path with `--tectonic`.

```text
python paper/tools/build_paper.py --output paper/build
```

The source tables are embedded in `paper/main.tex`. `paper/tables/main_all_methods_seed_bank.csv` contains all 1,584 normal-only observations from the 11 methods. `paper/tables/main_seed_bank.csv` contains the DDAE and DOCL subset. The AP, AUC-ROC and AUC-PR columns in both CSV files are percentages.

To regenerate the three statistical figures, install Matplotlib and Pillow and make Times New Roman and Arial available to Matplotlib. Use a new output directory for each generation. The framework diagram is supplied as an archived PDF and PNG.

```text
python paper/tools/render_ablation_and_ranks.py --output "D:/DOCL/DOCL_Paper/04_figures/DOCL_delivery_regenerated"
python paper/tools/render_parameter_grid.py --output "D:/DOCL/DOCL_Paper/04_figures/DOCL_delivery_regenerated"
```
