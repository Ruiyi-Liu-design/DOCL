"""Render the ablation and parameter sensitivity figures from the supplied CSVs."""

import argparse
import csv
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

DATA = Path(__file__).resolve().parent
FIG2 = "DOCL_fig2_paired_differences_v15"
FIG4 = "DOCL_fig4_parameter_bars_v20"
CONTROLS = {
    "zero_margin": ("Zero margin", "o", "#296695"),
    "fixed_margin": ("Fixed margin", "s", "#9C421B"),
    "independent_noise": ("Independent noise", "^", "#136F61"),
    "gapcurriculum": ("Curriculum sampling", "D", "#725090"),
}
WEIGHTS = (0.05, 0.075, 0.1, 0.125)
BASE_MARGINS = (0.125, 0.25, 0.375)
EXTRA_MARGIN = 0.5
REFERENCE = (0.1, 0.25)
INK = "#1E2A36"
GRAY = "#4E5D69"
GRID = "#DBE2E7"
STYLE = {
    "font.family": "Arial",
    "font.size": 9,
    "mathtext.fontset": "dejavusans",
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": GRAY,
    "ytick.color": GRAY,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.55,
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
}


def read_table(name, provenance):
    path = DATA / name
    assert sha256(path.read_bytes()).hexdigest() == provenance["plot_data_sha256"][name]
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    names = {row["dataset_id"]: row["display_name"] for row in rows}
    assert len(names) == len(set(names.values())) == 24
    return rows, names


def export(figure, out, stem):
    figure.savefig(out / f"{stem}.pdf")
    figure.savefig(out / f"{stem}.png", dpi=600)
    plt.close(figure)


def plot_ablation(rows, names, out):
    datasets = sorted(names, key=lambda dataset: names[dataset].casefold())
    values = {(row["dataset_id"], row["control"]): row for row in rows}
    assert len(values) == len(rows)
    assert set(values) == set(product(datasets, CONTROLS))
    metrics = (
        ("AUC-ROC", "roc", (-2.48, 0.62), [-2, -1.5, -1, -0.5, 0, 0.5]),
        ("AUC-PR", "pr", (-1.65, 8.75), [-1, 0, 2, 4, 6, 8]),
    )

    fig, axes = plt.subplots(1, 2, figsize=(190 / 25.4, 159 / 25.4), sharey=True)
    fig.subplots_adjust(left=0.159, right=0.987, top=0.875, bottom=0.103, wspace=0.092)
    legend = [
        Line2D([], [], marker=marker, color=color, linestyle="none", markersize=5, label=label)
        for label, marker, color in CONTROLS.values()
    ]
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.564, 0.988), ncol=4,
               frameon=False, handletextpad=0.38, columnspacing=1.45, fontsize=8.9)
    y = np.arange(len(datasets))
    for index, (ax, (label, key, limits, ticks)) in enumerate(zip(axes, metrics, strict=True)):
        ax.set_title(f"({chr(97 + index)})  {label}", fontsize=11, fontweight="bold", loc="left", pad=8)
        for row in y[::2]:
            ax.axhspan(row - 0.5, row + 0.5, color="#F3F6F8", linewidth=0, zorder=0)
        ax.set_xlim(limits)
        ax.set_ylim(len(datasets) - 0.5, -0.5)
        ax.set_xticks(ticks)
        ax.set_yticks(y, [names[dataset] for dataset in datasets], fontsize=8.5)
        ax.xaxis.grid(True, color=GRID, linewidth=0.55)
        ax.set_axisbelow(True)
        ax.axvline(0, color="#596875", linestyle=(0, (3, 2.1)), linewidth=0.86, zorder=2)
        for (control, (_, marker, color)), offset in zip(CONTROLS.items(), (-0.30, -0.10, 0.10, 0.30), strict=True):
            points = []
            for dataset in datasets:
                record = values[dataset, control]
                delta = float(record[f"delta_{key}_pp"])
                expected = float(record[f"full_{key}_pct"]) - float(record[f"control_{key}_pct"])
                assert abs(delta - expected) < 1e-10 and limits[0] < delta < limits[1]
                points.append(delta)
            ax.plot(points, y + offset, linestyle="none", marker=marker,
                    markersize=2.65, markeredgewidth=0.26, markeredgecolor=color,
                    markerfacecolor=color, zorder=3)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color("#75828F")
        ax.tick_params(axis="y", length=0, pad=5, labelleft=index == 0)
        ax.tick_params(axis="x", width=0.55, length=3, labelsize=8.6)

    fig.text(0.573, 0.023, "Full DOCL minus control (pp)", ha="center", fontsize=9.3)
    export(fig, out, FIG2)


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

def plot_grid(datasets, names, results, target, margins, pairs):
    # Face colors are read from the vector fills in PromptAD, CVPR 2024, Figure 4.
    # Matplotlib face order is -Z, +Z, -Y, +Y, -X, +X.
    palette = (((0.0, 0.299, 0.445), (0.0, 0.43, 0.64), (0.0, 0.495, 0.738), (0.0, 0.234, 0.348), (0.0, 0.234, 0.348), (0.0, 0.495, 0.738)), ((0.527, 0.165, 0.1), (0.758, 0.238, 0.144), (0.873, 0.274, 0.166), (0.412, 0.129, 0.078), (0.412, 0.129, 0.078), (0.873, 0.274, 0.166)), ((0.479, 0.364, 0.117), (0.688, 0.523, 0.168), (0.793, 0.603, 0.194), (0.374, 0.284, 0.092), (0.374, 0.284, 0.092), (0.793, 0.603, 0.194)), ((0.228, 0.301, 0.165), (0.328, 0.433, 0.238), (0.378, 0.499, 0.274), (0.178, 0.235, 0.129), (0.178, 0.235, 0.129), (0.378, 0.499, 0.274)))
    positions = ([WEIGHTS.index(weight) for weight, _ in pairs],
                 [margins.index(margin) for _, margin in pairs])
    colors = [face for weight, _ in pairs for face in palette[WEIGHTS.index(weight)]]
    bar_width = 0.79
    style = {"font.family": "Times New Roman", "font.size": 8,
             "mathtext.fontset": "stix", "axes.linewidth": 0.55, "pdf.fonttype": 42,
             "savefig.facecolor": "white"}
    with mpl.rc_context(style):
        figure = plt.figure(figsize=(190 / 25.4, 220 / 25.4))
        grid = figure.add_gridspec(6, 4, left=0.006, right=0.973, top=0.978,
                                  bottom=0.051, wspace=0.038, hspace=0.12)
        for index, dataset in enumerate(datasets):
            panel = grid[index // 4, index % 4]
            axis = figure.add_subplot(panel, projection="3d", proj_type="ortho")
            axis.patch.set_alpha(0)
            values = np.array([results[dataset, weight, margin]["ROC"]
                               for weight, margin in pairs])
            ticks = local_ticks(values)
            bottom = ticks[0]
            # The projected 3D box extends beyond the square Axes patch.
            bars = axis.bar3d(*positions, np.full(values.size, bottom), bar_width, bar_width, values - bottom,
                       color=colors,
                       edgecolor="#22282b", linewidth=0.30, shade=False)
            bars.set_clip_on(False)
            axis.set_xlim(-0.13, len(WEIGHTS) - 0.05)
            axis.set_ylim(-0.13, len(margins) - 0.05)
            axis.set_zlim(bottom, ticks[-1])
            axis.set_zticks(ticks[[0, len(ticks) // 2, -1]])
            axis.set_xticks(np.arange(len(WEIGHTS)) + bar_width / 2,
                            (".05", ".075", ".10", ".125"))
            axis.set_yticks(np.arange(len(margins)) + bar_width / 2,
                            (".125", ".25", ".375", ".50")[:len(margins)])
            axis.get_xticklabels()[WEIGHTS.index(REFERENCE[0])].set_fontweight("bold")
            axis.get_yticklabels()[margins.index(REFERENCE[1])].set_fontweight("bold")
            axis.set_xlabel(r"$\lambda$", fontsize=8.0, labelpad=-9)
            axis.set_ylabel(r"$c$", fontsize=8.0, labelpad=-9)
            axis.tick_params(axis="x", labelsize=6.7, pad=-4.5, length=1)
            axis.tick_params(axis="y", labelsize=6.9, pad=-3, length=1)
            axis.tick_params(axis="z", labelsize=6.9, pad=-1, length=1)
            axis.view_init(elev=25, azim=-59)
            axis.set_box_aspect((1.55, 1.06, 0.69), zoom=1.24)
            for dimension in (axis.xaxis, axis.yaxis, axis.zaxis):
                dimension.pane.fill = False
                dimension.pane.set_edgecolor("#c6c9cc")
                dimension._axinfo["grid"]["linewidth"] = 0.35
                dimension._axinfo["grid"]["color"] = (0.73, 0.75, 0.76, 1)
            bounds = panel.get_position(figure)
            figure.text((bounds.x0 + bounds.x1) / 2, bounds.y0 - 0.008,
                        f"({chr(97 + index)}) {names[dataset]}", ha="center", va="top",
                        fontsize=9.6, fontweight="bold", color="#171717")
        export(figure, target.parent, target.name)


def plot_sensitivity(rows, names, out):
    datasets = sorted(names, key=lambda dataset: names[dataset].casefold())
    values = {(row["dataset_id"], float(row["lambda"]), float(row["c"])): row for row in rows}
    margins = BASE_MARGINS + ((EXTRA_MARGIN,) if any(key[2] == EXTRA_MARGIN for key in values) else ())
    pairs = tuple(product(WEIGHTS, margins))
    assert len(values) == len(rows) and set(values) == {(d, weight, margin) for d in datasets for weight, margin in pairs}
    results = {key: {"ROC": float(row["roc_pct"])} for key, row in values.items()}
    for key, row in values.items():
        anchor = results[key[0], *REFERENCE]["ROC"]
        assert abs(results[key]["ROC"] - anchor - float(row["delta_roc_pp"])) < 1e-10
    plot_grid(datasets, names, results, out / FIG4, margins, pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    provenance = json.loads((DATA / "provenance.json").read_text(encoding="utf-8"))
    with mpl.rc_context(STYLE):
        plot_ablation(*read_table("figure2_ablation.csv", provenance), args.output_dir)
        plot_sensitivity(*read_table("figure4_sensitivity.csv", provenance), args.output_dir)


if __name__ == "__main__":
    main()
