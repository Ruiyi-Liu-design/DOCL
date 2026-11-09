"""Render Fig. 2 and Fig. 3 in the submitted integrated v02's style."""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import colors, pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
import numpy as np
from PIL import Image


TABLES = Path(__file__).resolve().parents[1] / "tables"
REPORT = TABLES / "ablation"
SUPPORT = TABLES / "table_statistics.json"
CONTROLS = ("zero_margin", "fixed_margin", "independent_noise", "gapcurriculum")
HEADINGS = ("Zero\nmargin", "Fixed\nmargin", "Indep.\nnoise", "Curriculum\nsampling")
METRICS = ("ROC", "PR")
TITLES = ("(a) AUC-ROC", "(b) AUC-PR")
DPI = 600
BASE_STYLE = {
    "font.family": "Times New Roman", "font.size": 8, "mathtext.fontset": "stix",
    "axes.linewidth": 0.65, "savefig.facecolor": "white", "figure.facecolor": "white",
    "axes.facecolor": "white", "pdf.fonttype": 42,
}


def digest(path):
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(fig, name, output):
    stem = output / f"DOCL_{name}_new24_v02style_20261108"
    paths = {ext: stem.with_suffix("." + ext) for ext in ("png", "pdf")}
    for path in paths.values():
        if path.exists():
            raise FileExistsError(path)
    fig.savefig(paths["pdf"], facecolor="white")
    fig.savefig(paths["png"], dpi=DPI, facecolor="white")
    with Image.open(paths["png"]) as im:
        assert min(im.info["dpi"]) >= 599
        assert im.getextrema()[3] == (255, 255)
        pixels = list(im.size)
    plt.close(fig)
    return {
        "files": {ext: str(path) for ext, path in paths.items()},
        "files_sha256": {ext: digest(path) for ext, path in paths.items()},
        "pixels": pixels,
        "dpi": DPI,
    }


def text_ink(background):
    rgb = np.asarray(background[:3])
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    luminance = linear @ np.array([0.2126, 0.7152, 0.0722])
    black = (luminance + 0.05) / 0.05
    white = 1.05 / (luminance + 0.05)
    return ("black", black) if black >= white else ("white", white)


def ablation_values(datasets):
    source = REPORT / "per_dataset.csv"
    seeds = REPORT / "seed_bank.csv"
    closeout = read_json(REPORT / "closeout.json")
    assert closeout["status"] == "COMPLETE_AUDITED"
    for source_path, expected in closeout["files"].items():
        assert digest(REPORT / source_path) == expected
    seed_rows = defaultdict(list)
    for row in read_csv(seeds):
        seed_rows[row["dataset"], row["arm"]].append(row)
    rows = read_csv(source)
    cells = {(row["dataset"], row["arm"]): row for row in rows}
    assert len(cells) == len(rows)
    assert set(datasets) == {row["dataset"] for row in rows}
    for dataset in datasets:
        for arm in ("uniform", *CONTROLS):
            entry = seed_rows[dataset, arm]
            assert len(entry) == 6
            assert {(int(row["seed"]), row["bank"]) for row in entry} == {
                (seed, bank) for seed in (42, 43, 44) for bank in ("A", "B")
            }
            for metric in METRICS:
                expected = np.mean([float(row[metric]) for row in entry])
                assert abs(float(cells[dataset, arm][metric]) - expected) < 1e-12
    result = {}
    for metric in METRICS:
        result[metric] = np.array([
            [float(cells[dataset, "uniform"][metric]) - float(cells[dataset, arm][metric])
             for arm in CONTROLS] for dataset in datasets
        ])
        recorded = np.array([
            [float(cells[dataset, arm][f"full_minus_{metric}_pp"]) for arm in CONTROLS]
            for dataset in datasets
        ])
        assert result[metric].shape == (24, 4)
        assert np.isfinite(result[metric]).all()
        np.testing.assert_allclose(result[metric], recorded, atol=3e-14, rtol=0)
    return result


def assert_inside(fig, artist_boxes):
    for bbox in artist_boxes:
        assert bbox.x0 >= 0 and bbox.y0 >= 0
        assert bbox.x1 <= fig.bbox.x1 and bbox.y1 <= fig.bbox.y1


def draw_ablation(datasets, display_names, output):
    values = ablation_values(datasets)
    names = [display_names[dataset] for dataset in datasets]
    palette = ["#ff7f0e", "#ffffff", "#1f77b4"]
    cmap = colors.LinearSegmentedColormap.from_list("FGCAD_orange_white_blue", palette)
    fig, axes = plt.subplots(1, 2, figsize=(190 / 25.4, 181 / 25.4), sharey=True)
    fig.subplots_adjust(left=0.155, right=0.975, top=0.88, bottom=0.12, wspace=0.14)
    color_limits = {}
    min_contrast = 21.0
    bars = []
    for ax, metric, title in zip(axes, METRICS, TITLES, strict=True):
        panel = values[metric]
        limit = int(max(2, 2 * np.ceil(np.abs(panel).max() / 2)))
        color_limits[metric] = [-limit, limit]
        norm = colors.TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
        assert np.abs(panel).max() <= limit
        mesh = ax.pcolormesh(
            np.arange(-0.5, len(CONTROLS) + 0.5), np.arange(-0.5, len(names) + 0.5),
            panel, cmap=cmap, norm=norm, shading="flat", antialiased=False, rasterized=False,
        )
        ax.set_xlim(-0.5, len(CONTROLS) - 0.5)
        ax.set_ylim(len(names) - 0.5, -0.5)
        for (i, j), value in np.ndenumerate(panel):
            ink, contrast = text_ink(cmap(norm(value)))
            min_contrast = min(min_contrast, contrast)
            label = "0.00" if abs(value) < 0.005 else f"{value:+.2f}"
            ax.text(j, i, label, ha="center", va="center", fontsize=7.2, color=ink)
        ax.set_xticks(np.arange(len(CONTROLS)), HEADINGS, rotation=0, ha="center",
                      va="bottom", fontsize=7.6, multialignment="center")
        ax.xaxis.tick_top()
        ax.tick_params(axis="x", length=0, pad=6)
        ax.set_yticks(np.arange(len(names)), names, fontsize=7.6)
        ax.tick_params(axis="y", length=0, pad=3)
        ax.set_xticks(np.arange(-0.5, len(CONTROLS), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(names), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=0.45)
        ax.tick_params(which="minor", bottom=False, left=False, top=False, right=False)
        bar = fig.colorbar(mesh, ax=ax, orientation="horizontal", fraction=0.032, pad=0.055, aspect=24)
        bar.solids.set_rasterized(False)
        bar.solids.set_edgecolor('face')
        bar.set_ticks([-limit, 0, limit])
        bar.ax.tick_params(labelsize=7, length=2)
        bar.set_label("Full DOCL − control (pp)", fontsize=7.8, labelpad=2)
        bars.append(bar)
        ax.set_title(title, fontsize=9.2, pad=34)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in axes:
        headers = ax.get_xticklabels()
        boxes = [label.get_window_extent(renderer) for label in headers]
        assert len(headers) == 4 and all(label.get_rotation() == 0 for label in headers)
        assert all(left.x1 < right.x0 for left, right in zip(boxes, boxes[1:]))
        assert min(box.y0 for box in boxes) > ax.get_window_extent(renderer).y1
        assert ax.title.get_window_extent(renderer).y0 > max(box.y1 for box in boxes)
        row_height = ax.get_window_extent(renderer).height / 24
        col_width = ax.get_window_extent(renderer).width / 4
        assert all(
            label.get_window_extent(renderer).height < row_height
            and label.get_window_extent(renderer).width < col_width for label in ax.texts
        )
    assert_inside(fig, [ax.get_tightbbox(renderer) for ax in (*axes, *(bar.ax for bar in bars))])
    assert min_contrast >= 4.5
    record = save(fig, "ablation_horizontal", output)
    record.update({
        "palette": palette, "linear_color_limits_pp": color_limits, "width_mm": 190,
        "height_mm": 181, "dataset_order": names, "controls": CONTROLS, "checked_cells": 192,
        "minimum_text_background_contrast": min_contrast,
        "source_sha256": digest(REPORT / "per_dataset.csv"),
        "template": "integrated v02 Figure 2, four within-DOCL controls",
    })
    return record


def draw_cd(datasets, evidence, output):
    original = read_json(SUPPORT)
    methods = evidence["methods"]
    assert len(methods) == len(set(methods)) == 11
    fig, axes = plt.subplots(1, 2, figsize=(190 / 25.4, 82 / 25.4))
    fig.subplots_adjust(left=0.012, right=0.988, bottom=0.03, top=0.97, wspace=0.025)
    groups = {}
    for ax, metric, title in zip(axes, METRICS, TITLES, strict=True):
        statistic = evidence["statistics"][metric]
        ranks = statistic["mean_rank"]
        means = np.array([
            [original["statistics"][dataset][method][metric]["mean"] for method in methods]
            for dataset in datasets
        ])
        recomputed = np.array([
            [1 + np.sum(row > value + 1e-12)
             + (np.sum(np.abs(row - value) <= 1e-12) - 1) / 2 for value in row]
            for row in means
        ]).mean(axis=0)
        np.testing.assert_allclose(recomputed, [ranks[method] for method in methods], atol=1e-12, rtol=0)
        cd = statistic["CD"]
        assert abs(cd - 3.0816262141346544) < 1e-12
        ordered = sorted(methods, key=ranks.get)
        values = [ranks[method] for method in ordered]
        ax.set_xlim(-3.8, 15.8)
        ax.set_ylim(2.82, -0.78)
        ax.set_axis_off()
        ax.plot([1, 11], [0, 0], color="black", lw=0.8)
        for tick in range(1, 12):
            ax.plot([tick, tick], [0, -0.075], color="black", lw=0.6)
            ax.text(tick, -0.12, str(tick), ha="center", va="bottom", fontsize=8)
        ax.plot([1, 1 + cd], [-0.48, -0.48], color="#ff0000", lw=0.85)
        for endpoint in (1, 1 + cd):
            ax.plot([endpoint, endpoint], [-0.515, -0.445], color="#ff0000", lw=0.65)
        ax.text(1 + cd / 2, -0.58, f"CD = {cd:.4f}", ha="center", va="bottom",
                color="#ff0000", fontsize=8.5)
        candidates = [
            (i, max(j for j in range(i, len(values)) if values[j] - values[i] <= cd + 1e-12))
            for i in range(len(values))
        ]
        maximal = [
            (i, j) for i, j in candidates if j > i
            and not any(i >= a and j <= b and (i, j) != (a, b) for a, b in candidates)
        ]
        for level, (i, j) in enumerate(maximal):
            ax.plot([values[i], values[j]], [0.14 + level * 0.115] * 2, color="#ff0000", lw=0.85, zorder=3)
        groups[metric] = [ordered[i:j + 1] for i, j in maximal]
        for i, method in enumerate(ordered):
            if i < 6:
                y, edge, ink, align, text_x = 0.92 + i * 0.245, 0.30, "#0000ff", "right", 0.15
            else:
                y, edge, ink, align, text_x = 0.92 + (len(ordered) - 1 - i) * 0.245, 11.70, "#111111", "left", 11.85
            ax.plot([values[i], values[i], edge], [0, y, y], color=ink, lw=0.6, zorder=1)
            ax.text(text_x, y, method, ha=align, va="center", color=ink, fontsize=8.5)
        ax.text(6, 2.63, title, ha="center", va="center", fontsize=9)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    assert_inside(fig, [label.get_window_extent(renderer) for ax in axes for label in ax.texts])
    record = save(fig, "critical_difference", output)
    record.update({
        "mean_ranks": {metric: evidence["statistics"][metric]["mean_rank"] for metric in METRICS},
        "maximal_groups": groups, "width_mm": 190, "height_mm": 82,
        "source_sha256": digest(SUPPORT), "template": "integrated v02 Figure 3",
    })
    return record


def main():
    parser = argparse.ArgumentParser(description="Render the archived ablation and critical-difference figures.")
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    for font in ("Times New Roman", "Arial"):
        assert Path(findfont(FontProperties(family=font), fallback_to_default=False)).is_file()
    evidence = read_json(TABLES / "main_table_evidence.json")
    datasets = evidence["datasets"]
    assert len(datasets) == len(set(datasets)) == 24
    with mpl.rc_context(BASE_STYLE):
        ablation = draw_ablation(datasets, evidence["display_names"], output)
    with mpl.rc_context({**BASE_STYLE, "font.family": "Arial"}):
        critical_difference = draw_cd(datasets, evidence, output)
    manifest = output / "fig23_new24_v02style_20261108.json"
    assert not manifest.exists()
    manifest.write_text(json.dumps({
        "figure_2": ablation, "figure_3": critical_difference,
        "renderer_sha256": digest(Path(__file__)),
    }, indent=2) + "\n", encoding="utf-8")
    print(manifest)
    print(ablation["files"])
    print(critical_difference["files"])


if __name__ == "__main__":
    main()

