"""Recompute and render the main-table ROC curves for seed 42 and scoring bank A."""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import string
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STYLES = {
    "DOCL_K04": ("DOCL", "#111111", "s"),
    "AE": ("AE", "#1f77b4", "o"),
    "DeepSVDD": ("DeepSVDD", "#ff7f0e", "v"),
    "DIF": ("DIF", "#2ca02c", "D"),
    "DAE": ("DAE", "#d62728", ">"),
    "DDPM": ("DDPM", "#9467bd", "d"),
    "DDAE-C": ("DDAE-C", "#8c564b", "P"),
    "VAE": ("VAE", "#7f7f7f", "^"),
    "DRL": ("DRL", "#17becf", "<"),
}
SEED = 42
BANK = "A"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def validate(condition, message):
    if not condition:
        raise ValueError(message)


def compute_curve(labels, scores):
    # Group tied scores as one threshold and keep every distinct threshold.
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    ends = np.r_[np.flatnonzero(np.diff(sorted_scores)), len(order) - 1]
    positives = labels.sum()
    tp = np.cumsum(labels[order], dtype=np.int64)[ends]
    fpr = np.r_[0, (ends + 1 - tp) / (len(order) - positives)]
    tpr = np.r_[0, tp / positives]
    return fpr, tpr


def build_source(study, paper, output):
    from sklearn.metrics import roc_auc_score, roc_curve

    evidence = read(paper / "evidence.json")
    datasets = evidence["main_datasets"]
    validate(len(datasets) == len(set(datasets)) == 24, "Main table must contain 24 datasets")
    validate(set(evidence["methods"]) == set(STYLES), "Main-table method panel differs")
    table = (paper / "main.tex").read_text(encoding="utf-8").split(r"\label{tab:datasets}", 1)[1].split(r"\end{table}", 1)[0]
    display_names = re.findall(r"^\s*([^&\n]+?)\s*&\s*[\d,]+\s*&[^\n]+\\\\\s*$", table, flags=re.M)
    validate(len(display_names) == 24, "Cannot bind the 24 names from the data table")

    selection_path = study / "decisions/user_restored_previous24_20261112.json"
    protocol_path = study / "protocol.json"
    closeout_path = study / "final_report/closeout.json"
    validate(digest(selection_path) == evidence["selection_sha256"], "Selection receipt differs")
    validate(digest(closeout_path) == evidence["data_closeout_sha256"], "Study closeout differs")
    selection, protocol, closeout = map(read, (selection_path, protocol_path, closeout_path))
    validate(set(datasets) == set(selection["selected"]), "Selected cohort differs")
    validate(selection["config"] == "DOCL_K04" and protocol["configs"]["DOCL_K04"] == evidence["K04"],
             "Main DOCL configuration differs")
    validate(digest(protocol_path) == closeout["protocol_sha256"], "Protocol hash differs")
    for name, expected in closeout["files"].items():
        validate(digest(study / "final_report" / name) == expected, f"Closeout output differs: {name}")

    audited_rows = [row for row in read(study / "final_report/all_search_per_seed_AB.json")
                    if row["seed"] == SEED and row["method"] in STYLES and row["dataset"] in datasets]
    audited = {(row["dataset"], row["method"]): row["metrics"][BANK]["ROC"] for row in audited_rows}
    validate(len(audited_rows) == len(audited) == 216, "Main-table seed/bank coverage differs")
    rows, audit_records = [], []
    for panel, (dataset, display_name) in enumerate(zip(datasets, display_names, strict=True)):
        data = protocol["inputs"][dataset]
        split = data["splits"][str(SEED)]
        split_path = Path(split["path"])
        validate(digest(split_path) == split["sha256"], f"Split hash differs: {dataset}")
        validate(digest(Path(data["data_path"])) == data["metadata"]["sha256"], f"Data hash differs: {dataset}")
        with np.load(split_path, allow_pickle=False) as z:
            ids, labels = z["test_indices"], z["test_labels"]
        validate(set(np.unique(labels)) == {0, 1} and np.unique(ids).size == len(ids),
                 f"Invalid test identifiers or binary labels: {dataset}")
        for method in STYLES:
            key = f"{method}__{dataset}__{SEED}"
            if method == "DOCL_K04":
                receipt_path = study / "runs" / method / f"{dataset}__{SEED}" / "receipt.json"
                receipt = read(receipt_path)
                validate(receipt["status"] == "COMPLETE_AUDITED" and
                         (receipt["dataset"], receipt["method"], receipt["seed"]) == (dataset, method, SEED) and
                         receipt["config"] == evidence["K04"] and receipt["protocol_sha256"] == closeout["protocol_sha256"] and
                         receipt["data_sha256"] == data["metadata"]["sha256"] and receipt["split_sha256"] == split["sha256"],
                         f"DOCL receipt identity differs: {key}")
            else:
                receipt_path = study / "reuse" / f"{key}.json"
                receipt = read(receipt_path)
                validate(receipt["status"] == "AUDITED_REUSE" and
                         (receipt["job"]["dataset"], receipt["job"]["method"], receipt["job"]["seed"]) == (dataset, method, SEED) and
                         digest(Path(receipt["receipt"])) == receipt["receipt_sha256"],
                         f"Reused receipt identity differs: {key}")
            scores_path = Path(receipt["score_path"])
            validate(digest(scores_path) == receipt["score_sha256"], f"Raw score hash differs: {key}")
            with np.load(scores_path, allow_pickle=False) as z:
                score_key = next(k for k in (f"R_{BANK}", f"scores_{BANK}", "scores") if k in z)
                scores = z[score_key]
                validate(np.array_equal(z["labels"], labels) and np.array_equal(z["test_indices"], ids),
                         f"Raw score test IDs or labels differ: {key}")
            validate(scores.shape == labels.shape and np.isfinite(scores).all(), f"Invalid raw scores: {key}")
            fpr, tpr = compute_curve(labels, scores)
            auc = float(np.trapezoid(tpr, fpr))
            xf, yf, _ = roc_curve(labels, scores, drop_intermediate=False)
            validate(np.array_equal(fpr, xf) and np.array_equal(tpr, yf), f"ROC vertices differ: {key}")
            error = max(abs(auc - value) for value in
                        (float(roc_auc_score(labels, scores)), receipt["metrics"][BANK]["ROC"], audited[dataset, method]))
            validate(error < 1e-12, f"ROC-AUC differs: {key}")
            rows.extend((panel, dataset, display_name, method, i, float(x), float(y))
                        for i, (x, y) in enumerate(zip(fpr, tpr, strict=True)))
            audit_records.append(dict(dataset=dataset, method=method, score_key=score_key,
                                      score_sha256=receipt["score_sha256"], receipt_sha256=digest(receipt_path),
                                      split_sha256=split["sha256"], rows=len(labels), vertices=len(fpr),
                                      roc_auc=auc, absolute_error=error))
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("panel", "dataset", "display_name", "method", "vertex", "fpr", "tpr"))
        writer.writerows(rows)
    audit = dict(status="PASS", seed=SEED, scoring_bank=BANK, datasets=24, methods=9,
                 curves=len(audit_records), plotted_vertices=len(rows), selection_sha256=digest(selection_path),
                 protocol_sha256=digest(protocol_path), study_closeout_sha256=digest(closeout_path),
                 csv_sha256=digest(output), maximum_auc_absolute_error=max(r["absolute_error"] for r in audit_records),
                 records=audit_records)
    output.with_suffix(".audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")


def render(source, output, figure_skill):
    with source.open(newline="", encoding="utf-8") as f:
        panels = {}
        for row in csv.DictReader(f):
            title, curves = panels.setdefault(int(row["panel"]), (row["display_name"], {}))
            validate(title == row["display_name"], "Inconsistent panel labels")
            curve = curves.setdefault(row["method"], [])
            validate(len(curve) == int(row["vertex"]), "Unordered ROC vertices")
            curve.append((float(row["fpr"]), float(row["tpr"])))

    validate(set(panels) == set(range(24)), "Expected a 24-panel ROC figure")
    mpl.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                         "pdf.fonttype": 42, "font.size": 5.4, "axes.linewidth": .6,
                         "xtick.direction": "out", "ytick.direction": "out",
                         "path.simplify": False, "axes.unicode_minus": False})
    fig, axes = plt.subplots(6, 4, figsize=(170 / 25.4, 192 / 25.4))
    fig.subplots_adjust(left=.038, right=.987, bottom=.039, top=.985, wspace=.225, hspace=.38)
    ticks = (0, 20, 40, 60, 80, 100)
    for index, ax in enumerate(axes.flat):
        name, curves = panels[index]
        validate(set(curves) == set(STYLES), f"Missing or extra methods for {name}")
        artists = {}
        for method in (*list(STYLES)[1:], "DOCL_K04"):
            label, color, marker = STYLES[method]
            xy = 100 * np.array(curves[method])
            validate(np.all(np.diff(xy, axis=0) >= 0) and np.array_equal(xy[0], (0, 0))
                     and np.array_equal(xy[-1], (100, 100)), f"Invalid ROC geometry for {name}/{method}")
            # Plot every vertex. Markers sample points along the drawn line for legibility.
            arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
            marks = np.unique(np.searchsorted(arc, np.linspace(0, arc[-1], 9))).tolist()
            is_docl = method == "DOCL_K04"
            artists[method], = ax.plot(*xy.T, color=color, marker=marker, markersize=1.45 if is_docl else 1.25,
                                      markevery=marks, linewidth=.89 if is_docl else .59, markeredgewidth=0,
                                      label=label, zorder=5 if is_docl else 3)
        ax.set(xlim=(0, 100), ylim=(0, 100), xticks=ticks, yticks=ticks)
        ax.tick_params(labelsize=5.4, length=1.5, width=.44, pad=1.2)
        ax.grid(True, color="#c5c5c5", linewidth=.38)
        ax.set_axisbelow(True)
        legend = ax.legend(handles=[artists[m] for m in STYLES], loc="lower center", ncols=3,
                           fontsize=5.3, columnspacing=.68, handletextpad=.23, handlelength=1.16,
                           labelspacing=.17, borderpad=.23, borderaxespad=.30, markerscale=1.15,
                           frameon=True, facecolor="white", edgecolor="#cccccc", framealpha=.81,
                           fancybox=False)
        legend.get_frame().set_linewidth(.28)
        ax.set_xlabel(f"({string.ascii_lowercase[index]}) {name}", labelpad=2, fontsize=7.6, fontweight="bold")

    if figure_skill is not None:
        sys.path.insert(0, str(figure_skill / "scripts"))
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(fig, panel_ids=list(string.ascii_lowercase[:24]),
                                           json_out=source.with_suffix(".alignment.json"), strict=True)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in axes.flat:
        panel = ax.get_tightbbox(renderer)
        area = ax.get_window_extent(renderer)
        legend = ax.get_legend().get_window_extent(renderer)
        validate(fig.bbox.contains(*panel.p0) and fig.bbox.contains(*panel.p1), "Clipped panel")
        validate(area.contains(*legend.p0) and area.contains(*legend.p1), "Legend outside plot area")
    fig.savefig(output.with_suffix(".pdf"))
    fig.savefig(output.with_suffix(".png"), dpi=600)
    if figure_skill is not None:
        fig.savefig(source.with_suffix(".preview.png"), dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--figure-skill", type=Path)
    parser.add_argument("--study", type=Path)
    parser.add_argument("--paper", type=Path)
    args = parser.parse_args()
    if args.study is not None:
        validate(args.paper is not None, "Recomputation requires the base paper's evidence and dataset table")
        build_source(args.study, args.paper, args.source)
    render(args.source, args.output, args.figure_skill)


if __name__ == "__main__":
    main()
