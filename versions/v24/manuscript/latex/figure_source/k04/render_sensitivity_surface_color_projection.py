"""Draw audited 8-by-7 sensitivity data as faceted surfaces with softly coloured floor projections."""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, SymLogNorm
from matplotlib.ticker import MaxNLocator
import numpy as np
from PIL import Image

ANCHOR = (.1, .25)
OUTPUT_DIRECTORY = Path("D:/DOCL/DOCL_Paper/04_figures")
GRID_ARM = re.compile(r"l([\d.]+)_c([\d.]+)")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load_grid(root):
    report = root / "final_report"
    audit = json.loads((report / "closeout.json").read_text(encoding="utf-8-sig"))
    assert audit["status"] == "COMPLETE_AUDITED", audit["status"]
    protocol_path = root / "protocol.json"
    assert digest(protocol_path) == audit.get("grid_protocol_sha256", audit.get("protocol_sha256"))
    protocol = json.loads(protocol_path.read_text(encoding="utf-8-sig"))
    for name, expected in audit["files_sha256"].items():
        assert digest(report / name) == expected, name

    lambdas, margins = protocol["lambdas"], protocol["margins"]
    expected_pairs = set(product(lambdas, margins))
    assert (len(lambdas), len(margins)) == (8, 7) and ANCHOR in expected_pairs
    earlier_cohort = "grid_protocol_sha256" in audit
    names = dict(protocol.get("display_names", {}))
    if not earlier_cohort:
        evidence = next((root.parent / "IJAR_Paper_Writing").glob("11_*")) / "work/manuscript_figure_revision_v22/editable_source/main.tex"
        table = evidence.read_text(encoding="utf-8").split(r"\label{tab:datasets}", 1)[1].split(r"\end{table}", 1)[0]
        display_labels = re.findall(r"^\s*([^&\n]+?)\s*&[^\n]+\\\\\s*$", table, flags=re.M)
        display_labels = [n.strip() for n in display_labels if n.strip() not in {"Dataset", "Datasets"}]
        # Paper order is only used if the paper's dataset list and labels are aligned.
        paper = json.loads(evidence.with_name("evidence.json").read_text(encoding="utf-8"))
        if len(display_labels) == 24 and set(paper["main_datasets"]) == set(protocol["datasets"]):
            names = dict(zip(paper["main_datasets"], display_labels, strict=True))

    scores = defaultdict(dict)
    with (report / "per_dataset.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            dataset = row["dataset"]
            if earlier_cohort:
                pair = float(row["lambda"]), float(row["c"])
            elif row["arm"] == "uniform":
                pair = ANCHOR
            elif match := GRID_ARM.fullmatch(row["arm"]):
                pair = tuple(map(float, match.groups()))
            else:
                continue
            roc = float(row["ROC"])
            assert np.isfinite(roc) and 0 <= roc <= 100 and pair not in scores[dataset]
            scores[dataset][pair] = roc
    assert len(scores) == 24 and set(scores) == set(protocol["datasets"])
    assert all(set(values) == expected_pairs for values in scores.values())
    return lambdas, margins, names, scores, earlier_cohort, audit


def render(lambdas, margins, names, scores, output, earlier_cohort):
    palette = LinearSegmentedColormap.from_list("teal-gold", ["#086b77", "#faf4e6", "#bc761e"])
    extent = max(abs(roc - values[ANCHOR]) for values in scores.values() for roc in values.values())
    norm = SymLogNorm(linthresh=.25, vmin=-extent, vmax=extent, base=10)
    xpos = np.log10(lambdas)
    xx, yy = np.meshgrid(xpos, margins)
    with plt.rc_context({"font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 8}):
        fig = plt.figure(figsize=(8.65, 10.5), facecolor="white")
        grid = fig.add_gridspec(6, 4, left=.025, right=.977, bottom=.107, top=.956, wspace=.05, hspace=.18)
        cohort = "Earlier 24 selected datasets" if earlier_cohort else "Main-table 24 selected datasets"
        fig.text(.034,.987,"Parameter sensitivity",fontsize=14,fontweight="bold",va="top")
        fig.text(.034,.967,cohort+"  •  Height: AUC-ROC (%)  •  Floor: pale colour projection",fontsize=8.6,va="top",color="#465159")
        for index,dataset in enumerate(sorted(scores,key=lambda d:names.get(d,d).casefold())):
            cell=grid[index//4,index%4]
            ax=fig.add_subplot(cell,projection="3d",proj_type="ortho",computed_zorder=False)
            values=scores[dataset]
            zz=np.array([[values[l,c] for l in lambdas] for c in margins])
            delta=zz-values[ANCHOR]
            span=max(np.ptp(zz),.08)
            floor=max(0,float(zz.min()-.42*span))
            top=min(100,float(zz.max()+.10*span))
            # Each vertex is measured. Face colours use the four surrounding vertices.
            face_delta=(delta[:-1,:-1]+delta[1:,:-1]+delta[:-1,1:]+delta[1:,1:])/4
            fine_x = np.linspace(xpos[0], xpos[-1], 49)
            fine_y = np.linspace(margins[0], margins[-1], 43)
            fx, fy = np.meshgrid(fine_x, fine_y)
            xmid = (fine_x[:-1] + fine_x[1:]) / 2
            ymid = (fine_y[:-1] + fine_y[1:]) / 2
            horizontal = np.array([np.interp(xmid, xpos, row) for row in delta])
            floor_delta = np.array([np.interp(ymid, margins, column) for column in horizontal.T]).T
            floor_colors = palette(norm(floor_delta))
            floor_colors[..., :3] = .48 * floor_colors[..., :3] + .52 * np.array([.947,.969,.985])
            ax.plot_surface(fx, fy, np.full_like(fx, floor), facecolors=floor_colors,
                            rcount=len(fine_y), ccount=len(fine_x), shade=False,
                            linewidth=0, antialiased=False, zorder=1)
            ax.plot_surface(xx,yy,zz,rcount=len(margins),ccount=len(lambdas),
                            facecolors=palette(norm(face_delta)),shade=False,
                            linewidth=.28,antialiased=True,zorder=3)
            ax.plot_wireframe(xx, yy, zz + .001*span, rstride=1, cstride=1,
                              color="#233c4a", alpha=.22, linewidth=.3, zorder=4)
            ax.set(xlim=(xpos[0]-.08,xpos[-1]+.08),ylim=(margins[0]-.018,margins[-1]+.025),zlim=(floor,top))
            zticks=MaxNLocator(nbins=3).tick_values(floor,top)
            ax.set_zticks([v for v in zticks if floor<=v<=top])
            ax.set_xticks(xpos,[f"{x:g}".removeprefix("0") for x in lambdas])
            displayed_margins=[margins[0],.25,.5,.75,margins[-1]]
            ax.set_yticks(displayed_margins,[f"{x:g}".removeprefix("0") for x in displayed_margins])
            ax.get_xticklabels()[lambdas.index(ANCHOR[0])].set_fontweight("bold")
            ax.get_yticklabels()[displayed_margins.index(ANCHOR[1])].set_fontweight("bold")
            ax.set_xlabel(r"$\lambda$",labelpad=-8,fontsize=8)
            ax.set_ylabel(r"$c$",labelpad=-8,fontsize=8)
            for axis in "xy":
                ax.tick_params(axis=axis,labelsize=5.8,pad=-3.9)
            ax.tick_params(axis="z",labelsize=6.5,pad=-1.3)
            ax.view_init(elev=29,azim=-59)
            ax.set_box_aspect((1.55,1.12,.87),zoom=1.15)
            for axis in (ax.xaxis,ax.yaxis,ax.zaxis):
                axis.pane.fill=False
                axis.pane.set_edgecolor("#c4c9cb")
                axis._axinfo["grid"].update(linewidth=.35,color="#c8cdd0")
            bounds=cell.get_position(fig)
            name=names.get(dataset,dataset.removeprefix("old__").replace("_"," "))
            fig.text((bounds.x0+bounds.x1)/2,bounds.y0-.008,f"({chr(97+index)}) {name}",
                     ha="center",va="top",fontsize=8.7,fontweight="bold")

        color_axis=fig.add_axes([.265,.047,.47,.014])
        ticks=[t for t in (-6,-3,-1,-.25,0,.25,1,3,6) if abs(t)<extent]
        bar=fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm,cmap=palette),
                         cax=color_axis,orientation="horizontal",ticks=ticks)
        bar.set_ticklabels([f"{t:g}" for t in ticks])
        bar.outline.set_linewidth(.5)
        bar.ax.tick_params(labelsize=7,length=2,pad=2)
        bar.set_label(r"$\Delta$ AUC-ROC vs. $(\lambda,c)=(0.10,0.25)$ (pp, symlog)",fontsize=8,labelpad=2)
        fig.savefig(output,dpi=600)
        plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--preview",type=Path)
    args=parser.parse_args()
    assert args.output.parent.resolve()==OUTPUT_DIRECTORY.resolve()
    if args.output.exists():
        raise FileExistsError(args.output)
    lambdas,margins,names,scores,earlier,audit=load_grid(args.study)
    render(lambdas,margins,names,scores,args.output,earlier)
    with Image.open(args.output) as image:
        print(f"{args.output} | {image.size} | {image.info.get('dpi')} | 24 datasets, 1344 measured vertices")
        if args.preview:
            preview=image.copy()
            preview.thumbnail((1350,1650),Image.Resampling.LANCZOS)
            preview.save(args.preview)
    print("Figure SHA256",digest(args.output))
    print("Source closeout SHA256",digest(args.study/"final_report/closeout.json"))


if __name__=="__main__":
    main()
