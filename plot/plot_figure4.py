"""Combined Figure 4: structural scores versus MERGE-Aff absolute affinity error.

A: selected AF3 ranking score; B: experimental-target-normalized TM-score.
Each subfigure contains Test1 (75), Test2 (71), and Combined (146) panels.
Regressions, 95% bootstrap confidence intervals, and Pearson statistics are
recomputed from the original CSVs, rather than joining raster images.

Run from any directory:
    python /path/to/STAPLE/plot/plot_figure4.py

Dependencies: numpy, pandas, scipy, matplotlib (>=3.6), seaborn.
Output: STAPLE/figure/figure4.tiff (1200 dpi, LZW lossless compression).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import pearsonr


PLOT_DIR = Path(__file__).resolve().parent
FIGURE_DIR = PLOT_DIR.parent / "figure"
RESULT_DIR = PLOT_DIR.parent / "result"
SPLITS = {"test1": 75, "test2": 71}
KEYS = ["dataset", "id", "pdb", "structure_file"]


def load_data(score_file, score):
    predictions = []
    for split, count in SPLITS.items():
        frame = pd.read_csv(RESULT_DIR / f"{split}_af3_results.csv")
        if len(frame) != count or not frame["dataset"].eq(split).all():
            raise ValueError(f"Unexpected prediction rows in {split}")
        if not frame["pdb_path"].str.startswith(f"AF3_PDB/{split}/").all():
            raise ValueError(f"Unexpected AF3 paths in {split}")
        frame["structure_file"] = frame["pdb_path"].str.removeprefix("AF3_PDB/")
        frame["absolute_error"] = (frame["predicted_dG"] - frame["dG"]).abs()
        predictions.append(frame[[*KEYS, "absolute_error"]])
    predictions = pd.concat(predictions, ignore_index=True)
    scores = pd.read_csv(RESULT_DIR / score_file)
    if len(scores) != len(predictions):
        raise ValueError(f"Expected {len(predictions)} structure scores in {score_file}")
    merged = predictions.merge(scores[[*KEYS, score]], on=KEYS, how="left", validate="one_to_one")
    if not np.isfinite(merged[[score, "absolute_error"]].to_numpy()).all():
        raise ValueError(f"Missing or non-finite values after matching {score_file}")
    return merged


def draw_structure_error_panels(axes, data, score, *, annotation_x=0.04):
    """Draw the three test-set panels on supplied axes, preserving the analysis."""
    datasets = [data[data["dataset"] == split] for split in SPLITS] + [data]
    titles = ("Test set 1", "Test set 2", "Combined set")
    span = data[score].max() - data[score].min()
    pad = 0.04 * span

    for ax, subset, title in zip(axes, datasets, titles):
        x, y = subset[score], subset["absolute_error"]
        pcc, p = pearsonr(x, y)
        sns.regplot(
            x=x, y=y, ax=ax, seed=42, ci=95, color="#E8873A",
            scatter_kws={"s": 12, "alpha": 0.75, "edgecolors": "black",
                         "linewidths": 0.3, "color": "#5B8DBE"},
            line_kws={"linewidth": 1},
        )
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.tick_params(labelsize=7, pad=1)
        ax.text(
            annotation_x, 0.95, f"PCC = {pcc:.3f}\np = {p:.2e}\nn = {len(subset)}",
            transform=ax.transAxes, ha="left", va="top", fontsize=6, fontweight="bold",
        )
        print(f"{title}: n={len(subset)}, PCC={pcc:.9f}, p={p:.9g}")
    axes[0].set_xlim(data[score].min() - pad, data[score].max() + pad)
    axes[0].set_ylim(0, 1.08 * data["absolute_error"].max())


def main():
    ranking = load_data("af3_ranking_scores.csv", "ranking_score")
    tm_score = load_data("af3_tm_scores.csv", "tm_target")
    if not ranking[[*KEYS, "absolute_error"]].equals(
        tm_score[[*KEYS, "absolute_error"]]
    ):
        raise ValueError("Subfigures A and B must use identical samples and errors")

    plt.rcParams.update({
        "font.family": "Arial", "font.size": 7, "axes.linewidth": 0.8,
    })
    fig = plt.figure(figsize=(15.4 / 2.54, 11.2 / 2.54), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.02, hspace=0.0)
    subfigures = fig.subfigures(2, 1, hspace=0.0)
    specifications = [
        ("A", ranking, "ranking_score", "AF3 ranking score"),
        ("B", tm_score, "tm_target", "TM-score (experimental target)"),
    ]
    for subfig, (label, data, score, xlabel) in zip(
        subfigures, specifications
    ):
        axes = subfig.subplots(1, 3, sharex=True, sharey=True)
        print(f"Subfigure {label}: {xlabel}")
        draw_structure_error_panels(axes, data, score)
        subfig.suptitle(label, x=0.01, ha="left", fontsize=11, fontweight="bold")
        subfig.supxlabel(xlabel, fontsize=7, fontweight="bold")
        subfig.supylabel(
            "Absolute prediction error\n(kcal/mol)", fontsize=7, fontweight="bold",
            multialignment="center",
        )

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    target = FIGURE_DIR / "figure4.tiff"
    fig.savefig(target, dpi=1200, facecolor="white",
                pil_kwargs={"compression": "tiff_lzw"})
    print(f"Saved {target}")
    plt.close(fig)


if __name__ == "__main__":
    main()
