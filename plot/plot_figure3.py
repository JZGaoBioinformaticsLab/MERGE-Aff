import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl

# ── Configuration ──────────────────────────────────────────────
script_dir = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(script_dir)
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "figure")
OTHER_MODELS_DIR = os.path.join(PROJECT_ROOT, "other_models")
if not os.path.isdir(OTHER_MODELS_DIR):
    OTHER_MODELS_DIR = os.path.join(PROJECT_ROOT, "other_model")

MODEL_DIRS = {
    "esm2":       "ESM2\n(MERGE-Aff)",
    "esm3":       "ESM3",
    "prott5":     "ProtT5",
    "esmc":       "ESM-C",
    "saprot":     "SaProt",
    "af3":        "AF3\nsingle",
}

# Which model to highlight in red (your model)
HIGHLIGHT_MODEL = "ESM2\n(MERGE-Aff)"

# Colors
COLOR_NORMAL    = "#7BAFD4"   # light steel blue
COLOR_HIGHLIGHT = "#E07B73"   # coral / salmon red


# ── Data Loading ───────────────────────────────────────────────
def load_results(model_dir, test_file):
    path = os.path.join(OTHER_MODELS_DIR, model_dir, test_file)
    return pd.read_csv(path)


def compute_metrics(df):
    """Return (PCC, MAE) from a results DataFrame."""
    pcc = np.corrcoef(df["dG"], df["predicted_dG"])[0, 1]
    mae = (df["dG"] - df["predicted_dG"]).abs().mean()
    return pcc, mae


def gather_all_metrics():
    """Gather PCC & MAE for every model × every test set."""
    records = []
    split_files = ("test1_results.csv", "test2_results.csv")
    counts = [len(pd.read_csv(os.path.join(PROJECT_ROOT, "result", filename))) for filename in split_files]
    test_sets = [f"Test set 1 ({counts[0]})", f"Test set 2 ({counts[1]})", f"Combined set ({sum(counts)})"]
    for folder, display_name in MODEL_DIRS.items():
        splits = [load_results(folder, filename) for filename in split_files]
        if [len(df) for df in splits] != counts:
            raise ValueError(f"Unexpected test set row counts for {display_name}")
        datasets = [*splits, pd.concat(splits, ignore_index=True)]
        for tag, df in zip(test_sets, datasets):
            if not np.isfinite(df[["dG", "predicted_dG"]]).to_numpy().all():
                raise ValueError(f"Non-finite predictions or labels for {display_name}: {tag}")
            pcc, mae = compute_metrics(df)
            records.append(dict(model=display_name, test_set=tag, PCC=pcc, MAE=mae))
    return pd.DataFrame(records), test_sets


# ── Plotting ───────────────────────────────────────────────────
def plot_bar_row(axes, data, metric, ylabel, test_sets, model_order, show_title=True):
    """Draw one row (1×3) of bar charts for a given metric."""
    for ax, ts in zip(axes, test_sets):
        sub = data[data["test_set"] == ts].set_index("model").reindex(model_order)
        vals = sub[metric].values
        colors = [COLOR_HIGHLIGHT if m == HIGHLIGHT_MODEL else COLOR_NORMAL
                  for m in model_order]

        x = np.arange(len(model_order))
        edge_colors = [COLOR_HIGHLIGHT if m == HIGHLIGHT_MODEL else COLOR_NORMAL
                       for m in model_order]
        ax.bar(x, vals, width=0.6, color=colors, alpha=0.8,
               edgecolor=edge_colors, linewidth=1.2)

        # Axes styling
        ax.set_xticks(x)
        ax.set_xticklabels(model_order, rotation=45, ha="right", fontsize=6, fontweight="bold")
        if show_title:
            ax.set_title(ts, fontsize=7, fontweight="bold", pad=6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="y", labelsize=6)
        for label in ax.get_yticklabels():
            label.set_fontweight("bold")
        ax.set_ylabel(ylabel if ax == axes[0] else "", fontsize=7, fontweight="bold")

        # y-axis range
        if metric == "PCC":
            ax.set_ylim(0.4, 0.8)
            ax.set_yticks(np.arange(0.4, 0.801, 0.05))
        else:
            ax.set_ylim(1.0, 1.8)
            ax.set_yticks(np.arange(1.0, 1.801, 0.2))
        ax.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter('%.2f'))

        # Value labels on top of each bar
        y_min, y_max = ax.get_ylim()
        y_offset = (y_max - y_min) * 0.02
        for xi, v, color in zip(x, vals, colors):
            if np.isnan(v):
                continue
            if v < y_min:
                # Keep values below the requested axis minimum visible.
                ax.plot(xi, y_min + y_offset / 2, marker='v', markersize=3,
                        color=color, linestyle='none', zorder=5)
                ax.text(xi, y_min + y_offset, f'{v:.3f}', ha='center', va='bottom',
                        fontsize=5, fontweight='bold')
            else:
                ax.text(xi, v + y_offset, f'{v:.3f}', ha='center', va='bottom',
                        fontsize=5, fontweight='bold')


def main():
    data, test_sets = gather_all_metrics()
    if data.empty:
        print("No data found. Make sure CSV files exist under each model folder.")
        return

    model_order = [v for v in MODEL_DIRS.values()]

    # ── Figure: 2 rows × 3 cols ──
    cm = 1 / 2.54  # cm → inch
    fig_w = 15.4 * cm
    fig_h = fig_w * 7.5 / 13

    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "axes.linewidth": 0.8,
        "figure.facecolor": "white",
    })

    fig, axes = plt.subplots(2, 3, figsize=(fig_w, fig_h), dpi=300)

    # Row 1: PCC bar chart
    plot_bar_row(axes[0], data, "PCC", "PCC", test_sets, model_order, show_title=True)

    # Row 2: MAE bar chart
    plot_bar_row(axes[1], data, "MAE", "MAE", test_sets, model_order, show_title=False)

    fig.tight_layout()
    fig.set_size_inches(fig_w, fig_h)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, "figure3.tiff")
    fig.savefig(out_path, dpi=1200, bbox_inches="tight", facecolor="white",
                pil_kwargs={"compression": "tiff_lzw"})
    print(f"Saved → {out_path}")
    plt.close()


if __name__ == "__main__":
    main()
