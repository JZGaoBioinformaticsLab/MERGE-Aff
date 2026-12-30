import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import MultipleLocator
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error

# === Paths (relative to the plot/ directory) ===
script_dir = os.path.dirname(os.path.abspath(__file__))
result_dir = os.path.join(script_dir, '..', 'result')
output_dir = os.path.abspath(os.path.join(script_dir, '..', 'figure'))
os.makedirs(output_dir, exist_ok=True)

def load_data(folder):
    dfs = []
    for fname in ['test1_results.csv', 'test2_results.csv']:
        df = pd.read_csv(os.path.join(folder, fname))
        if 'experimental_dG' in df.columns:
            df = df.rename(columns={'experimental_dG': 'dG'})
        df = df.dropna(subset=['dG', 'predicted_dG'])
        dfs.append(df)
    df1, df2 = dfs
    df_all = pd.concat([df1, df2], ignore_index=True)
    return df1, df2, df_all

def get_metrics(true, pred):
    pcc, pval = pearsonr(true, pred)
    mae = mean_absolute_error(true, pred)
    return pcc, pval, mae

# === Plot settings ===
cm = 1 / 2.54  # cm -> inch
fig_w = 15.4 * cm        # 固定横宽 15.4 cm
cell_w = fig_w / 3       # 每个子图宽度
fig_h = cell_w           # 每个子图正方形

plt.rcParams.update({
    'font.family': 'Arial',
    'font.size': 7,
    'axes.linewidth': 0.8,
    'xtick.major.width': 0.8,
    'ytick.major.width': 0.8,
    'xtick.labelsize': 7,
    'ytick.labelsize': 7,
})

n_rows = 1
n_cols = 3
col_labels = ['Test set 1', 'Test set 2', 'Combined set']

fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_w, fig_h))

df1, df2, df_all = load_data(result_dir)
datasets = [df1, df2, df_all]

for col_idx, (df, col_label) in enumerate(zip(datasets, col_labels)):
    ax = axes[col_idx]
    x = df['dG'].values
    y = df['predicted_dG'].values
    pcc, pval, mae = get_metrics(x, y)
    n = len(x)

    sns.regplot(x=x, y=y, ax=ax,
                scatter_kws={'s': 12, 'alpha': 0.75, 'edgecolors': 'black',
                             'linewidths': 0.3, 'zorder': 5,
                             'color': '#5B8DBE'},
                line_kws={'color': '#E8873A', 'linewidth': 1},
                ci=95, color='#E8873A')

    metrics_text = (f'PCC = {pcc:.3f}\n'
                    f'p = {pval:.2e}\n'
                    f'MAE = {mae:.3f}\n'
                    f'n = {n}')
    ax.text(0.97, 0.03, metrics_text, transform=ax.transAxes,
            ha='right', va='bottom', fontsize=5.5, fontweight='bold',
            zorder=10)

    ax.xaxis.set_major_locator(MultipleLocator(2.5))
    ax.yaxis.set_major_locator(MultipleLocator(2.5))
    ax.tick_params(axis='both', which='major', labelsize=7, pad=1)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontweight('bold')

    # 列标题
    ax.set_title(col_label, fontsize=7, fontweight='bold')

    # x 轴标签
    ax.set_xlabel(r'Experimental $\boldsymbol{\Delta G}$', fontsize=7, fontweight='bold')

    # y 轴标签：仅第一列
    if col_idx == 0:
        ax.set_ylabel(r'Predicted $\boldsymbol{\Delta G}$', fontsize=7, fontweight='bold')
    else:
        ax.set_ylabel('')

# 减少左右两侧留白，仅移动子图绝对位置
plt.subplots_adjust(left=0.08, right=0.99, top=0.92, bottom=0.16, wspace=0.22)

# 强制重设尺寸，防止布局调整修改
fig.set_size_inches(fig_w, fig_h)

save_path = os.path.join(output_dir, 'figure2.tiff')
plt.savefig(save_path, dpi=1200, facecolor='white',
            pil_kwargs={'compression': 'tiff_lzw'})
plt.close()

# 验证输出尺寸
from PIL import Image
img = Image.open(save_path)
w_px, h_px = img.size
print(f'Pixel: {w_px} x {h_px}')
print(f'At 1200 DPI → {w_px/1200*2.54:.2f} cm x {h_px/1200*2.54:.2f} cm')
print(f'Saved {save_path}')
print('Done.')
