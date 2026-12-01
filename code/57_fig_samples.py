"""Supplementary Figure S1 with the pavement-engineering class names, from the code of code/13_figures_revised.py.
Revised figures for the manuscript (colour-blind-safe class colours, haloed boxes, tighter section maps,
density scatter and annotated confusion matrix). Regenerates fig_samples, fig_section_map_gt, fig_error_propagation,
fig_section_map and fig_examples."""
import sys, json, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.patches as mp, matplotlib.patheffects as pe
from PIL import Image
sys.path.insert(0, 'code'); from inventory import *
plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'axes.linewidth': 0.6, 'figure.dpi': 300, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'mathtext.fontset': 'stix', 'font.serif': ['STIXGeneral', 'DejaVu Serif']})
COL = {0: '#0072B2', 1: '#D55E00', 2: '#009E73'}; NAME = {0: 'linear cracking', 1: 'interconnected cracking', 2: 'pothole'}; TAG = {0: 'linear', 1: 'interconnected', 2: 'pothole'}   # Okabe-Ito palette
BC = {'Low': '#dddddd', 'Moderate': '#fdd49e', 'High': '#fc8d59', 'Critical': '#b30000'}; BL = list(BC)
HALO = [pe.Stroke(linewidth=3.2, foreground='white'), pe.Normal()]
RUN = 'y11s_source_s42'
df = pd.read_csv('results/tiles_gt_inventory.csv')


def draw_box(ax, b, color, lw=1.8, ls='-', halo=True):
    c, x, y, w, h = b[:5]
    r = mp.Rectangle(((x - w / 2) * 640, (y - h / 2) * 640), w * 640, h * 640, fill=False, ec=color, lw=lw, ls=ls)
    if halo: r.set_path_effects(HALO)
    ax.add_patch(r)


def tag(ax, text, xy, color):
    ax.text(xy[0] + 3, xy[1] + 3, text, fontsize=5.5, color='white', va='top', ha='left', bbox=dict(boxstyle='round,pad=0.15', fc=color, ec='none', alpha=0.9))


# ---------- Fig: sample tiles (2 x 3, annotation examples chosen to cover the classes and their combinations)
picks = [df[(df.N_line > 0) & (df.N_block == 0) & (df.N_pit == 0) & (df.N_line <= 3)].sample(1, random_state=3).stem.iloc[0],
         df[(df.N_line == 0) & (df.N_block > 0) & (df.N_pit == 0)].sample(1, random_state=4).stem.iloc[0],
         df[(df.N_pit >= 2) & (df.A_pit < 0.04) & (df.N_line == 0) & (df.N_block == 0)].sample(1, random_state=9).stem.iloc[0],
         df[(df.N_line >= 4) & (df.N_block == 0)].sample(1, random_state=7).stem.iloc[0],
         df[(df.C_multi == 1) & (df.N_pit == 0)].sample(1, random_state=10).stem.iloc[0],
         df[(df.C_multi == 1) & (df.N_pit > 0)].sample(1, random_state=6).stem.iloc[0]]
fig, axs = plt.subplots(2, 3, figsize=(7.2, 5.0))
for k, (ax, st) in enumerate(zip(axs.ravel(), picks)):
    ax.imshow(Image.open(f'data/HighRPD/images/{st}.jpg'))
    for b in read_yolo_txt(f'data/HighRPD/labels/{st}.txt'):
        draw_box(ax, b, COL[b[0]]); tag(ax, TAG[b[0]], ((b[1] - b[3] / 2) * 640, (b[2] - b[4] / 2) * 640), COL[b[0]])
    r = df[df.stem == st].iloc[0]
    ax.set_title(f'({"abcdef"[k]}) score {r.VMPS:.0f}, {r.priority}', fontsize=7.5); ax.axis('off')
h = [mp.Patch(fc='none', ec=COL[c], lw=1.8, label=NAME[c]) for c in COL]
fig.legend(handles=h, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0))
plt.tight_layout(rect=(0, 0.03, 1, 1)); plt.savefig('figures/fig_samples.pdf'); plt.savefig('figures/fig_samples.png', dpi=200); plt.close()
