"""Supplementary figure with traced examples on HighRPD: annotated box (white) and hand tracing (colour) for two
linear-crack boxes, three interconnected-cracking boxes (outer network boundary, second tracing set when available)
and one pothole box. Examples are chosen near the 25th and 75th percentiles of the measured ratio of each class.
Output: figures/fig_trace_examples.pdf/.png"""
import os, json, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon as MPoly
from PIL import Image
plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'mathtext.fontset': 'stix', 'font.serif': ['STIXGeneral', 'DejaVu Serif'], 'pdf.fonttype': 42})

I1 = {i['id']: i for i in json.load(open('results/review1/trace_items.json'))['items']}
T1 = json.load(open('revision/verification/trace_results.json'))['results']; M1 = pd.read_csv('results/review1/trace_items_measured.csv')
two = os.path.exists('revision/verification/trace_results_2.json') and os.path.exists('results/review1/trace_items_2_measured.csv')
if two:
    I2 = {i['id']: i for i in json.load(open('results/review1/trace_items_2.json'))['items']}
    T2 = json.load(open('revision/verification/trace_results_2.json'))['results']; M2 = pd.read_csv('results/review1/trace_items_2_measured.csv')


def near(M, q):
    d = M[M.ratio.notna()]; t = np.percentile(d.ratio, q); return d.iloc[(d.ratio - t).abs().argsort().iloc[0]]


picks = [('Linear cracking', I1, T1, near(M1[M1.cls == 0], 25), 'length'), ('Linear cracking', I1, T1, near(M1[M1.cls == 0], 75), 'length')]
for q in (25, 50, 75):
    picks.append(('Interconnected cracking', I2, T2, near(M2, q), 'area') if two else ('Interconnected cracking', I1, T1, near(M1[M1.cls == 1], q), 'area'))
picks.append(('Pothole', I1, T1, near(M1[M1.cls == 2], 50), 'area'))
fig, axs = plt.subplots(2, 3, figsize=(7.2, 5.2))
for k, (ax, (nm, I, T, r, kind)) in enumerate(zip(axs.ravel(), picks)):
    it = I[r.id]; x0, y0, x1, y1 = it['crop']
    ax.imshow(Image.open(f'data/HighRPD/images/{it["stem"]}.jpg').convert('RGB').crop((x0, y0, x1, y1)))
    bx = it['box']; ax.add_patch(Rectangle((bx[0] - x0, bx[1] - y0), bx[2] - bx[0], bx[3] - bx[1], fill=False, ec='white', lw=1.4, ls=(0, (4, 2))))
    for sh in T[r.id]['shapes']:
        p = np.asarray(sh['pts'], float) - [x0, y0]
        if kind == 'length': ax.plot(p[:, 0], p[:, 1], color='#ff3b30', lw=1.6)
        elif len(p) > 2: ax.add_patch(MPoly(p, closed=True, fc=(0.18, 0.5, 1, 0.3), ec='#2f80ff', lw=1.2))
    lab = f'traced length / diagonal = {r.ratio:.2f}' if kind == 'length' else f'outlined area / box area = {r.ratio:.2f}'
    ax.set_title(f'({"abcdef"[k]}) {nm}\n{lab}', fontsize=7.5); ax.axis('off')
plt.tight_layout(); plt.savefig('figures/fig_trace_examples.pdf'); plt.savefig('figures/fig_trace_examples.png', dpi=200); plt.close()
print('written', 'second set' if two else 'first set only')
