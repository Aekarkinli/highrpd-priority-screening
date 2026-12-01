"""Figures for the separation of evaluation-set differences from overlap-related optimism and for the contribution of
error types to the priority ranking.
Inputs: results/revision/leakage_contrast.json, results/review1/error_types.json, tables of detection accuracy
(values below are the test-set means of the frame-separated and stretch-separated models).
Outputs: figures/fig_leakage.{pdf,png}, figures/fig_error_types.{pdf,png}"""
import json, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'font.serif': ['STIXGeneral', 'DejaVu Serif'], 'mathtext.fontset': 'stix',
                     'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.unicode_minus': True})
BLUE, ORANGE, GREEN, PURPLE = '#2b6cb0', '#c05621', '#2f855a', '#805ad5'

# own test sets: AP50 of the frame-separated and stretch-separated models (Table of detection accuracy)
ap = lambda tag: float(np.mean([json.load(open(f'results/runs/{tag}_s{sd}/summary.json'))['det']['map50'] for sd in (42, 123, 3407)]))
OWN = {d: (ap(f'{d}_source'), ap(f'{d}_stretch')) for d in ('y11s', 'y8s')}
L = json.load(open('results/revision/leakage_contrast.json')); NT = L['n_tiles']
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw=dict(wspace=0.45))
for a, det, name in [(ax[0], 'y11s', 'YOLO11s'), (ax[1], 'y8s', 'YOLOv8s')]:
    fs, ss = OWN[det]; cf = L[f'{det}_source']['map50']; cs = L[f'{det}_stretch']['map50']
    rows = [('Each model on its\nown test set', fs, ss, None), (f'Both models on the\nsame {NT} tiles', cf[0], cs[0], (cf[1], cs[1]))]
    for i, (lab, f, s, e) in enumerate(rows):
        y = 1 - i
        a.plot([s, f], [y, y], color='0.75', lw=2, zorder=1)
        a.errorbar(f, y, xerr=None if e is None else e[0], fmt='o', color=ORANGE, ms=7, zorder=3, label='Frame-separated training' if i == 0 else None)
        a.errorbar(s, y, xerr=None if e is None else e[1], fmt='s', color=BLUE, ms=7, zorder=3, label='Stretch-separated training' if i == 0 else None)
        a.text((f + s) / 2, y + 0.13, f'gap {f - s:.3f}', ha='center', fontsize=7.5)
    if det == 'y11s':
        m = L['y11s_sourcematched']['map50']
        a.errorbar(m[0], -0.35, xerr=m[1], fmt='D', color=GREEN, ms=6, label='Frame-separated, matched size and classes')
        a.plot([cs[0], m[0]], [-0.35, -0.35], color='0.85', lw=2, zorder=0)
    a.set_yticks([1, 0] + ([-0.35] if det == 'y11s' else [])); a.set_yticklabels([r[0] for r in rows] + ([f'Matched control on\nthe same {NT} tiles'] if det == 'y11s' else []))
    a.set_xlim(0.18, 0.34); a.set_ylim(-0.6, 1.4); a.set_xlabel('AP$_{50}$'); a.set_title(name, fontsize=8.5, loc='left')
    a.tick_params(axis='y', length=0)
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.2), fontsize=7.5)
fig.savefig('figures/fig_leakage.pdf', bbox_inches='tight'); fig.savefig('figures/fig_leakage.png', dpi=200, bbox_inches='tight'); plt.close(fig)

# error types
E = json.load(open('results/review1/error_types.json'))['y11s']
T = [('missed', 'Missed distress'), ('false', 'False detections'), ('class', 'Class confusion'), ('extent', 'Box extent')]
M = [('frame_rho', 'Frame rank correlation'), ('tile_rho', 'Tile rank correlation'), ('frame_top10_recall', 'Recall of top 10 % frames'), ('frame_crit_recall', 'Recall of Critical frames')]
fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.3), sharey=True, gridspec_kw=dict(wspace=0.12))
y = np.arange(len(T))[::-1]
for a, (m, ml) in zip(ax, M):
    sh = [E[t]['shapley'][m][0] for t, _ in T]; sd = [E[t]['shapley'][m][1] for t, _ in T]; al = [E[t]['alone'][m][0] for t, _ in T]
    a.barh(y, sh, xerr=sd, color=[BLUE, ORANGE, GREEN, PURPLE], height=0.6, error_kw=dict(lw=0.8, capsize=2))
    a.scatter(al, y, marker='|', s=120, color='k', zorder=3, label='Corrected alone')
    a.axvline(0, color='0.4', lw=0.6); a.set_title(ml, fontsize=7.5)
    a.text(0.98, 0.02, f'baseline {E["baseline"][m][0]:.2f}', transform=a.transAxes, ha='right', fontsize=6.5, color='0.35')
    a.tick_params(labelsize=7)
ax[0].set_yticks(y); ax[0].set_yticklabels([t[1] for t in T])
fig.supxlabel('Change of the measure when the error type is corrected', fontsize=7.5, y=-0.06)
fig.savefig('figures/fig_error_types.pdf', bbox_inches='tight'); fig.savefig('figures/fig_error_types.png', dpi=200, bbox_inches='tight')
