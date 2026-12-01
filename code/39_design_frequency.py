"""Stability of the highest-priority frames across the score designs of code/25_score_robustness.py.
For the base design and the 16 variants, the reference frame scores (annotations) and the detection-based frame scores
(YOLO11s, mean of the three seed scores) are computed on the 83 test frames. For every frame the share of designs in
which it is among the top 10 % (8 frames) and in the Critical band, its median rank and its rank range are recorded,
separately for reference and detections. Frames in the reference top 10 % under at least 80 % of the designs form the
consistently selected set.
Outputs: results/review1/design_frequency.csv, results/review1/design_frequency.json, figures/fig_design_frequency.pdf"""
import sys, re, json, numpy as np, pandas as pd
from importlib import import_module
sys.path.insert(0, 'code'); from inventory import WEIGHTS, read_yolo_txt
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'font.serif': ['STIXGeneral', 'DejaVu Serif'], 'mathtext.fontset': 'stix',
                     'pdf.fonttype': 42, 'ps.fonttype': 42})
from scipy.stats import rankdata
RA = import_module('18_revision_analyses')

GT = pd.read_csv('results/tiles_gt_inventory.csv'); blocks = pd.read_csv('results/stretch_blocks.csv').set_index('src')
TR = GT[GT.split_stretch == 'train']; TE = GT[GT.split_stretch == 'test'].reset_index(drop=True)
stems = list(TE.stem); src = TE.src.values
T = json.load(open('results/revision/y11s_stretch/revision.json'))['t_sel']
COMP = ['L_line', 'A_block', 'A_pit', 'N_pit']


def raw(F, ref, w): return sum(w[k] * np.minimum(F[k].values / ref[k], 1.0) for k in COMP) + w['C_multi'] * F['C_multi'].values


def fit(F, w, q):
    ref = {k: float(np.percentile(F[k][F[k] > 0], q)) for k in COMP}; ref['P_raw'] = float(np.percentile(raw(F, ref, w), q)); return ref


def tile_score(F, ref, w): return 100 * np.minimum(raw(F, ref, w) / ref['P_raw'], 1.0)


def frames(s, lim, a):
    g = pd.DataFrame(dict(s=s, src=src)).groupby('src', sort=True).s
    return a[0] * g.mean() + a[1] * g.apply(lambda x: np.percentile(x, 90)) + a[2] * 100 * g.apply(lambda x: np.mean(x >= lim[-1]))


Fg = RA.features({s: [b + (1.0,) for b in read_yolo_txt(f'data/HighRPD/labels/{s}.txt')] for s in stems}, stems)
Fp = [RA.features(RA.predict_cache(f'y11s_stretch_s{s}', [], '', 'highrpd', '0'), stems, T) for s in (42, 123, 3407)]
BASE = dict(w=dict(WEIGHTS), q=95, a=(0.4, 0.4, 0.2), lim=[25, 50, 75])
V = {'Base design': {}, 'Equal score-term weights': dict(w=dict(L_line=1, A_block=1, A_pit=1, N_pit=1, C_multi=1)),
     'No multi-class term': dict(w={**WEIGHTS, 'C_multi': 0}), 'Pit area only': dict(w={**WEIGHTS, 'N_pit': 0}),
     'Pit count only': dict(w={**WEIGHTS, 'A_pit': 0}), 'Pit weights halved': dict(w={**WEIGHTS, 'A_pit': 1.25, 'N_pit': 0.25}),
     'Without line cracks': dict(w={**WEIGHTS, 'L_line': 0}), 'Without block cracks': dict(w={**WEIGHTS, 'A_block': 0}),
     'Without pits': dict(w={**WEIGHTS, 'A_pit': 0, 'N_pit': 0}), 'Scaling at P90': dict(q=90), 'Scaling at P99': dict(q=99),
     'Frame: mean only': dict(a=(1, 0, 0)), 'Frame: P90 only': dict(a=(0, 1, 0)), 'Frame: equal thirds': dict(a=(1 / 3, 1 / 3, 1 / 3)),
     'Frame: mean and P90': dict(a=(0.5, 0.5, 0)), 'Bands 20/45/70': dict(lim=[20, 45, 70]), 'Bands 30/55/80': dict(lim=[30, 55, 80])}
ref_s, det_s, crit_r, crit_d = {}, {}, {}, {}
for name, v in V.items():
    c = {**BASE, **v}; ref = fit(TR, c['w'], c['q'])
    Gs = frames(tile_score(Fg, ref, c['w']), c['lim'], c['a'])
    Ds = pd.concat([frames(tile_score(F, ref, c['w']), c['lim'], c['a']) for F in Fp], axis=1).mean(axis=1)
    ref_s[name], det_s[name] = Gs, Ds; crit_r[name] = Gs >= c['lim'][-1]; crit_d[name] = Ds >= c['lim'][-1]
R, D = pd.DataFrame(ref_s), pd.DataFrame(det_s); n = len(R); k = int(round(0.1 * n))
rank = lambda X: X.apply(lambda col: pd.Series(rankdata(-col.values, method='ordinal'), index=col.index))
RR, RD = rank(R), rank(D)
out = pd.DataFrame(dict(ref_top10_share=(RR <= k).mean(axis=1), det_top10_share=(RD <= k).mean(axis=1),
                        ref_crit_share=pd.DataFrame(crit_r).mean(axis=1), det_crit_share=pd.DataFrame(crit_d).mean(axis=1),
                        ref_rank_median=RR.median(axis=1), ref_rank_min=RR.min(axis=1), ref_rank_max=RR.max(axis=1),
                        det_rank_median=RD.median(axis=1), base_ref_rank=RR['Base design'], base_det_rank=RD['Base design']))
out['block'] = blocks.loc[out.index, 'block'].values
def key(s):
    m = re.match(r'(DJI|dji)_(\d{14})_(\d{4})', s)
    return (m.group(1), int(m.group(3))) if m else ('1x', int(re.match(r'1x(\d+)', s).group(1)))
out = out.loc[sorted(out.index, key=key)]
out.to_csv('results/review1/design_frequency.csv')
core = out[out.ref_top10_share >= 0.8]; ever = out[out.ref_top10_share > 0]
summ = dict(designs=len(V), frames=n, k=k, frames_ever_in_ref_top10=len(ever), frames_in_ref_top10_ge80=len(core),
            frames_in_ref_top10_all=int((out.ref_top10_share == 1).sum()),
            core_frames=list(core.index), core_blocks=sorted(core.block.unique().tolist()),
            core_recovered_by_detection_ge80=int((core.det_top10_share >= 0.8).sum()), core_in_det_top10_any=int((core.det_top10_share > 0).sum()),
            frames_ever_in_ref_crit=int((out.ref_crit_share > 0).sum()), frames_ref_crit_all=int((out.ref_crit_share == 1).sum()),
            blocks_of_ever_top10=out[out.ref_top10_share > 0].block.value_counts().to_dict(),
            ref_top10_overlap_with_base=[float(((RR[c] <= k) & (RR['Base design'] <= k)).sum() / k) for c in RR],
            median_rank_range_core=float((core.ref_rank_max - core.ref_rank_min).median()) if len(core) else None)
json.dump(summ, open('results/review1/design_frequency.json', 'w'), indent=1, default=str); print(json.dumps(summ, default=str)[:1500])

# figure: membership of the reference and detection top 10 % along the road
fig, ax = plt.subplots(2, 1, figsize=(7.2, 3.6), sharex=True, gridspec_kw=dict(hspace=0.15))
x = np.arange(n); bl = out.block.values; edges = [i for i in range(1, n) if bl[i] != bl[i - 1]]
for a, col, lab in [(ax[0], 'ref', 'Annotations'), (ax[1], 'det', 'Detections (YOLO11s)')]:
    a.bar(x, out[f'{col}_top10_share'], color='#2b6cb0' if col == 'ref' else '#c05621', width=0.85)
    a.set_ylim(0, 1.05); a.set_ylabel('Share of designs\nin top 10 %', fontsize=8); a.text(0.01, 0.9, lab, transform=a.transAxes, fontsize=8)
    for e in edges: a.axvline(e - 0.5, color='0.75', lw=0.6)
    a.tick_params(labelsize=7)
starts = [0] + edges; ends = edges + [n]
for k, (s0, e0) in enumerate(zip(starts, ends)):
    ax[0].text((s0 + e0 - 1) / 2, 1.07, str(k + 1), ha='center', va='bottom', fontsize=6.5, color='0.3')
ax[1].set_xlabel('Test frames in capture order (grey lines separate capture blocks, numbered above)', fontsize=8); ax[1].set_xticks([])
fig.savefig('figures/fig_design_frequency.pdf', bbox_inches='tight'); fig.savefig('figures/fig_design_frequency.png', dpi=200, bbox_inches='tight')
