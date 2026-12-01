"""Separation of partition and training variation for YOLO11s: the main stretch-separated partition and the four
alternative partitions (code/34_alt_stretch_splits.py), each trained with the three seeds 42, 123 and 3407.
Every run is evaluated as in code/45_eval_review_runs.py (reference scales from the partition's own training tiles,
one operating threshold per partition, the grid value that maximises the validation tile-band QWK averaged over the
three runs, as for the main partition). For each measure the 5 x 3 table is split into a within-partition
(training) variance, the pooled variance over seeds, and a between-partition variance, the variance of the partition
means minus the within-partition variance divided by three (one-way random-effects estimate, truncated at zero).
Output: results/review1/partition_variance.json"""
import os, sys, json, numpy as np
from importlib import import_module
sys.argv = sys.argv[:1]
E = import_module('45_eval_review_runs')          # reuses its evaluation function; its own runs are already cached

PARTS = {'main': ('y11s_stretch_s{}', 'split_stretch', 'data/splits/highrpd_stretch.yaml')}
PARTS.update({f'alt{k}': (f'y11s_alt{k}_s{{}}', f'split_alt{k}', f'data/splits/highrpd_alt{k}.yaml') for k in (1, 2, 3, 4)})
SEEDS = (42, 123, 3407)
OUT = 'results/review1/partition_variance.json'
res = json.load(open(OUT)) if os.path.exists(OUT) else {'runs': {}}
res.setdefault('t_common', {})
for p, (pat, col, yml) in PARTS.items():
    runs = [pat.format(s) for s in SEEDS]
    if not all(E.done(r) for r in runs): continue
    if p not in res['t_common']:
        # first pass with each run's own selection, which records the validation QWK of every grid threshold
        Q = [E.evaluate(r, col, yml)['q_val'] for r in runs]
        res['t_common'][p] = float(max(Q[0], key=lambda t: np.mean([q[t] for q in Q])))
        for r in runs: res['runs'].pop(r, None)
    for s, run in zip(SEEDS, runs):
        if run in res['runs']: continue
        r = E.evaluate(run, col, yml, t_fix=res['t_common'][p]); r['part'] = p; r['seed'] = s; res['runs'][run] = r
        print(run, {x: round(r[x], 3) for x in ('map50', 'frame_rho', 'frame_qwk', 'diff', 't_sel')}, flush=True)
        json.dump(res, open(OUT, 'w'), indent=1, default=float)
M = ['map50', 'tile_rho', 'tile_qwk', 'frame_rho', 'frame_qwk', 'frame_top10_recall', 'rho_count', 'diff']
if len(res['runs']) == len(PARTS) * len(SEEDS):
    dec = {}
    for m in M:
        X = np.array([[res['runs'][PARTS[p][0].format(s)][m] for s in SEEDS] for p in PARTS])
        within = float(X.var(axis=1, ddof=1).mean()); means = X.mean(axis=1)
        between = float(max(0.0, means.var(ddof=1) - within / len(SEEDS)))
        dec[m] = dict(table=X.tolist(), partition_means=means.tolist(), grand_mean=float(X.mean()),
                      sd_within=within ** 0.5, sd_between=between ** 0.5, min=float(X.min()), max=float(X.max()))
    res['decomposition'] = dec
    print({m: {k: round(v, 3) for k, v in dec[m].items() if k in ('grand_mean', 'sd_within', 'sd_between')} for m in M})
json.dump(res, open(OUT, 'w'), indent=1, default=float)
