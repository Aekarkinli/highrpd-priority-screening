"""Contribution of error types to the priority ranking (controlled corrections of the detections).
On every test tile the detections at the operating threshold are matched to the annotated boxes irrespective of class
(greedy in IoU, IoU >= 0.3). Four error types are defined: missed distress (annotated boxes without a match), false
detections (detections without a match, including duplicates), class confusion (matched pairs with different classes)
and extent error (geometry of matched pairs). Each type can be corrected separately: adding the missed boxes, removing
the false detections, giving matched detections the annotated class, giving them the annotated geometry. Correcting all
four reproduces the annotations. Because the effects interact, each type is evaluated in all 24 orders of correction
and its average change of a metric over the orders (Shapley value) is reported together with the change when it is
corrected alone and when it is the only type left uncorrected.
Metrics: tile and frame Spearman rho, frame QWK, recall of the top 10 % of frames, recall of reference-Critical frames
and tiles, and the number of reference top-10 % frames missed. Averaged over the three seeds of each detector.
Outputs: results/review1/error_types.json, results/review1/error_types_matching.json (suffix _iou<x> when ERR_IOU is set)"""
import sys, json, itertools, numpy as np, pandas as pd
from importlib import import_module
sys.path.insert(0, 'code'); from inventory import *
RA = import_module('18_revision_analyses')

import os; IOU = float(os.environ.get('ERR_IOU', '0.3')); SUF = '' if IOU == 0.3 else f'_iou{IOU}'
GT = pd.read_csv('results/tiles_gt_inventory.csv'); d = GT[GT.split_stretch == 'test'].reset_index(drop=True)
stems = list(d.stem); src = d.src.values
G = {s: [tuple(b[:5]) for b in read_yolo_txt(f'data/HighRPD/labels/{s}.txt')] for s in stems}


def xyxy(b): _, x, y, w, h = b[:5]; return x - w / 2, y - h / 2, x + w / 2, y + h / 2


def iou(a, b):
    a, b = xyxy(a), xyxy(b); iw = max(0, min(a[2], b[2]) - max(a[0], b[0])); ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = iw * ih; u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0


def match(g, p):
    pairs = sorted(((iou(a, b), i, j) for i, a in enumerate(g) for j, b in enumerate(p)), reverse=True)
    ug, up, M = set(range(len(g))), set(range(len(p))), []
    for v, i, j in pairs:
        if v < IOU: break
        if i in ug and j in up: M.append((i, j)); ug.discard(i); up.discard(j)
    return M, ug, up


def corrected(P, fix):
    out = {}
    for s in stems:
        g, p = G[s], P[s]; M, ug, up = match(g, p); bs = []
        for i, j in M:
            cls = g[i][0] if 'class' in fix else p[j][0]
            geo = g[i][1:5] if 'extent' in fix else p[j][1:5]
            bs.append((cls, *geo))
        if 'false' not in fix: bs += [p[j] for j in up]
        if 'missed' in fix: bs += [g[i] for i in ug]
        out[s] = [tuple(b) + (1.0,) for b in bs]
    return out


Fg = RA.features({s: [b + (1.0,) for b in G[s]] for s in stems}, stems); gr, g100 = RA.score(Fg)
Gref = RA.group_table(Fg, g100, stems, src)
crit_frames = set(Gref.index[RA.bands_idx(Gref.S_VMPS.values) == 3])


def metrics(Pb):
    F = RA.features(Pb, stems); pr, p100 = RA.score(F); Gp = RA.group_table(F, p100, stems, src).loc[Gref.index]
    at = RA.agree(gr, g100, pr, p100); ag = RA.agree(Gref.S_VMPS.values, Gref.S_VMPS.values, Gp.S_VMPS.values, Gp.S_VMPS.values)
    return dict(tile_rho=at['spearman'], tile_crit_recall=at['crit_recall'], frame_rho=ag['spearman'], frame_qwk=ag['qwk'],
                frame_top10_recall=ag['topk_recall'], frame_top10_missed=ag['k'] * (1 - ag['topk_recall']), frame_crit_recall=ag['crit_recall'],
                frame_mae=ag['mae'])


TYPES = ['missed', 'false', 'class', 'extent']
out = {}; match_stats = {}
for det in ['y11s', 'y8s']:
    T = json.load(open(f'results/revision/{det}_stretch/revision.json'))['t_sel']; per_seed = []
    for seed in [42, 123, 3407]:
        P0 = json.load(open(f'results/runs/{det}_stretch_s{seed}/pred_highrpd_conf005.json'))
        P = {s: [tuple(b[:5]) for b in P0.get(s, []) if b[5] >= T] for s in stems}
        cnt = dict(annotated=0, detected=0, matched=0, confused=0, missed=0, false=0)
        for s in stems:
            M, ug, up = match(G[s], P[s]); cnt['annotated'] += len(G[s]); cnt['detected'] += len(P[s]); cnt['matched'] += len(M)
            cnt['confused'] += sum(G[s][i][0] != P[s][j][0] for i, j in M); cnt['missed'] += len(ug); cnt['false'] += len(up)
        match_stats[f'{det}_s{seed}'] = cnt
        cache = {}
        for r in range(5):
            for sub in itertools.combinations(TYPES, r): cache[frozenset(sub)] = metrics(corrected(P, set(sub)))
        base, full = cache[frozenset()], cache[frozenset(TYPES)]
        res = dict(baseline=base, all_corrected=full)
        for t in TYPES:
            sh = {k: 0.0 for k in base}
            for order in itertools.permutations(TYPES):
                pre = frozenset(order[:order.index(t)])
                for k in base: sh[k] += (cache[pre | {t}][k] - cache[pre][k]) / 24
            res[t] = dict(shapley=sh, alone={k: cache[frozenset([t])][k] - base[k] for k in base},
                          last={k: full[k] - cache[frozenset(TYPES) - {t}][k] for k in base})
        per_seed.append(res); print(det, seed, json.dumps({t: round(res[t]['shapley']['frame_rho'], 3) for t in TYPES}), flush=True)
    mean = lambda f: {k: [float(np.mean([f(r)[k] for r in per_seed])), float(np.std([f(r)[k] for r in per_seed], ddof=1))] for k in per_seed[0]['baseline']}
    out[det] = dict(threshold=T, baseline=mean(lambda r: r['baseline']), all_corrected=mean(lambda r: r['all_corrected']),
                    **{t: {w: mean(lambda r, t=t, w=w: r[t][w]) for w in ['shapley', 'alone', 'last']} for t in TYPES})
json.dump(out, open('results/review1/error_types' + SUF + '.json', 'w'), indent=1)
json.dump(match_stats, open('results/review1/error_types_matching' + SUF + '.json', 'w'), indent=1)
