"""Detection performance at the operating threshold in terms that do not require AP: share of annotated distress found
(recall) and share of detections that correspond to annotated distress (precision), by class and overall, on the
stretch-separated test tiles (HighRPD) and on the resolution-matched UAV-PDD2023 tiles. A detection matches an
annotated box of the same class at IoU >= 0.5 (the AP50 criterion) and, as a lenient criterion for elongated cracks,
at IoU >= 0.1 irrespective of class. Tile-level presence is also reported: the share of tiles with annotated distress
of a class on which at least one detection of that class is made, and vice versa.
Outputs: results/review1/operating_point.json"""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, 'code'); from inventory import read_yolo_txt


def xyxy(b): _, x, y, w, h = b[:5]; return x - w / 2, y - h / 2, x + w / 2, y + h / 2


def iou(a, b):
    a, b = xyxy(a), xyxy(b); iw = max(0, min(a[2], b[2]) - max(a[0], b[0])); ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = iw * ih; u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0


def counts(G, P, thr, by_class):
    out = {c: dict(tp_g=0, n_g=0, tp_p=0, n_p=0) for c in ['all', 0, 1, 2]}
    for s in G:
        g, p = G[s], P.get(s, [])
        for c in ([0, 1, 2] if by_class else [None]):
            gg = [b for b in g if c is None or b[0] == c]; pp = [b for b in p if c is None or b[0] == c]
            pairs = sorted(((iou(a, b), i, j) for i, a in enumerate(gg) for j, b in enumerate(pp)), reverse=True)
            ug, up = set(range(len(gg))), set(range(len(pp)))
            for v, i, j in pairs:
                if v < thr: break
                if i in ug and j in up: ug.discard(i); up.discard(j)
            key = c if c is not None else 'all'
            for k in ([key, 'all'] if by_class else ['all']):
                out[k]['tp_g'] += len(gg) - len(ug); out[k]['n_g'] += len(gg); out[k]['tp_p'] += len(pp) - len(up); out[k]['n_p'] += len(pp)
    return {str(k): dict(recall=v['tp_g'] / max(v['n_g'], 1), precision=v['tp_p'] / max(v['n_p'], 1), n_annot=v['n_g'], n_det=v['n_p']) for k, v in out.items() if v['n_g'] or v['n_p']}


def tile_presence(G, P):
    r = {}
    for c, name in [(0, 'line'), (1, 'block'), (2, 'pit')]:
        a = np.array([any(b[0] == c for b in G[s]) for s in G]); d = np.array([any(b[0] == c for b in P.get(s, [])) for s in G])
        r[name] = dict(recall=float((a & d).sum() / max(a.sum(), 1)), precision=float((a & d).sum() / max(d.sum(), 1)))
    return r


GT = pd.read_csv('results/tiles_gt_inventory.csv'); te = list(GT[GT.split_stretch == 'test'].stem)
U = pd.read_csv('results/uavpdd_tiles_gsd_index.csv'); us = list(U.stem)
sets = dict(highrpd=({s: [tuple(b[:5]) for b in read_yolo_txt(f'data/HighRPD/labels/{s}.txt')] for s in te}, 'pred_highrpd_conf005'),
            uavpdd_gsd=({s: [tuple(b[:5]) for b in read_yolo_txt(f'data/uavpdd_tiles_gsd/labels/{s}.txt')] for s in us}, 'pred_uavpdd_gsd_matched_conf005'))
res = {}
for det in ['y11s', 'y8s']:
    T = json.load(open(f'results/revision/{det}_stretch/revision.json'))['t_sel']
    for name, (G, key) in sets.items():
        L = []
        for seed in [42, 123, 3407]:
            P0 = json.load(open(f'results/runs/{det}_stretch_s{seed}/{key}.json'))
            P = {s: [tuple(b[:5]) for b in P0.get(s, []) if b[5] >= T] for s in G}
            L.append(dict(strict=counts(G, P, 0.5, True), lenient=counts(G, P, 0.1, False), tiles=tile_presence(G, P)))
        def avg(path):
            vals = [x for x in (eval('l' + path, {'l': l}) for l in L)]
            return [float(np.mean(vals)), float(np.std(vals, ddof=1))]
        r = {}
        for crit in ['strict', 'lenient']:
            for c in L[0][crit]:
                for m in ['recall', 'precision']: r[f'{crit}_{c}_{m}'] = avg(f"['{crit}']['{c}']['{m}']")
        for c in ['line', 'block', 'pit']:
            for m in ['recall', 'precision']: r[f'tile_{c}_{m}'] = avg(f"['tiles']['{c}']['{m}']")
        res[f'{det}_{name}'] = dict(threshold=T, **r)
        print(det, name, {k: round(v[0], 2) for k, v in r.items()}, flush=True)
json.dump(res, open('results/review1/operating_point.json', 'w'), indent=1)
