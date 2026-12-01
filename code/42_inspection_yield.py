"""Yield of detection-based screening at a fixed inspection fraction on the resolution-matched UAV-PDD2023 tiles, which,
unlike HighRPD, include pavement without annotated distress. Tiles with at least half of their area inside the image are
ranked by the unclipped detection-based score (ties, mostly tiles without detection, in random order) and the top 5, 10,
20 and 30 % are taken as the tiles an engineer would inspect. For each fraction the share of inspected tiles carrying
annotated distress of the three classes, the share carrying any annotation of the six original classes (repairs
included), the share of all annotated tiles that are inspected and the share of reference High or Critical tiles that
are inspected are reported, together with the expectation for inspection in random order. YOLO11s and YOLOv8s from the
stretch-separated partition, three seeds each, operating threshold selected on HighRPD.
Outputs: results/review1/inspection_yield.json"""
import sys, json, numpy as np, pandas as pd
from scipy.stats import spearmanr
import xml.etree.ElementTree as ET
from importlib import import_module
sys.path.insert(0, 'code'); from inventory import read_yolo_txt
RA = import_module('18_revision_analyses')

U = pd.read_csv('results/uavpdd_tiles_gsd_index.csv')
F, S = 3.0 / 6.3, 640
orig = {}
for img in U.image.unique():
    root = ET.parse(f'data/external/Annotations/{img}.xml').getroot(); W = int(root.find('size/width').text); H = int(root.find('size/height').text)
    w2, h2 = round(W * F), round(H * F); bx = []
    for o in root.findall('object'):
        bb = o.find('bndbox'); bx.append([float(bb.find(k).text) * F for k in ('xmin', 'ymin', 'xmax', 'ymax')])
    for i in range(2):
        for j in range(2):
            x0, y0 = j * S, i * S
            orig[f'{img}_g{i}{j}'] = sum(min(x2, x0 + S, w2) - max(x1, x0) >= 4 and min(y2, y0 + S, h2) - max(y1, y0) >= 4 for x1, y1, x2, y2 in bx)
U['n_orig'] = U.stem.map(orig)
U = U[U.valid_fraction >= 0.5].reset_index(drop=True); us = list(U.stem)
G = {s: [b + (1.0,) for b in read_yolo_txt(f'data/uavpdd_tiles_gsd/labels/{s}.txt')] for s in us}
Fg = RA.features(G, us); gr, g100 = RA.score(Fg)
has3 = (Fg.n_boxes.values > 0); has6 = U.n_orig.values > 0; high = g100 >= 50
FR = [0.05, 0.10, 0.20, 0.30]; rng = np.random.default_rng(7)
res = dict(tiles=len(us), base_rate_three_classes=float(has3.mean()), base_rate_any_annotation=float(has6.mean()),
           reference_high_or_critical=int(high.sum()))
for det in ['y11s', 'y8s']:
    T = json.load(open(f'results/revision/{det}_stretch/revision.json'))['t_sel']; L = []
    for seed in [42, 123, 3407]:
        P0 = json.load(open(f'results/runs/{det}_stretch_s{seed}/pred_uavpdd_gsd_matched_conf005.json'))
        Fp = RA.features({s: P0.get(s, []) for s in us}, us, T); pr, _ = RA.score(Fp)
        r = {}
        for f in FR:
            for nm, rank in (('', pr), ('count_', Fp.n_boxes.values.astype(float))):      # score and, as a baseline, number of detections
                vals = []
                for rep in range(50):
                    order = np.lexsort((rng.random(len(us)), -rank)); k = int(round(f * len(us))); sel = np.zeros(len(us), bool); sel[order[:k]] = True
                    vals.append([has3[sel].mean(), has6[sel].mean(), sel[has6].mean(), sel[high].mean()])
                v = np.mean(vals, axis=0)
                r[f'{nm}{int(f * 100)}'] = dict(yield_three_classes=v[0], yield_any_annotation=v[1], annotated_tiles_inspected=v[2], high_critical_inspected=v[3])
        r['tiles_with_detection'] = float((Fp.n_boxes.values > 0).mean())
        r['tiles_with_detection_unannotated'] = float((Fp.n_boxes.values[~has6] > 0).mean())
        r['tile_rho_all'] = float(spearmanr(gr, pr).correlation); r['tile_rho_annotated'] = float(spearmanr(gr[has3], pr[has3]).correlation)
        L.append(r)
    out = {}
    for f in FR:
        for key in (f'{int(f * 100)}', f'count_{int(f * 100)}'):
            out[key] = {m: [float(np.mean([l[key][m] for l in L])), float(np.std([l[key][m] for l in L], ddof=1))] for m in L[0][key]}
    for key in ('tiles_with_detection', 'tiles_with_detection_unannotated', 'tile_rho_all', 'tile_rho_annotated'):
        out[key] = [float(np.mean([l[key] for l in L])), float(np.std([l[key] for l in L], ddof=1))]
    res[det] = dict(threshold=T, **out)
    print(det, json.dumps({k: {m: round(x[0], 3) for m, x in v.items()} if isinstance(v, dict) else v for k, v in out.items()}), flush=True)
json.dump(res, open('results/review1/inspection_yield.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in res.items() if not isinstance(v, dict)}))
