"""Analysis of the manual verification (revision/verification/verification_results.json, written by verify.html).
Task A (75 HighRPD test tiles): traced centrelines of line cracks and outlines of block cracks and pits are converted into
the same units as the box measures. Line length is the polyline length divided by the tile diagonal (as L_line), and
outlined areas are the union of the polygons relative to the tile area, each polygon assigned to the class of the
annotated box it overlaps most. The box measures of the annotations and of the YOLO11s detections (three seeds,
operating threshold) are compared with the traced extents (median ratio and Spearman rho). The tile score is computed
from traced extents, from annotated boxes and from detections with the fixed reference scaling, so that the error of the
detection-based score splits into the approximation error (annotated boxes against traced extents) and the detection
error (detections against annotated boxes). The uncertainty of the scoring rules is the standard deviation of the score
from traced extents over the 17 designs of code/39_design_frequency.py.
Task B (150 UAV-PDD2023 tiles): shares of the judgements per group, and the inspection yield of YOLO11s (seed 42) at
10 % of the tiles corrected for distress found on unannotated tiles.
Usage: python code/46_verification_analysis.py [results.json]
Outputs: results/review1/verification_analysis.json"""
import sys, json, numpy as np, pandas as pd
from importlib import import_module
from scipy.stats import spearmanr
from shapely.geometry import Polygon, box as sbox
from shapely.ops import unary_union
sys.path.insert(0, 'code'); from inventory import read_yolo_txt, vmps_raw, vmps, WEIGHTS
RA = import_module('18_revision_analyses')
path = sys.argv[1] if len(sys.argv) > 1 else 'revision/verification/verification_results.json'
R = json.load(open(path))['results']; K = json.load(open('results/review1/verification_items.json'))
REF = json.load(open('results/reference_scale_p95.json')); S = 640.0; out = {}


def rect(b): _, x, y, w, h = b[:5]; return sbox((x - w / 2) * S, (y - h / 2) * S, (x + w / 2) * S, (y + h / 2) * S)


# ------------------------------------------------------------------------------------------------ task A
if any(R.get(it['id']) for it in K['A']):  # task A was replaced by the PaveCrack1300 analysis (code/48)
    rows, flags = [], {}
    for it in K['A']:
        r = R.get(it['id'])
        if not r: continue
        if r.get('flag'): flags[it['stem']] = r['flag']
        g = read_yolo_txt(f"data/HighRPD/labels/{it['stem']}.txt")
        L = sum(np.sum(np.hypot(*np.diff(np.array(sh['pts']), axis=0).T)) for sh in r['shapes'] if sh['kind'] == 'line' and len(sh['pts']) >= 2) / (S * np.sqrt(2))
        polys = {1: [], 2: []}
        for sh in r['shapes']:
            if sh['kind'] != 'area' or len(sh['pts']) < 3: continue
            p = Polygon(sh['pts']).buffer(0); ov = [(p.intersection(rect(b)).area, int(b[0])) for b in g if b[0] in (1, 2)]
            polys[max(ov)[1] if ov and max(ov)[0] > 0 else 1].append(p)
        Ab = unary_union(polys[1]).area / S ** 2 if polys[1] else 0.0; Ap = unary_union(polys[2]).area / S ** 2 if polys[2] else 0.0
        rows.append(dict(stem=it['stem'], L_line=L, A_block=Ab, A_pit=Ap, N_pit=len(polys[2]),
                         C_multi=int((L > 0) + (Ab > 0) + (Ap > 0) >= 2), n_boxes=int(L > 0) + len(polys[1]) + len(polys[2])))
    A = pd.DataFrame(rows).set_index('stem'); stems = list(A.index)
    Fa = RA.features({s: [b + (1.0,) for b in read_yolo_txt(f'data/HighRPD/labels/{s}.txt')] for s in stems}, stems).set_index(pd.Index(stems))
    T = json.load(open('results/revision/y11s_stretch/revision.json'))['t_sel']
    Fd = [RA.features(RA.predict_cache(f'y11s_stretch_s{sd}', [], '', 'highrpd', '0'), stems, T).set_index(pd.Index(stems)) for sd in (42, 123, 3407)]
    box_area_line = pd.Series({s: sum(b[3] * b[4] for b in read_yolo_txt(f'data/HighRPD/labels/{s}.txt') if b[0] == 0) for s in stems})


    def cmp(x, y):
        m = (y > 0) & (x > 0)
        return dict(n=int(m.sum()), median_ratio=float(np.median(x[m] / y[m])) if m.any() else None,
                    rho=float(spearmanr(x[m], y[m]).correlation) if m.sum() > 2 else None)


    res = dict(tiles=len(A), flags=flags)
    res['line_annot_diagonal'] = cmp(Fa.L_line, A.L_line); res['line_annot_boxarea'] = cmp(box_area_line, A.L_line)
    res['block_annot_union'] = cmp(Fa.A_block, A.A_block); res['pit_annot_union'] = cmp(Fa.A_pit, A.A_pit)
    res['line_det_diagonal'] = [cmp(F.L_line, A.L_line) for F in Fd]; res['block_det_union'] = [cmp(F.A_block, A.A_block) for F in Fd]
    res['pit_det_union'] = [cmp(F.A_pit, A.A_pit) for F in Fd]
    res['pit_count_annot_vs_traced'] = dict(annot=int(Fa.N_pit.sum()), traced=int(A.N_pit.sum()))

    sc = lambda F: np.asarray(vmps(F, REF))
    s_true, s_box = sc(A), sc(Fa); s_det = [sc(F) for F in Fd]
    rmse = lambda e: float(np.sqrt(np.mean(np.square(e))))
    res['score'] = dict(approximation=dict(mae=float(np.mean(np.abs(s_box - s_true))), rmse=rmse(s_box - s_true), bias=float(np.mean(s_box - s_true)),
                                           rho=float(spearmanr(s_box, s_true).correlation)),
                        detection=dict(mae=float(np.mean([np.mean(np.abs(d - s_box)) for d in s_det])), rmse=float(np.mean([rmse(d - s_box) for d in s_det]))),
                        total=dict(mae=float(np.mean([np.mean(np.abs(d - s_true)) for d in s_det])), rmse=float(np.mean([rmse(d - s_true) for d in s_det])),
                                   rho=float(np.mean([spearmanr(d, s_true).correlation for d in s_det]))))
    # scoring-rule uncertainty: spread of the traced-extent score over the score designs (weights and scaling percentiles)
    TR = pd.read_csv('results/tiles_gt_inventory.csv'); TR = TR[TR.split_stretch == 'train']
    COMP = ['L_line', 'A_block', 'A_pit', 'N_pit']
    def design_score(F, w, q):
        ref = {k: float(np.percentile(TR[k][TR[k] > 0], q)) for k in COMP}
        raw = lambda X: sum(w[k] * np.minimum(X[k].values / ref[k], 1.0) for k in COMP) + w['C_multi'] * X['C_multi'].values
        return 100 * np.minimum(raw(F) / np.percentile(raw(TR), q), 1.0)
    D = [(dict(WEIGHTS), 95), (dict(L_line=1, A_block=1, A_pit=1, N_pit=1, C_multi=1), 95), ({**WEIGHTS, 'C_multi': 0}, 95), ({**WEIGHTS, 'N_pit': 0}, 95),
         ({**WEIGHTS, 'A_pit': 0}, 95), ({**WEIGHTS, 'A_pit': 1.25, 'N_pit': 0.25}, 95), ({**WEIGHTS, 'L_line': 0}, 95), ({**WEIGHTS, 'A_block': 0}, 95),
         ({**WEIGHTS, 'A_pit': 0, 'N_pit': 0}, 95), (dict(WEIGHTS), 90), (dict(WEIGHTS), 99)]
    spread = np.std([design_score(A, w, q) for w, q in D], axis=0, ddof=1)
    res['score']['scoring_rules'] = dict(mean_sd=float(np.mean(spread)), rms_sd=float(np.sqrt(np.mean(spread ** 2))), designs=len(D))
    out['A'] = res

# ------------------------------------------------------------------------------------------------ task B
B = pd.DataFrame([dict(stem=b['stem'], group=b['group'], label=(R.get(b['id']) or {}).get('label')) for b in K['B']])
B = B[B.label.notna()]
tab = B.groupby('group').label.value_counts(normalize=True).unstack(fill_value=0)
cnt = B.groupby('group').label.value_counts().unstack(fill_value=0)
out['B'] = dict(shares=tab.to_dict('index'), counts=cnt.to_dict('index'))
un = B[B.group == 'unannotated']; p = {l: float((un.label == l).mean()) for l in ['distress', 'repair', 'none', 'unsure']}
pool = K['pool']; out['B']['pool'] = pool
out['B']['estimated_unannotated_tiles_with_detection'] = {l: p[l] * pool['unannotated_with_detection'] for l in p}
# yield at 10 % for seed 42, crediting verified distress on unannotated inspected tiles
U = pd.read_csv('results/uavpdd_tiles_gsd_index.csv')
P0 = json.load(open('results/runs/y11s_stretch_s42/pred_uavpdd_gsd_matched_conf005.json'))
items = {b['stem']: b for b in K['B']}
U = U[U.valid_fraction >= 0.5].reset_index(drop=True); us = list(U.stem)
Fg = RA.features({s: [b + (1.0,) for b in read_yolo_txt(f'data/uavpdd_tiles_gsd/labels/{s}.txt')] for s in us}, us)
Fp = RA.features({s: P0.get(s, []) for s in us}, us, K['threshold']); pr, _ = RA.score(Fp)
k = int(round(0.1 * len(us))); rng = np.random.default_rng(7); Y = []
has = Fg.n_boxes.values > 0
for rep in range(50):
    order = np.lexsort((rng.random(len(us)), -pr)); sel = order[:k]
    ann = has[sel].mean(); un_share = 1 - ann
    Y.append(dict(annotated=ann, verified=ann + un_share * p['distress'], verified_incl_repair=ann + un_share * (p['distress'] + p['repair'])))
out['B']['yield_top10_seed42'] = pd.DataFrame(Y).mean().to_dict()
json.dump(out, open('results/review1/verification_analysis.json', 'w'), indent=1, default=float)
print(json.dumps(out, indent=1, default=float)[:3000])
