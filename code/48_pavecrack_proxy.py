"""Accuracy of the box measures against independent pixel-level crack annotations (PaveCrack1300, Liang et al. 2026,
CC BY 4.0, 1,300 UAV patches of 512 x 512 pixels with hand-drawn polygon masks).
Each mask is split into crack objects (8-connected components, and, as a coarser annotation convention, components
grouped after a dilation of 8 pixels). The box that an annotator would draw is the bounding box of the object.
Objects that enclose at least one cell of pavement (a hole of 100 pixels or more) are treated as block cracking and the
others as line cracks. For line cracks the box measure (box diagonal) is compared with the centreline length (skeleton
length with diagonal steps of sqrt 2). For block cracking the box area is compared with the area of the affected region
(the object with its enclosed cells filled). Per patch, the summed measures are compared by Spearman's rho.
Transfer to the score: the HighRPD test tiles are scored from their annotated boxes after multiplying each line box
diagonal and each tile's block area by factors drawn from the PaveCrack1300 ratios (true over box, divided by the
median, so a constant bias that the reference scaling absorbs is removed), 200 draws. The resulting tile and frame score
errors give the approximation error of the box measures, comparable with the detection error and with the spread of
the score over the score designs (scoring-rule uncertainty).
Outputs: results/review1/pavecrack_proxy.json, results/review1/pavecrack_objects.csv"""
import sys, glob, json, os, numpy as np, pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from scipy.stats import spearmanr
from skimage.morphology import skeletonize, disk, binary_dilation
from importlib import import_module
sys.path.insert(0, 'code'); from inventory import read_yolo_txt, vmps, WEIGHTS
RA = import_module('18_revision_analyses')
D = 'data/external/pavecrack1300/pc/masks'; N8 = np.ones((3, 3), int); MIN_OBJ, MIN_HOLE = 30, 100


def skel_length(m):
    s = skeletonize(m)
    orth = np.sum(s[:, 1:] & s[:, :-1]) + np.sum(s[1:, :] & s[:-1, :])
    diag = np.sum(s[1:, 1:] & s[:-1, :-1]) + np.sum(s[1:, :-1] & s[:-1, 1:])
    return float(orth + np.sqrt(2) * diag) if s.sum() > 1 else float(s.sum())


def objects(mask, grow):
    lab, n = ndi.label(binary_dilation(mask, disk(grow)) if grow else mask, structure=N8)
    rows = []
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        m = (lab[sl] == i) & mask[sl]
        if m.sum() < MIN_OBJ: continue
        h, w = m.shape
        filled = ndi.binary_fill_holes(m); holes, nh = ndi.label(filled & ~m)
        big = int(np.sum(np.bincount(holes.ravel())[1:] >= MIN_HOLE)) if nh else 0
        rows.append(dict(w=w, h=h, diag=float(np.hypot(w, h)), box_area=float(w * h), length=skel_length(m),
                         pixels=int(m.sum()), filled=float(filled.sum()), network=big > 0))
    return rows


res, objs = {}, []
files = sorted(glob.glob(f'{D}/*.png'))
for grow in (0, 8):
    tiles = []
    for f in files:
        m = np.array(Image.open(f).convert('L')) > 127
        O = objects(m, grow)
        for o in O: o.update(patch=os.path.basename(f), grow=grow); objs.append(o)
        L = [o for o in O if not o['network']]; B = [o for o in O if o['network']]
        tiles.append(dict(diag=sum(o['diag'] for o in L), length=sum(o['length'] for o in L),
                          box_area=sum(o['box_area'] for o in B), filled=sum(o['filled'] for o in B), n_line=len(L), n_net=len(B)))
    T = pd.DataFrame(tiles); O = pd.DataFrame([o for o in objs if o['grow'] == grow])
    Lo, Bo = O[~O.network], O[O.network]
    rl, rb = Lo.length / Lo.diag, Bo.filled / Bo.box_area
    q = lambda r: [float(x) for x in np.percentile(r, [10, 25, 50, 75, 90])]
    tl, tb = T[(T.length > 0)], T[(T.filled > 0)]
    res[f'grow{grow}'] = dict(
        patches=len(T), line_objects=len(Lo), block_objects=len(Bo),
        line_ratio_pct=q(rl), line_ratio_cv=float(rl.std() / rl.mean()), line_log_sd=float(np.log(rl).std()),
        block_ratio_pct=q(rb), block_ratio_cv=float(rb.std() / rb.mean()), block_log_sd=float(np.log(rb).std()),
        line_rho_patch=float(spearmanr(tl.diag, tl.length).correlation), block_rho_patch=float(spearmanr(tb.box_area, tb.filled).correlation),
        line_rho_object=float(spearmanr(Lo.diag, Lo.length).correlation), block_rho_object=float(spearmanr(Bo.box_area, Bo.filled).correlation),
        mean_width_px=float((Lo.pixels / Lo.length.clip(lower=1)).median()))
    print(grow, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res[f'grow{grow}'].items() if not isinstance(v, list)}, flush=True)
pd.DataFrame(objs).to_csv('results/review1/pavecrack_objects.csv', index=False)

# ---------------------------------------------------------------- transfer to the HighRPD score
REF = json.load(open('results/reference_scale_p95.json'))
GT = pd.read_csv('results/tiles_gt_inventory.csv'); te = GT[GT.split_stretch == 'test'].reset_index(drop=True)
stems, src = list(te.stem), te.src.values
lab = {s: read_yolo_txt(f'data/HighRPD/labels/{s}.txt') for s in stems}
F0 = RA.features({s: [b + (1.0,) for b in lab[s]] for s in stems}, stems)
s0 = np.asarray(vmps(F0, REF)); G0 = RA.group_table(F0, s0, stems, src); S0 = G0.S_VMPS.values
rng = np.random.default_rng(11)
rmse = lambda e: float(np.sqrt(np.mean(np.square(e))))
for grow in (0, 8):
    O = pd.DataFrame([o for o in objs if o['grow'] == grow])
    rl = (O[~O.network].length / O[~O.network].diag).values; rl = rl / np.median(rl)
    rb = (O[O.network].filled / O[O.network].box_area).values; rb = rb / np.median(rb)
    tile_m, tile_r, fr_m, fr_r, fr_rho, t_rho = [], [], [], [], [], []
    for d in range(200):
        F = F0.copy()
        F['L_line'] = [sum(np.hypot(b[3], b[4]) * rng.choice(rl) for b in lab[s] if b[0] == 0) / np.sqrt(2) for s in stems]
        F['A_block'] = F0.A_block.values * rng.choice(rb, len(F))
        s1 = np.asarray(vmps(F, REF)); S1 = RA.group_table(F, s1, stems, src).loc[G0.index].S_VMPS.values
        tile_m.append(np.mean(np.abs(s1 - s0))); tile_r.append(rmse(s1 - s0)); t_rho.append(spearmanr(s0, s1).correlation)
        fr_m.append(np.mean(np.abs(S1 - S0))); fr_r.append(rmse(S1 - S0)); fr_rho.append(spearmanr(S0, S1).correlation)
    res[f'grow{grow}']['score_approximation'] = dict(tile_mae=float(np.mean(tile_m)), tile_rmse=float(np.mean(tile_r)), tile_rho=float(np.mean(t_rho)),
                                                    frame_mae=float(np.mean(fr_m)), frame_rmse=float(np.mean(fr_r)), frame_rho=float(np.mean(fr_rho)))
    print(grow, res[f'grow{grow}']['score_approximation'], flush=True)

# scoring-rule uncertainty on the same tiles: spread of the score over weight and scaling variants
TR = GT[GT.split_stretch == 'train']; COMP = ['L_line', 'A_block', 'A_pit', 'N_pit']
def design_score(F, w, qq):
    ref = {k: float(np.percentile(TR[k][TR[k] > 0], qq)) for k in COMP}
    raw = lambda X: sum(w[k] * np.minimum(X[k].values / ref[k], 1.0) for k in COMP) + w['C_multi'] * X['C_multi'].values
    return 100 * np.minimum(raw(F) / np.percentile(raw(TR), qq), 1.0)
DS = [(dict(WEIGHTS), 95), (dict(L_line=1, A_block=1, A_pit=1, N_pit=1, C_multi=1), 95), ({**WEIGHTS, 'C_multi': 0}, 95), ({**WEIGHTS, 'N_pit': 0}, 95),
      ({**WEIGHTS, 'A_pit': 0}, 95), ({**WEIGHTS, 'A_pit': 1.25, 'N_pit': 0.25}, 95), ({**WEIGHTS, 'L_line': 0}, 95), ({**WEIGHTS, 'A_block': 0}, 95),
      ({**WEIGHTS, 'A_pit': 0, 'N_pit': 0}, 95), (dict(WEIGHTS), 90), (dict(WEIGHTS), 99)]
ts = np.array([design_score(F0, w, qq) for w, qq in DS])
fs = np.array([RA.group_table(F0, t, stems, src).loc[G0.index].S_VMPS.values for t in ts])
res['scoring_rules'] = dict(designs=len(DS), tile_rms_sd=float(np.sqrt(np.mean(ts.std(0, ddof=1) ** 2))), frame_rms_sd=float(np.sqrt(np.mean(fs.std(0, ddof=1) ** 2))))
print(res['scoring_rules'])
json.dump(res, open('results/review1/pavecrack_proxy.json', 'w'), indent=1)
