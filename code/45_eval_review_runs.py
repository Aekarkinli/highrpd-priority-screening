"""Evaluation of the models trained without the overlapping validation frames and of the alternative partitions.
Clean validation: test AP of the six retrained models and the full agreement analysis of code/18_revision_analyses.py
with the partition column split_stretchclean (threshold selected on the validation tiles without the three frames).
Alternative partitions: for each partition with a finished YOLO11s run, test AP, reference scaling refitted on its
training tiles, threshold selected on its validation tiles by tile-band QWK, tile and frame agreement, the rank
correlation of the count of tiles with detections and its difference from the combined score, with block-bootstrap
intervals over the capture blocks of its test set. The main partition (seed 42) is evaluated in the same way for comparison.
Outputs: results/review1/clean_val.json, results/review1/alt_eval.json"""
import os, sys, json, subprocess, numpy as np, pandas as pd
from importlib import import_module
from scipy.stats import spearmanr
sys.path.insert(0, 'code'); from inventory import read_yolo_txt, vmps_raw, vmps
RA = import_module('18_revision_analyses')
done = lambda r: os.path.exists(f'runs/{r}/meta.json') and os.path.exists(f'runs/{r}/weights/best.pt')


def test_ap(run, yaml):
    from ultralytics import YOLO
    v = YOLO(f'runs/{run}/weights/best.pt').val(data=yaml, split='test', imgsz=640, batch=8, plots=False, verbose=False,
                                                project='runs/_val', name=run, exist_ok=True, half=True, workers=0)
    return dict(map50=float(v.box.map50), map5095=float(v.box.map), ap50_cls=[float(x) for x in v.box.ap50])


# ---------------------------------------------------------------- clean validation
cv = json.load(open('results/review1/clean_val.json')) if os.path.exists('results/review1/clean_val.json') else {}
for det in ['y11s', 'y8s']:
    runs = [f'{det}_stretchcv_s{s}' for s in (42, 123, 3407)]
    if not all(done(r) for r in runs) or det in cv: continue
    aps = [test_ap(r, 'data/splits/highrpd_stretch_cleanval.yaml') for r in runs]
    subprocess.run([sys.executable, 'code/18_revision_analyses.py', f'{det}_stretchcv', ','.join(runs), '--split', 'split_stretchclean'], check=True)
    R = json.load(open(f'results/revision/{det}_stretchcv/revision.json')); key = f"t{R['t_sel']:.2f}"
    cv[det] = dict(runs=runs, t_sel=R['t_sel'], map50=[float(np.mean([a['map50'] for a in aps])), float(np.std([a['map50'] for a in aps], ddof=1))],
                   ap50_cls=np.mean([a['ap50_cls'] for a in aps], axis=0).tolist(), tile=R[key]['tile'], group=R[key]['group'],
                   group_ci=R[key]['group_ci'])
    json.dump(cv, open('results/review1/clean_val.json', 'w'), indent=1); print(det, 'clean validation', cv[det]['map50'], cv[det]['t_sel'], flush=True)

# ---------------------------------------------------------------- alternative partitions
GT = pd.read_csv('results/tiles_gt_inventory.csv'); blocks = pd.read_csv('results/stretch_blocks.csv').set_index('src').block
COMP = ['L_line', 'A_block', 'A_pit', 'N_pit']
lab = lambda stems: {s: [b + (1.0,) for b in read_yolo_txt(f'data/HighRPD/labels/{s}.txt')] for s in stems}


def evaluate(run, col, yaml, ref=None, t_fix=None):
    tr, va, te = (GT[GT[col] == p].reset_index(drop=True) for p in ('train', 'val', 'test'))
    if ref is None:
        Ft = RA.features(lab(tr.stem), list(tr.stem)); ref = {k: float(np.percentile(Ft[k][Ft[k] > 0], 95)) for k in COMP}
        ref['P95_raw'] = float(np.percentile(vmps_raw(Ft, ref), 95))
    sc = lambda F: (np.asarray(vmps_raw(F, ref)), np.asarray(vmps(F, ref)))
    P = RA.predict_cache(run, list(va.stem) + list(te.stem), 'data/HighRPD/images', 'highrpd', '0')
    gv = sc(RA.features(lab(va.stem), list(va.stem)))
    q = {t: RA.agree(*gv, *sc(RA.features(P, list(va.stem), t)))['qwk'] for t in RA.GRID}; t_sel = max(q, key=q.get) if t_fix is None else t_fix
    stems = list(te.stem); src = te.src.values
    Fg = RA.features(lab(stems), stems); gr, g = sc(Fg); Gref = RA.group_table(Fg, g, stems, src)
    Fp = RA.features(P, stems, t_sel); pr, p = sc(Fp); Gp = RA.group_table(Fp, p, stems, src).loc[Gref.index]
    ndet = pd.Series(Fp.n_boxes.values > 0, index=stems).groupby(src).sum().loc[Gref.index].values
    at = RA.agree(gr, g, pr, p); ag = RA.agree(Gref.S_VMPS.values, Gref.S_VMPS.values, Gp.S_VMPS.values, Gp.S_VMPS.values)
    S_ref, S_det = Gref.S_VMPS.values, Gp.S_VMPS.values
    rho_cnt = spearmanr(S_ref, ndet).correlation; gblk = Gref.index.map(blocks).values
    def fn(idx):
        a, b = spearmanr(S_ref[idx], S_det[idx]).correlation, spearmanr(S_ref[idx], ndet[idx]).correlation
        return dict(rho=a, rho_count=b, diff=a - b)
    ci = RA.boot(gblk, fn, 1000)
    out = dict(run=run, partition=col, t_sel=float(t_sel), frames=len(Gref), blocks=int(len(set(gblk))), tile_rho=at['spearman'], tile_qwk=at['qwk'],
               frame_rho=ag['spearman'], frame_qwk=ag['qwk'], frame_top10_recall=ag['topk_recall'], rho_count=float(rho_cnt),
               diff=float(ag['spearman'] - rho_cnt), ci=ci, ref=ref, q_val={f'{t:.2f}': float(v) for t, v in q.items()})
    out.update(test_ap(run, yaml)); return out


alt = json.load(open('results/review1/alt_eval.json')) if os.path.exists('results/review1/alt_eval.json') else {'parts': {}}
if 'main' not in alt['parts']:
    alt['parts']['main'] = evaluate('y11s_stretch_s42', 'split_stretch', 'data/splits/highrpd_stretch.yaml')
for k in (1, 2, 3, 4):
    run = f'y11s_alt{k}_s42'
    if done(run) and f'alt{k}' not in alt['parts']:
        alt['parts'][f'alt{k}'] = evaluate(run, f'split_alt{k}', f'data/splits/highrpd_alt{k}.yaml')
        print(run, {x: round(alt['parts'][f'alt{k}'][x], 3) for x in ('map50', 'frame_rho', 'diff', 't_sel')}, flush=True)
A = [v for n, v in alt['parts'].items() if n.startswith('alt')]
if len(A) == 4:
    alt['frame_rho'] = [v['frame_rho'] for v in A]; alt['diff'] = [v['diff'] for v in A]; alt['map50'] = [v['map50'] for v in A]
json.dump(alt, open('results/review1/alt_eval.json', 'w'), indent=1, default=float)
