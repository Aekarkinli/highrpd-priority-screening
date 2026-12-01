"""Separates image resolution from tile coverage in the zero-shot application to UAV-PDD2023.
A third tiling cuts each native quadrant (about 3 mm GSD) into the same 2 x 2 grid of footprints as the resolution-
matched tiling, so that each tile covers the same pavement (about 4 x 4 m, 1344 x 1344 native pixels, padded in black
where the quadrant ends) and carries the same clipped annotations. The HighRPD detectors are applied at an input size of
1344 pixels, i.e. at native resolution. Compared with the resolution-matched tiles (same footprint, 6.3 mm) this
isolates the resolution; compared with the native 2 x 2 m tiles (3 mm) it isolates coverage and box truncation.
Outputs: data/uavpdd_tiles_n4/{images,labels}, results/review1/external_coverage.json"""
import os, sys, json, shutil, numpy as np, pandas as pd
from importlib import import_module
from PIL import Image
sys.path.insert(0, 'code'); from inventory import *
RA = import_module('18_revision_analyses')

N = 1344; OUT = 'data/uavpdd_tiles_n4'; os.makedirs(f'{OUT}/images', exist_ok=True); os.makedirs(f'{OUT}/labels', exist_ok=True)
U = pd.read_csv('results/uavpdd_tiles_gsd_index.csv'); us = list(U.stem)
for img in U.image.unique():
    im = Image.open(f'data/uavpdd_yolo/images/{img}.jpg').convert('RGB'); W, H = im.size
    for i in range(2):
        for j in range(2):
            stem = f'{img}_g{i}{j}'
            if not os.path.exists(f'{OUT}/images/{stem}.jpg'):
                t = Image.new('RGB', (N, N)); t.paste(im.crop((j * N, i * N, min(j * N + N, W), min(i * N + N, H))), (0, 0)); t.save(f'{OUT}/images/{stem}.jpg', quality=95)
            shutil.copy(f'data/uavpdd_tiles_gsd/labels/{stem}.txt', f'{OUT}/labels/{stem}.txt')
with open(f'{OUT}/all.txt', 'w') as f: f.write(''.join(os.path.abspath(f'{OUT}/images/{s}.jpg') + '\n' for s in us))
with open(f'{OUT}/uavpdd_tiles_n4_all.yaml', 'w') as f:
    f.write(f'names:\n  0: line\n  1: block\n  2: pit\npath: {os.path.abspath(OUT)}\ntrain: all.txt\nval: all.txt\ntest: all.txt\n')

from ultralytics import YOLO
UG = RA.features({s: [b + (1.0,) for b in read_yolo_txt(f'{OUT}/labels/{s}.txt')] for s in us}, us); ugr, ug = RA.score(UG)
UGg = RA.group_table(UG, ug, us, U.view.values); empty = (UG.n_boxes == 0).values
res = {}
for det in ['y11s', 'y8s']:
    T = json.load(open(f'results/revision/{det}_stretch/revision.json'))['t_sel']; L = []
    for seed in [42, 123, 3407]:
        run = f'{det}_stretch_s{seed}'; m = YOLO(f'runs/{run}/weights/best.pt')
        v = m.val(data=f'{OUT}/uavpdd_tiles_n4_all.yaml', split='test', imgsz=N, batch=4, plots=False, verbose=False, project='runs/_val', name=f'{run}_n4', exist_ok=True, half=True, workers=0)
        path = f'results/runs/{run}/pred_uavpdd_n4_conf005.json'
        if os.path.exists(path): P = json.load(open(path))
        else:
            P = {}; paths = [os.path.abspath(f'{OUT}/images/{s}.jpg') for s in us]
            for k in range(0, len(paths), 8):
                for r in m.predict(paths[k:k + 8], imgsz=N, conf=0.05, iou=0.7, verbose=False, half=True):
                    b = r.boxes; P[os.path.splitext(os.path.basename(r.path))[0]] = [[int(c), *map(float, x), float(p)] for c, x, p in zip(b.cls.cpu().numpy(), b.xywhn.cpu().numpy(), b.conf.cpu().numpy())]
            json.dump(P, open(path, 'w'))
        Fp = RA.features(P, us, T); pr, p = RA.score(Fp); Gp = RA.group_table(Fp, p, us, U.view.values).loc[UGg.index]
        at = RA.agree(ugr, ug, pr, p); ag = RA.agree(UGg.S_VMPS.values, UGg.S_VMPS.values, Gp.S_VMPS.values, Gp.S_VMPS.values)
        L.append(dict(map50=float(v.box.map50), ap50_line=float(v.box.ap50[0]), ap50_block=float(v.box.ap50[1]), ap50_pit=float(v.box.ap50[2]),
                      tile_rho=at['spearman'], tile_qwk=at['qwk'], view_rho=ag['spearman'], view_qwk=ag['qwk'],
                      empty_with_detection=float((Fp.n_boxes.values[empty] > 0).mean())))
        print(run, {k: round(x, 3) for k, x in L[-1].items()}, flush=True)
    res[det] = {k: [float(np.mean([x[k] for x in L])), float(np.std([x[k] for x in L], ddof=1))] for k in L[0]}
res['tiles'] = len(us); res['empty_tiles'] = int(empty.sum())
json.dump(res, open('results/review1/external_coverage.json', 'w'), indent=1); print(json.dumps(res))
