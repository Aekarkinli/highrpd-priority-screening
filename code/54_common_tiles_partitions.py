"""Comparison on common tiles for the main and the four alternative stretch-separated partitions (YOLO11s, three
training runs each). For each partition the common tiles are the frame-separated test tiles that lie in the validation
or test subset of the stretch-separated partition, so neither model was trained on them. The stretch-separated model
used its validation tiles for checkpoint and threshold selection, which can only favour it; the comparison is
therefore repeated on the common tiles of its test subset alone.
Output: results/review1/common_tiles_partitions.json"""
import os, json, numpy as np, pandas as pd
from ultralytics import YOLO

G = pd.read_csv('results/tiles_gt_inventory.csv')
PARTS = {'main': ('split_stretch', 'y11s_stretch_s{}')}
PARTS.update({f'alt{k}': (f'split_alt{k}', f'y11s_alt{k}_s{{}}') for k in (1, 2, 3, 4)})
SEEDS = (42, 123, 3407)
OUT = 'results/review1/common_tiles_partitions.json'
out = json.load(open(OUT)) if os.path.exists(OUT) else {}


def yaml_for(name, stems):
    with open(f'data/splits/{name}.txt', 'w') as f: f.write('\n'.join(os.path.abspath(f'data/HighRPD/images/{s}.jpg') for s in stems) + '\n')
    with open(f'data/splits/{name}.yaml', 'w') as f:
        f.write(f'names:\n  0: line\n  1: block\n  2: pit\npath: {os.path.abspath("data/splits")}\ntrain: {name}.txt\nval: {name}.txt\ntest: {name}.txt\n')
    return f'data/splits/{name}.yaml'


for p, (col, pat) in PARTS.items():
    for subset, keep in (('val_test', ['val', 'test']), ('test', ['test'])):
        key = f'{p}_{subset}'
        if key in out: continue
        C = G[(G.split_source == 'test') & (G[col].isin(keep))]
        y = yaml_for(f'common_{key}', list(C.stem))
        res = dict(n_tiles=int(len(C)), n_frames=int(C.src.nunique()))
        for model, mpat in (('frame_separated', 'y11s_source_s{}'), ('stretch_separated', pat)):
            ap = []
            for s in SEEDS:
                run = mpat.format(s)
                v = YOLO(f'runs/{run}/weights/best.pt').val(data=y, split='test', imgsz=640, batch=8, plots=False, verbose=False,
                                                            project='runs/_val', name=f'{run}_common_{key}', exist_ok=True, half=True, workers=0)
                ap.append(float(v.box.map50))
            res[model] = ap
        res['difference'] = [a - b for a, b in zip(res['frame_separated'], res['stretch_separated'])]
        out[key] = res
        print(key, res['n_tiles'], np.round(np.mean(res['frame_separated']), 3), np.round(np.mean(res['stretch_separated']), 3), flush=True)
        json.dump(out, open(OUT, 'w'), indent=1)
