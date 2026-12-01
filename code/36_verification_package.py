"""Builds a self-contained HTML page for two visual verification tasks carried out by an author.
Task A (extent): 75 test tiles of the stretch-separated partition, stratified by dominant class (40 line, 20 block,
15 pit). The annotated boxes are drawn for orientation; the rater traces every line crack along its centre, continuing
beyond the box where the crack continues, and outlines the affected area of block cracking and potholes.
Task B (detections on unannotated pavement): 150 resolution-matched UAV-PDD2023 tiles with at least one detection of
YOLO11s (seed 42) at the operating threshold, 110 without any annotation of the six original classes and 40 with
annotated distress as blinded controls, in random order. Only the detection boxes are shown, and the rater states
whether the boxed areas contain distress, only repairs or sealed cracks, no distress, or cannot be judged.
Outputs: revision/verification/verify.html, results/review1/verification_items.json"""
import os, io, json, base64, random, numpy as np, pandas as pd, xml.etree.ElementTree as ET
import sys; sys.path.insert(0, 'code'); from inventory import read_yolo_txt
from PIL import Image

S = 640; OUT = 'revision/verification'; os.makedirs(OUT, exist_ok=True)
rng = random.Random(2026)
T_SEL = json.load(open('results/revision/y11s_stretch/revision.json'))['t_sel']


def b64(path):
    im = Image.open(path).convert('RGB'); buf = io.BytesIO(); im.save(buf, 'JPEG', quality=90)
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()


# ---------------------------------------------------------------- task A
GT = pd.read_csv('results/tiles_gt_inventory.csv'); te = GT[GT.split_stretch == 'test'].copy()
dom = te[['N_line', 'N_block', 'N_pit']].idxmax(axis=1)
A = pd.concat([te[(dom == 'N_line') & te.N_line.between(1, 4) & (te.N_block == 0)].sample(40, random_state=21),
               te[(dom == 'N_block') & te.N_block.between(1, 3)].sample(20, random_state=22),
               te[(te.N_pit > 0) & (te.n <= 6)].sample(15, random_state=23)]).drop_duplicates('stem')
itemsA = []
for r in A.itertuples():
    boxes = [[int(b[0]), *[float(v) for v in b[1:5]]] for b in read_yolo_txt(f'data/HighRPD/labels/{r.stem}.txt')]
    itemsA.append(dict(id='A_' + r.stem, task='A', stem=r.stem, boxes=boxes, img=b64(f'data/HighRPD/images/{r.stem}.jpg')))
rng.shuffle(itemsA)

# ---------------------------------------------------------------- task B
U = pd.read_csv('results/uavpdd_tiles_gsd_index.csv')
P = json.load(open('results/runs/y11s_stretch_s42/pred_uavpdd_gsd_matched_conf005.json'))
orig = {}                                     # number of boxes of all six original classes per resampled tile
F = 3.0 / 6.3
for img in U.image.unique():
    root = ET.parse(f'data/external/Annotations/{img}.xml').getroot(); W = int(root.find('size/width').text); H = int(root.find('size/height').text)
    w2, h2 = round(W * F), round(H * F); bx = []
    for o in root.findall('object'):
        bb = o.find('bndbox'); x1, y1, x2, y2 = [float(bb.find(k).text) * F for k in ('xmin', 'ymin', 'xmax', 'ymax')]; bx.append((o.find('name').text, x1, y1, x2, y2))
    for i in range(2):
        for j in range(2):
            x0, y0 = j * S, i * S; n = {}
            for c, x1, y1, x2, y2 in bx:
                if min(x2, x0 + S, w2) - max(x1, x0) >= 4 and min(y2, y0 + S, h2) - max(y1, y0) >= 4: n[c] = n.get(c, 0) + 1
            orig[f'{img}_g{i}{j}'] = n
U['n_orig'] = U.stem.map(lambda s: sum(orig.get(s, {}).values())); U['n_repair'] = U.stem.map(lambda s: orig.get(s, {}).get('Repair', 0))
U['det'] = U.stem.map(lambda s: [d for d in P.get(s, []) if d[5] >= T_SEL])
U['n_det'] = U.det.map(len)
U = U[U.valid_fraction >= 0.5]
empty = U[(U.n_orig == 0) & (U.n_det > 0)]; ctrl = U[(U.n > 0) & (U.n_det > 0)]
B = pd.concat([empty.sample(110, random_state=31).assign(group='unannotated'), ctrl.sample(40, random_state=32).assign(group='control')])
itemsB = []
for r in B.itertuples():
    itemsB.append(dict(id='B_' + r.stem, task='B', stem=r.stem, boxes=[[int(d[0]), d[1], d[2], d[3], d[4]] for d in r.det],
                       img=b64(f'data/uavpdd_tiles_gsd/images/{r.stem}.jpg')))
rng.shuffle(itemsB)
key = dict(threshold=T_SEL, A=[dict(id=i['id'], stem=i['stem']) for i in itemsA],
           B=[dict(id='B_' + r.stem, stem=r.stem, group=r.group, n_det=int(r.n_det), n_repair=int(r.n_repair)) for r in B.itertuples()],
           pool=dict(unannotated_with_detection=len(empty), annotated_with_detection=len(ctrl),
                     unannotated=int((U.n_orig == 0).sum()), all_valid=len(U)))
json.dump(key, open('results/review1/verification_items.json', 'w'), indent=1)

html = open('code/verification_template.html', encoding='utf-8').read()
html = html.replace('/*ITEMS*/', 'const ITEMS = ' + json.dumps(itemsA + itemsB) + ';')
open(f'{OUT}/verify.html', 'w', encoding='utf-8').write(html)
print('task A', len(itemsA), 'task B', len(itemsB), 'pool', key['pool'], 'MB', round(os.path.getsize(f'{OUT}/verify.html') / 1e6, 1))
