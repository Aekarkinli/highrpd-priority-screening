"""Builds a self-contained HTML page for tracing distress extent inside single annotated boxes of HighRPD test tiles.
Sample: 40 line-crack boxes, 20 block-crack boxes and 15 pothole boxes drawn at random from the annotations of the
stretch-separated test tiles (one box per tile, boxes with a side below 8 px or a line-crack diagonal below 40 px
excluded because they cannot be traced). Each item shows the box with a margin, enlarged. The rater traces the crack
centreline inside the box (line cracks) or outlines the affected area inside the box (block cracking, potholes).
Outputs: revision/verification/trace.html, results/review1/trace_items.json"""
import os, io, json, base64, random, numpy as np, pandas as pd
import sys; sys.path.insert(0, 'code'); from inventory import read_yolo_txt
from PIL import Image

S = 640; OUT = 'revision/verification'; os.makedirs(OUT, exist_ok=True)
rng = random.Random(2027)
GT = pd.read_csv('results/tiles_gt_inventory.csv'); te = GT[GT.split_stretch == 'test']
rows = []
for stem in te.stem:
    for k, b in enumerate(read_yolo_txt(f'data/HighRPD/labels/{stem}.txt')):
        c = int(b[0]); x, y, w, h = [float(v) * S for v in b[1:5]]
        rows.append(dict(stem=stem, k=k, cls=c, x=x, y=y, w=w, h=h, diag=float(np.hypot(w, h))))
B = pd.DataFrame(rows)
ok = (B[['w', 'h']].min(axis=1) >= 8) & ((B.cls != 0) | (B.diag >= 40))
pool = {c: B[ok & (B.cls == c)] for c in range(3)}
N = {0: 40, 1: 20, 2: 15}; chosen = []; used = set()
for c in (2, 1, 0):                                    # rarest class first, so that every tile is used once
    P = pool[c].sample(frac=1, random_state=40 + c)
    for r in P.itertuples():
        if r.stem in used: continue
        chosen.append(r); used.add(r.stem)
        if sum(1 for q in chosen if q.cls == c) == N[c]: break
items = []
for r in chosen:
    m = max(24.0, 0.25 * max(r.w, r.h))
    x0, y0 = max(0, int(r.x - r.w / 2 - m)), max(0, int(r.y - r.h / 2 - m))
    x1, y1 = min(S, int(np.ceil(r.x + r.w / 2 + m))), min(S, int(np.ceil(r.y + r.h / 2 + m)))
    im = Image.open(f'data/HighRPD/images/{r.stem}.jpg').convert('RGB').crop((x0, y0, x1, y1))
    buf = io.BytesIO(); im.save(buf, 'JPEG', quality=92)
    items.append(dict(id=f'T_{r.stem}_{r.k}', stem=r.stem, k=int(r.k), cls=int(r.cls), crop=[x0, y0, x1, y1],
                      box=[r.x - r.w / 2, r.y - r.h / 2, r.x + r.w / 2, r.y + r.h / 2],
                      img='data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()))
rng.shuffle(items)
key = dict(filter='side >= 8 px; line diagonal >= 40 px; one box per tile',
           pool={int(c): int(len(pool[c])) for c in pool}, all_boxes={int(c): int((B.cls == c).sum()) for c in range(3)},
           items=[{k: v for k, v in i.items() if k != 'img'} for i in items])
json.dump(key, open('results/review1/trace_items.json', 'w'), indent=1)
html = open('code/trace_template.html', encoding='utf-8').read().replace('/*ITEMS*/', 'const ITEMS = ' + json.dumps(items) + ';')
open(f'{OUT}/trace.html', 'w', encoding='utf-8').write(html)
print('items', {c: sum(1 for i in items if i['cls'] == c) for c in range(3)}, 'pool', key['pool'],
      'MB', round(os.path.getsize(f'{OUT}/trace.html') / 1e6, 2))
