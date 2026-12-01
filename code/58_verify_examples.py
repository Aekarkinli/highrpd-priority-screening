"""Candidate example tiles for the help page of the blind check (code/56_make_verify_c.py): eligible UAV-PDD2023 tiles
that are not among the tiles to be judged, chosen from the dataset annotations (cracks, alligator cracks, potholes,
repairs, no annotation and no detection). Writes contact sheets for choosing the examples by eye.
Usage: python code/58_verify_examples.py  -> scratch contact sheets in results/review1/verify_c_candidates/"""
import os, json, numpy as np, pandas as pd, xml.etree.ElementTree as ET
from PIL import Image, ImageDraw

F, S = 3.0 / 6.3, 640; NAT = S / F
OUTD = 'results/review1/verify_c_candidates'; os.makedirs(OUTD, exist_ok=True)
U = pd.read_csv('results/uavpdd_tiles_gsd_index.csv'); U = U[U.valid_fraction >= 0.99].reset_index(drop=True)
shown = set(json.load(open('results/review1/verify_c_items.json'))['shown'])
P0 = json.load(open('results/runs/y11s_stretch_s42/pred_uavpdd_gsd_matched_conf005.json'))
rows = []
for r in U.itertuples():
    if r.stem in shown: continue
    root = ET.parse(f'data/external/Annotations/{r.image}.xml').getroot()
    x0, y0 = r.col * NAT, r.row * NAT; obj = []
    for o in root.findall('object'):
        bb = o.find('bndbox'); b = [float(bb.find(k).text) for k in ('xmin', 'ymin', 'xmax', 'ymax')]
        ix = min(b[2], x0 + NAT) - max(b[0], x0); iy = min(b[3], y0 + NAT) - max(b[1], y0)
        if ix > 20 and iy > 20: obj.append((o.find('name').text, [b[0] - x0, b[1] - y0, b[2] - x0, b[3] - y0]))
    ndet = sum(d[5] >= 0.15 for d in P0.get(r.stem, []))
    rows.append(dict(stem=r.stem, image=r.image, row=r.row, col=r.col, names=[n for n, _ in obj], boxes=obj, ndet=ndet))
D = pd.DataFrame(rows)
cracks = {'Longitudinal crack', 'Transverse crack', 'Oblique crack'}
cat = {'crack': D[D.names.map(lambda n: len(n) > 0 and set(n) <= cracks)],
       'alligator': D[D.names.map(lambda n: 'Alligator crack' in n and 'Repair' not in n)],
       'pothole': D[D.names.map(lambda n: 'Pothole' in n)],
       'repair': D[D.names.map(lambda n: len(n) > 0 and set(n) == {'Repair'})],
       'none': D[(D.names.map(len) == 0) & (D.ndet == 0)]}
pick = {}
for c, d in cat.items():
    d = d.sample(min(8, len(d)), random_state=5); pick[c] = d.to_dict('records')
    sheet = Image.new('RGB', (4 * 420, 2 * 440), 'white'); dr = ImageDraw.Draw(sheet)
    for k, r in enumerate(pick[c]):
        im = Image.open(f'data/external/JPEGImages/{r["image"]}.jpg').convert('RGB')
        x0, y0 = int(round(r['col'] * NAT)), int(round(r['row'] * NAT))
        t = im.crop((x0, y0, min(im.width, int(x0 + NAT)), min(im.height, int(y0 + NAT))))
        g = ImageDraw.Draw(t)
        for n, b in r['boxes']: g.rectangle(b, outline=(255, 0, 0), width=6)
        t.thumbnail((420, 420)); X, Y = (k % 4) * 420, (k // 4) * 440; sheet.paste(t, (X, Y)); dr.text((X + 4, Y + 422), f'{k} {r["stem"]}', fill='black')
    sheet.save(f'{OUTD}/{c}.jpg', quality=85)
    print(c, len(d), 'of', len(cat[c]))
json.dump({c: [{k: v for k, v in r.items()} for r in v] for c, v in pick.items()}, open(f'{OUTD}/candidates.json', 'w'), indent=1, default=str)
