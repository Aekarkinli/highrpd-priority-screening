"""Image-based crack centrelines for a sample of annotated line cracks, extracted independently of the box geometry.
For each sampled line box a search window is formed by enlarging the box by half its size on every side (at least 24 px).
Dark thin structures are enhanced by a morphological black-hat filter (disc radius 5 px) on the grey image, thresholded
at the 92nd percentile of the window response, cleaned of components smaller than 25 px, and skeletonised. Skeleton
components that touch the annotated box are kept, so the box only identifies which crack is meant while the extent is
read from the image, also where the crack continues beyond the box. Overlays are written for visual verification.
Usage: python code/35_centerline_extract.py [n_instances]
Outputs: results/review1/centerline/instances.csv, results/review1/centerline/overlays/*.png"""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, 'code'); from inventory import read_yolo_txt
from PIL import Image, ImageDraw
from skimage.morphology import black_tophat, disk, skeletonize, remove_small_objects
from scipy import ndimage as ndi

S = 640; OUT = 'results/review1/centerline'; os.makedirs(f'{OUT}/overlays', exist_ok=True)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 120


def skel_length(sk):
    y, x = np.nonzero(sk); P = set(zip(y.tolist(), x.tolist())); L = 0.0
    for i, j in P:
        for di, dj, w in ((0, 1, 1.0), (1, 0, 1.0), (1, 1, 2 ** 0.5), (1, -1, 2 ** 0.5)):
            if (i + di, j + dj) in P: L += w
    return L


def extract(gray, box):
    x0, y0, x1, y1 = box; w, h = x1 - x0, y1 - y0
    px, py = max(24, w / 2), max(24, h / 2)
    X0, Y0, X1, Y1 = int(max(0, x0 - px)), int(max(0, y0 - py)), int(min(S, x1 + px)), int(min(S, y1 + py))
    win = gray[Y0:Y1, X0:X1].astype(float)
    valid = win > 8                                             # exclude black padding
    bh = black_tophat(win, disk(5)); bh[~valid] = 0
    thr = np.percentile(bh[valid], 92) if valid.any() else np.inf
    m = remove_small_objects(bh > thr, 25)
    sk = skeletonize(m)
    lab, n = ndi.label(sk, structure=np.ones((3, 3)))
    inbox = np.zeros_like(sk); inbox[int(y0 - Y0):int(y1 - Y0), int(x0 - X0):int(x1 - X0)] = True
    keep = np.zeros_like(sk)
    for k in range(1, n + 1):
        c = lab == k
        if (c & inbox).sum() >= 0.3 * c.sum(): keep |= c
    L = skel_length(keep); Lin = skel_length(keep & inbox)
    return keep, (X0, Y0, X1, Y1), L, Lin


def main():
    GT = pd.read_csv('results/tiles_gt_inventory.csv')
    test = GT[GT.split_stretch == 'test']
    rows = []
    for st in test.stem:
        for b in read_yolo_txt(f'data/HighRPD/labels/{st}.txt'):
            if int(b[0]) == 0:
                _, x, y, w, h = b[:5]; rows.append(dict(stem=st, x0=(x - w / 2) * S, y0=(y - h / 2) * S, x1=(x + w / 2) * S, y1=(y + h / 2) * S))
    B = pd.DataFrame(rows); B['diag'] = np.hypot(B.x1 - B.x0, B.y1 - B.y0); B['aspect'] = np.minimum(B.x1 - B.x0, B.y1 - B.y0) / np.maximum(B.x1 - B.x0, B.y1 - B.y0)
    B = B[B.diag >= 40]
    B['stratum'] = pd.qcut(B.aspect, 3, labels=['elongated', 'intermediate', 'square']).astype(str) + '_' + pd.qcut(B.diag, 2, labels=['short', 'long']).astype(str)
    smp = B.groupby('stratum', group_keys=False).apply(lambda d: d.sample(min(len(d), N // 6), random_state=11)).reset_index(drop=True)
    out = []
    for i, r in smp.iterrows():
        img = Image.open(f'data/HighRPD/images/{r.stem}.jpg').convert('RGB'); gray = np.asarray(img.convert('L'))
        keep, (X0, Y0, X1, Y1), L, Lin = extract(gray, (r.x0, r.y0, r.x1, r.y1))
        crop = img.crop((X0, Y0, X1, Y1)); sc = max(1, int(round(320 / max(crop.size))))
        crop = crop.resize((crop.size[0] * sc, crop.size[1] * sc), Image.NEAREST)
        ov = np.asarray(crop).copy(); kk = np.kron(keep, np.ones((sc, sc), bool)).astype(bool)
        raw = crop.copy()
        ov[kk] = [255, 0, 0]; ovim = Image.fromarray(ov); d = ImageDraw.Draw(ovim)
        d.rectangle([(r.x0 - X0) * sc, (r.y0 - Y0) * sc, (r.x1 - X0) * sc, (r.y1 - Y0) * sc], outline=(0, 200, 255), width=2)
        pair = Image.new('RGB', (raw.size[0] * 2 + 10, raw.size[1]), 'white'); pair.paste(raw, (0, 0)); pair.paste(ovim, (raw.size[0] + 10, 0))
        fn = f'L{i:03d}.png'; pair.save(f'{OUT}/overlays/{fn}')
        out.append(dict(id=f'L{i:03d}', **r.to_dict(), skel_len_px=L, skel_len_in_box_px=Lin, overlay=fn))
    pd.DataFrame(out).to_csv(f'{OUT}/instances.csv', index=False); print(len(out), 'instances')


if __name__ == '__main__': main()
