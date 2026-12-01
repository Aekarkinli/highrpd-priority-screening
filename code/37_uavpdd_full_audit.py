"""Exhaustive overlap audit of the sequence-separated UAV-PDD2023 partition.
Every pair of images in different subsets is registered irrespective of the distance of their view identifiers, with the
procedure and acceptance rule of code/32_uavpdd_view_audit.py (1/4 scale, SIFT 4000, ratio test, RANSAC similarity,
at least 30 inliers and a scale between 0.8 and 1.25, any rotation), so that revisits of the same pavement by a later
pass would also be found.
Outputs: results/review1/uavpdd_full_audit_pairs.csv, results/review1/uavpdd_full_audit.json"""
import json, numpy as np, pandas as pd, cv2
from multiprocessing import Pool

U = pd.read_csv('results/uavpdd_tiles_index.csv')
I = U.groupby('image').agg(view=('view', 'first'), split=('split_seq', 'first')); I = I[I.split != 'drop']


def feats(img):
    im = cv2.resize(cv2.imread(f'data/external/JPEGImages/{img}.jpg', cv2.IMREAD_GRAYSCALE), None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    kp, des = cv2.SIFT_create(nfeatures=4000).detectAndCompute(im, None)
    return img, np.float32([k.pt for k in kp]), (des if des is not None else np.zeros((0, 128), np.float32))


def match(args):
    (a, pa, da), (b, pb, db) = args; r = dict(img_a=a, img_b=b, inliers=0, scale=np.nan)
    if len(da) > 20 and len(db) > 20:
        fl = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=48))
        m = [x for x, y in (p for p in fl.knnMatch(da, db, k=2) if len(p) == 2) if x.distance < 0.75 * y.distance]
        if len(m) >= 12:
            M, inl = cv2.estimateAffinePartial2D(pa[[x.queryIdx for x in m]], pb[[x.trainIdx for x in m]], method=cv2.RANSAC, ransacReprojThreshold=4.0)
            if M is not None: r.update(inliers=int(inl.sum()), scale=float(np.hypot(M[0, 0], M[1, 0])))
    return r


if __name__ == '__main__':
    with Pool(6) as p: F = {f[0]: f for f in p.map(feats, list(I.index))}
    imgs = list(I.index); jobs = []
    for i, a in enumerate(imgs):
        for b in imgs[i + 1:]:
            if I.split[a] != I.split[b]: jobs.append((F[a], F[b]))
    print('pairs', len(jobs), flush=True)
    with Pool(6) as p: rows = p.map(match, jobs, chunksize=200)
    P = pd.DataFrame(rows); P['split_a'] = P.img_a.map(I.split); P['split_b'] = P.img_b.map(I.split)
    P['gap'] = (P.img_a.map(I.view) - P.img_b.map(I.view)).abs()
    P.to_csv('results/review1/uavpdd_full_audit_pairs.csv', index=False)
    Fl = P[(P.inliers >= 30) & P.scale.between(0.8, 1.25)]
    out = dict(images=len(imgs), pairs=len(P), flagged=len(Fl), flagged_gap_gt10=int((Fl.gap > 10).sum()), max_inliers=int(P.inliers.max()),
               inliers_p999=float(P.inliers.quantile(0.999)), flagged_pairs=Fl.to_dict('records'))
    json.dump(out, open('results/review1/uavpdd_full_audit.json', 'w'), indent=1, default=float)
    print({k: v for k, v in out.items() if k != 'flagged_pairs'})
