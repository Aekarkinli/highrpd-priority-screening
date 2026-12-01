"""Alternative stretch-separated partitions of HighRPD for repeated spatial partitioning.
The blocks, buffer and selection objective of code/17_make_stretch_split.py are reused. Overlap edges are the registered
pairs of the sequence registration with any rotation (scale within 5 %, at least 30 inliers), the pairs flagged by the
exhaustive audit and all pairs within three positions of one run. Among the 200 candidate assignments, the four with the
lowest objective whose test frames share at most 30 % of their frames with the test frames of the main partition and of
every alternative already chosen are kept.
Outputs: data/splits/alt{k}_{train,val,test}.txt and highrpd_alt{k}.yaml, columns split_alt{k} in
results/tiles_gt_inventory.csv, results/review1/alt_splits.json"""
import re, os, json, numpy as np, pandas as pd, yaml

ROOT = os.path.abspath('data/HighRPD'); OUT = 'data/splits'; BLOCK = 16; BUF_GAP = 3; K = 4
T = pd.read_csv('results/tiles_index.csv')
O = pd.read_csv('results/frame_overlap_pairs.csv')
O = O[(O.inliers >= 30) & ((O.scale - 1).abs() < 0.05)]
A = pd.read_csv('results/overlap_audit_pairs.csv')
A = A[(A.inliers >= 30) & ((A.scale - 1).abs() < 0.05)]


def parse(s):
    m = re.match(r'(DJI|dji)_(\d{14})_(\d{4})', s)
    if m: return m.group(1), int(m.group(3))
    m = re.match(r'1x(\d+)', s); return '1x', int(m.group(1))


G = T.groupby('src').agg(tiles=('stem', 'size'), n0=('n0', 'sum'), n1=('n1', 'sum'), n2=('n2', 'sum')).reset_index()
G[['series', 'idx']] = G.src.apply(lambda s: pd.Series(parse(s)))
G = G.sort_values(['series', 'idx']).reset_index(drop=True)
G['run'] = ''; G['block'] = ''
for ser, d in G.groupby('series'):
    if ser == 'dji':
        G.loc[d.index, 'run'] = ser + '_' + d.idx.astype(str); continue
    r = (d.idx.diff().fillna(1) > BUF_GAP).cumsum()
    G.loc[d.index, 'run'] = ser + '_r' + r.astype(str)
    for rr, dd in d.groupby(r):
        k = np.arange(len(dd)) // BLOCK
        G.loc[dd.index, 'block'] = ser + '_r' + str(rr) + '_b' + pd.Series(k, index=dd.index).astype(str)
G.loc[G.series == 'dji', 'block'] = 'dji_' + G.loc[G.series == 'dji', 'idx'].astype(str)

edges = set()
for a, b in list(zip(O.src_a, O.src_b)) + list(zip(A.src_a, A.src_b)): edges.add((a, b)); edges.add((b, a))
for run, d in G.groupby('run'):
    s = list(d.src); ix = list(d.idx)
    for i in range(len(s)):
        for j in range(i + 1, len(s)):
            if ix[j] - ix[i] <= BUF_GAP: edges.add((s[i], s[j])); edges.add((s[j], s[i]))
nbr = {}
for a, b in edges: nbr.setdefault(a, set()).add(b)
n_all = len(T); blocks = G.groupby('block').agg(tiles=('tiles', 'sum')).reset_index()


def assign(seed):
    rng = np.random.default_rng(seed); order = rng.permutation(blocks.block.values)
    lab, cum = {}, {'test': 0, 'val': 0}
    for b in order:
        t = int(blocks.loc[blocks.block == b, 'tiles'].iloc[0])
        if cum['test'] < 0.16 * n_all: lab[b] = 'test'; cum['test'] += t
        elif cum['val'] < 0.16 * n_all: lab[b] = 'val'; cum['val'] += t
        else: lab[b] = 'train'
    sp = G.block.map(lab).values.copy(); S = dict(zip(G.src, sp))
    for i, s in enumerate(G.src):
        nb = nbr.get(s, ())
        if sp[i] == 'train' and any(S[x] in ('val', 'test') for x in nb): sp[i] = 'drop'
        elif sp[i] == 'val' and any(S[x] == 'test' for x in nb): sp[i] = 'drop'
    return sp


cands = []
for seed in range(200):
    sp = assign(seed); m = T.src.map(dict(zip(G.src, sp)))
    kept = T[m != 'drop']; tk = kept[['n0', 'n1', 'n2']].sum().values; nk = len(kept); dev = 0
    for name, target in [('train', .7), ('val', .15), ('test', .15)]:
        sub = T[m == name]; dev += np.abs(sub[['n0', 'n1', 'n2']].sum().values / tk - target).sum() + abs(len(sub) / nk - target)
    dev += 0.5 * (m == 'drop').mean()
    cands.append((dev, seed, sp))
cands.sort(key=lambda x: x[0])
GI = pd.read_csv('results/tiles_gt_inventory.csv')
main_test = set(GI.loc[GI.split_stretch == 'test', 'src'])
chosen = [main_test]; picked = []
for dev, seed, sp in cands:
    test = set(G.src[sp == 'test'])
    if all(len(test & c) / len(test) <= 0.30 for c in chosen):
        chosen.append(test); picked.append((dev, seed, sp))
    if len(picked) == K: break

info = []
for k, (dev, seed, sp) in enumerate(picked, 1):
    lab = dict(zip(G.src, sp)); col = f'split_alt{k}'
    GI[col] = GI.src.map(lab)
    bad = [(a, b) for a, b in edges if (lab[a], lab[b]) in {('train', 'test'), ('train', 'val'), ('val', 'test')}]
    for part in ['train', 'val', 'test']:
        with open(f'{OUT}/alt{k}_{part}.txt', 'w') as f:
            for s in GI.loc[GI[col] == part, 'stem']: f.write(f'{ROOT}/images/{s}.jpg\n')
    yaml.safe_dump(dict(path=os.path.abspath(OUT), train=f'alt{k}_train.txt', val=f'alt{k}_val.txt', test=f'alt{k}_test.txt',
                        names={0: 'line', 1: 'block', 2: 'pit'}), open(f'{OUT}/highrpd_alt{k}.yaml', 'w'))
    cnt = GI.groupby(col).agg(tiles=('stem', 'size'), frames=('src', 'nunique')).to_dict('index')
    test = set(GI.loc[GI[col] == 'test', 'src'])
    info.append(dict(k=k, candidate_seed=int(seed), objective=float(dev), overlapping_pairs_across_subsets=len(bad),
                     test_share_with_main=len(test & main_test) / len(test), subsets=cnt,
                     test_blocks=int(G[G.src.isin(test)].block.nunique())))
    print(info[-1], flush=True)
GI.to_csv('results/tiles_gt_inventory.csv', index=False)
json.dump(info, open('results/review1/alt_splits.json', 'w'), indent=1, default=int)
