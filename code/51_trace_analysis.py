"""Analysis of the hand tracing inside single HighRPD boxes (revision/verification/trace.html, items from
code/49_make_trace.py) and propagation of the box approximation into the priority score.
1  Linear cracking: traced centreline length (sum of polylines inside the box) against the box diagonal.
   Interconnected cracking and potholes: area of the union of the outlined polygons, clipped to the box, against the
   box area. Items flagged as without visible distress or unsure are counted and excluded from the ratios.
2  Perturbation scenario: for every annotated box of the training and test tiles of the stretch-separated partition a
   ratio is drawn from the measured ratios (line boxes: length ratio; interconnected-cracking and pothole areas: area
   ratio of the class), independently per box (areas per tile) or shared by all boxes of a frame. The reference scales
   are refitted on the perturbed training tiles, and the perturbed annotation-based tile and frame scores of the test
   set are compared with the unperturbed ones (200 draws). The same is done with the PaveCrack1300 ratios
   (results/review1/pavecrack_objects.csv; lines and closed networks, potholes unchanged) for comparison.
Usage: python code/51_trace_analysis.py [trace_results.json]
Output: results/review1/trace_analysis.json"""
import sys, json, numpy as np, pandas as pd
from importlib import import_module
from scipy.stats import spearmanr
from shapely.geometry import Polygon, box as sbox
from shapely.ops import unary_union
sys.path.insert(0, 'code'); from inventory import read_yolo_txt, vmps, vmps_raw
RA = import_module('18_revision_analyses')

path = sys.argv[1] if len(sys.argv) > 1 else 'revision/verification/trace_results.json'
K = {i['id']: i for i in json.load(open('results/review1/trace_items.json'))['items']}
R = json.load(open(path))['results']
rows = []
for iid, it in K.items():
    r = R.get(iid, {}); shapes = r.get('shapes', []); x1, y1, x2, y2 = it['box']; B = sbox(x1, y1, x2, y2)
    row = dict(id=iid, cls=it['cls'], flag=r.get('flag'), n_shapes=len(shapes), diag=float(np.hypot(x2 - x1, y2 - y1)), box_area=B.area)
    if it['cls'] == 0:
        L = 0.0
        for sh in shapes:
            p = np.asarray(sh['pts'], float); L += float(np.hypot(*np.diff(p, axis=0).T).sum()) if len(p) > 1 else 0.0
        row['length'] = L; row['ratio'] = L / row['diag'] if shapes else np.nan
    else:
        polys = [Polygon(sh['pts']).buffer(0) for sh in shapes if len(sh['pts']) >= 3]
        A = unary_union(polys).intersection(B).area if polys else 0.0
        row['area'] = A; row['ratio'] = A / row['box_area'] if polys else np.nan
    rows.append(row)
D = pd.DataFrame(rows)
q = lambda v: dict(n=int(len(v)), median=float(np.median(v)), q25=float(np.percentile(v, 25)), q75=float(np.percentile(v, 75)),
                   p10=float(np.percentile(v, 10)), p90=float(np.percentile(v, 90)), mean=float(np.mean(v))) if len(v) else None
out = dict(items=int(len(D)), traced=int(D.ratio.notna().sum()), flags=D.flag.value_counts().to_dict())
NAMES = {0: 'line', 1: 'block', 2: 'pit'}
for c, nm in NAMES.items():
    v = D[(D.cls == c) & D.ratio.notna()]
    out[nm] = dict(ratio=q(v.ratio.values), flagged=D[(D.cls == c)].flag.value_counts().to_dict())
    if c == 0 and len(v) > 3: out[nm]['rho_length_diag'] = float(spearmanr(v.length, v.diag).correlation)
    if c > 0 and len(v) > 3: out[nm]['rho_area_boxarea'] = float(spearmanr(v.area, v.box_area).correlation)
D.to_csv('results/review1/trace_items_measured.csv', index=False)

# second set (code/55_make_trace2.py): interconnected cracking outlined as the outer boundary of the network, enclosed
# cells included, for 25 new boxes and the 20 block boxes of the first set. These outlines define the area ratio of
# interconnected cracking in the scenario below; the first-set outlines, mostly crack bands, are kept as block_band.
import os
P2 = os.environ.get('TRACE2', 'revision/verification/trace_results_2.json'); D2 = None
if os.path.exists(P2):
    K2 = {i['id']: i for i in json.load(open('results/review1/trace_items_2.json'))['items']}; R2 = json.load(open(P2))['results']
    rows2 = []
    for iid, it in K2.items():
        r = R2.get(iid, {}); shapes = r.get('shapes', []); x1, y1, x2, y2 = it['box']; Bx = sbox(x1, y1, x2, y2)
        polys = [Polygon(sh['pts']).buffer(0) for sh in shapes if len(sh['pts']) >= 3]
        A = unary_union(polys).intersection(Bx).area if polys else 0.0
        rows2.append(dict(id=iid, set=it['set'], first_id='T_' + iid[4:] if it['set'] == 'repeat' else None, flag=r.get('flag'),
                          n_shapes=len(shapes), box_area=Bx.area, area=A, ratio=A / Bx.area if polys else np.nan))
    D2 = pd.DataFrame(rows2); D2.to_csv('results/review1/trace_items_2_measured.csv', index=False)
    v = D2[D2.ratio.notna()]; rb = np.random.default_rng(3)
    bm = [np.median(rb.choice(v.ratio.values, len(v))) for _ in range(10000)]
    rep = v[v.set == 'repeat'].merge(D[['id', 'ratio']].rename(columns={'id': 'first_id', 'ratio': 'band'}), on='first_id')
    out['block_band'] = out['block']
    out['block_network'] = dict(ratio=q(v.ratio.values), median_ci95=[float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))],
                                rho_area_boxarea=float(spearmanr(v.area, v.box_area).correlation), flagged=D2.flag.value_counts().to_dict(),
                                new=q(v[v.set == 'new'].ratio.values), repeat=q(v[v.set == 'repeat'].ratio.values),
                                repeat_band_median=float(rep.band.median()) if len(rep) else None, repeat_pairs=int(len(rep)))
print(json.dumps({k: v for k, v in out.items()}, indent=1, default=float))

# ---------------------------------------------------------------- perturbation scenario with refitted scales
GT = pd.read_csv('results/tiles_gt_inventory.csv')
TR = GT[GT.split_stretch == 'train'].reset_index(drop=True); TE = GT[GT.split_stretch == 'test'].reset_index(drop=True)
COMP = ['L_line', 'A_block', 'A_pit', 'N_pit']


def prep(df):
    stems = list(df.stem); lab = {s: read_yolo_txt(f'data/HighRPD/labels/{s}.txt') for s in stems}
    F = RA.features({s: [b + (1.0,) for b in lab[s]] for s in stems}, stems)
    diags = [np.array([np.hypot(b[3], b[4]) for b in lab[s] if b[0] == 0]) for s in stems]
    return stems, df.src.values, F, diags


def refit(F):
    ref = {k: float(np.percentile(F[k][F[k] > 0], 95)) for k in COMP}; ref['P95_raw'] = float(np.percentile(vmps_raw(F, ref), 95)); return ref


tr = prep(TR); te = prep(TE)
ref0 = refit(tr[2]); s0 = np.asarray(vmps(te[2], ref0)); G0 = RA.group_table(te[2], s0, te[0], te[1]); S0 = G0.S_VMPS.values
rmse = lambda e: float(np.sqrt(np.mean(np.square(e))))


def perturb(data, rl, rb, rp, rng, shared):
    stems, src, F0, diags = data; F = F0.copy()
    if shared:
        u = pd.unique(src); fl = dict(zip(u, rng.choice(rl, len(u)))); fb = dict(zip(u, rng.choice(rb, len(u))))
        fp = dict(zip(u, rng.choice(rp, len(u)))) if rp is not None else None
        F['L_line'] = [d.sum() * fl[g] / np.sqrt(2) for d, g in zip(diags, src)]
        F['A_block'] = F0.A_block.values * np.array([fb[g] for g in src])
        if fp: F['A_pit'] = F0.A_pit.values * np.array([fp[g] for g in src])
    else:
        F['L_line'] = [(d * rng.choice(rl, len(d))).sum() / np.sqrt(2) if len(d) else 0.0 for d in diags]
        F['A_block'] = F0.A_block.values * rng.choice(rb, len(F))
        if rp is not None: F['A_pit'] = F0.A_pit.values * rng.choice(rp, len(F))
    return F


import os
DRAWS = int(os.environ.get("DRAWS", 200))
def scenario(rl, rb, rp, shared, draws=DRAWS, seed=11):
    rng = np.random.default_rng(seed); M = {k: [] for k in ('tile_mae', 'tile_rmse', 'tile_rho', 'frame_mae', 'frame_rmse', 'frame_rho')}
    for _ in range(draws):
        ref = refit(perturb(tr, rl, rb, rp, rng, shared)); Ft = perturb(te, rl, rb, rp, rng, shared)
        s1 = np.asarray(vmps(Ft, ref)); S1 = RA.group_table(Ft, s1, te[0], te[1]).loc[G0.index].S_VMPS.values
        M['tile_mae'].append(np.mean(np.abs(s1 - s0))); M['tile_rmse'].append(rmse(s1 - s0)); M['tile_rho'].append(spearmanr(s0, s1).correlation)
        M['frame_mae'].append(np.mean(np.abs(S1 - S0))); M['frame_rmse'].append(rmse(S1 - S0)); M['frame_rho'].append(spearmanr(S0, S1).correlation)
    return {k: float(np.mean(v)) for k, v in M.items()}


V1 = lambda c: D[(D.cls == c) & D.ratio.notna() & (D.ratio > 0)].ratio.values
V = lambda c: (D2[D2.ratio.notna() & (D2.ratio > 0)].ratio.values if (c == 1 and D2 is not None) else V1(c))
sc = {}
if len(V(0)) and len(V(1)):
    rp = V(2) if len(V(2)) else None
    for shared in (False, True):
        sc[f'highrpd_{"frame" if shared else "box"}'] = scenario(V(0), V(1), rp, shared); print('highrpd', shared, sc[f'highrpd_{"frame" if shared else "box"}'], flush=True)
O = pd.read_csv('results/review1/pavecrack_objects.csv'); O = O[O.grow == 0]
rl_pc = (O[~O.network].length / O[~O.network].diag).values; rb_pc = (O[O.network].filled / O[O.network].box_area).values
for shared in (False, True):
    sc[f'pavecrack_{"frame" if shared else "box"}'] = scenario(rl_pc, rb_pc, None, shared); print('pavecrack', shared, sc[f'pavecrack_{"frame" if shared else "box"}'], flush=True)
out['scenario'] = sc
json.dump(out, open('results/review1/trace_analysis.json', 'w'), indent=1, default=float)

# ---------------------------------------------------------------- one component at a time (HighRPD ratios)
one = np.array([1.0])
if len(V(0)) and len(V(1)):
    comp = {}
    for nm, args in (('line', (V(0), one, None)), ('block', (one, V(1), None)), ('pit', (one, one, V(2) if len(V(2)) else None))):
        for shared in (False, True):
            comp[f'{nm}_{"frame" if shared else "box"}'] = scenario(*args, shared); print(nm, shared, comp[f'{nm}_{"frame" if shared else "box"}'], flush=True)
    out['scenario_components'] = comp
    if D2 is not None:
        out['scenario_band'] = {f'highrpd_{"frame" if sh else "box"}': scenario(V(0), V1(1), V(2) if len(V(2)) else None, sh) for sh in (False, True)}
        out['scenario_components']['block_band_box'] = scenario(one, V1(1), None, False); out['scenario_components']['block_band_frame'] = scenario(one, V1(1), None, True)
    json.dump(out, open('results/review1/trace_analysis.json', 'w'), indent=1, default=float)
