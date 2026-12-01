"""LaTeX tables of the supplementary material added in the second revision round.
Outputs in revision/paper/supp_tables: altruns.tex (partition x seed results, code/50), cleanval.tex (checkpoint selection
on 92 against 95 validation frames), variants.tex (pothole oversampling and 150 epochs), ranks.tex (frames that enter the
reference top 10 %% in at least one design, code/39), trace.tex (code/51), audit.tex (code/46).
Missing inputs produce a placeholder table."""
import os, sys, json, numpy as np, pandas as pd
from importlib import import_module
OUT = 'revision/paper/supp_tables'; os.makedirs(OUT, exist_ok=True)
J = lambda p: json.load(open(p)) if os.path.exists(p) else None
f2 = lambda x: f'{x:.2f}'.replace('-', '$-$'); f3 = lambda x: f'{x:.3f}'


def write(name, caption, label, cols, head, rows, note=None):
    t = ['\\begin{table}[h]', '\\centering\\footnotesize', f'\\caption{{{caption}}}\\label{{{label}}}', f'\\begin{{tabular}}{{{cols}}}', '\\toprule', head + ' \\\\', '\\midrule']
    t += [r + ' \\\\' for r in rows] + ['\\bottomrule', '\\end{tabular}']
    if note: t += [f'\\par\\smallskip\\parbox{{0.95\\textwidth}}{{\\scriptsize {note}}}']
    t += ['\\end{table}']; open(f'{OUT}/{name}.tex', 'w', encoding='utf-8').write('\n'.join(t) + '\n')


def placeholder(name, caption, label):
    write(name, caption, label, 'l', 'Pending', ['\\textcolor{magenta}{[results pending]}'])


# ---------------------------------------------------------------- partitions x seeds
P = J('results/review1/partition_variance.json'); cap = 'YOLO11s on the main and four alternative stretch-separated partitions, three training runs each, frame level.'
CT = J('results/review1/common_tiles_partitions.json') or {}
SEEDIX = {42: 0, 123: 1, 3407: 2}
def ctd(part, seed):
    a, b = CT.get(f'{part}_val_test'), CT.get(f'{part}_test')
    return f"{f3(a['difference'][SEEDIX[seed]]).replace('-', '$-$')} / {f3(b['difference'][SEEDIX[seed]]).replace('-', '$-$')}" if a and b else '--'
if P and 'decomposition' in P:
    rows = []
    for run, r in sorted(P['runs'].items(), key=lambda kv: (kv[1]['part'] != 'main', kv[1]['part'], kv[1]['seed'])):
        nm = 'Main' if r['part'] == 'main' else 'Alternative ' + r['part'][-1]
        lo, hi = r['ci']['diff']
        rows.append(f"{nm} & {r['seed']} & {f3(r['map50'])} & {r['t_sel']:.2f} & {f2(r['frame_rho'])} & {f2(r['frame_qwk'])} & {f2(r['rho_count'])} & {f2(r['diff'])} [{f2(lo)}, {f2(hi)}] & {ctd(r['part'], r['seed'])}")
    D = P['decomposition']
    for lab, k in (('Mean', 'grand_mean'), ('SD between partitions', 'sd_between'), ('SD between runs', 'sd_within')):
        rows.append(f"\\multicolumn{{2}}{{l}}{{{lab}}} & {f3(D['map50'][k])} & & {f2(D['frame_rho'][k])} & {f2(D['frame_qwk'][k])} & {f2(D['rho_count'][k])} & {f2(D['diff'][k])} &")
    rows.insert(len(rows) - 3, '\\midrule')
    write('altruns', cap, 'tab:s_altruns', 'llrrrrrlc', 'Partition & Seed & AP$_{50}$ & Threshold & Frame $\\rho$ & Frame QWK & Count $\\rho$ & Difference [95\\% interval] & Common-tile $\\Delta$AP$_{50}$', rows,
          'Count $\\rho$: rank correlation of the number of tiles with detections with the reference frame score. Difference: frame $\\rho$ of the score minus count $\\rho$, with a block-bootstrap interval. Common-tile $\\Delta$AP$_{50}$: AP$_{50}$ of the frame-separated YOLO11s run with the same seed minus that of the stretch-separated run, on the frame-separated test tiles that lie in the validation or test subset of the partition, and on those in its test subset only. The threshold is selected per partition on the validation QWK averaged over the three runs.')
else: placeholder('altruns', cap, 'tab:s_altruns')

# ---------------------------------------------------------------- clean validation
cap = 'Checkpoint and threshold selection on the 92 validation frames without overlap (main text) and on all 95 validation frames, stretch-separated test set, means over three training runs.'
RA = import_module('18_revision_analyses')
try:
    sys.path.insert(0, 'code'); from inventory import read_yolo_txt, vmps
    GT = pd.read_csv('results/tiles_gt_inventory.csv'); te = GT[GT.split_stretch == 'test'].reset_index(drop=True)
    stems, src = list(te.stem), te.src.values; REF = json.load(open('results/reference_scale_p95.json'))
    Fg = RA.features({s: [b + (1.0,) for b in read_yolo_txt(f'data/HighRPD/labels/{s}.txt')] for s in stems}, stems)
    Gref = RA.group_table(Fg, np.asarray(vmps(Fg, REF)), stems, src)
    crit = set(Gref.index[Gref.S_VMPS >= 75])

    def runstats(run, t=0.15):
        P0 = RA.predict_cache(run, stems, 'data/HighRPD/images', 'highrpd', '0'); Fp = RA.features(P0, stems, t)
        Gp = RA.group_table(Fp, np.asarray(vmps(Fp, REF)), stems, src).loc[Gref.index]
        a = RA.agree(Gref.S_VMPS.values, Gref.S_VMPS.values, Gp.S_VMPS.values, Gp.S_VMPS.values)
        s = J(f'results/runs/{run}/summary.json'); ap = s['det']['map50'] if s and 'det' in s and 'map50' in s['det'] else np.nan
        hit = sum(1 for g in crit if Gp.loc[g].S_VMPS >= 75)
        return dict(ap=ap, rho=a['spearman'], qwk=a['qwk'], top=a['topk_recall'], crit=hit)
    rows = []; per = {}
    for det, nm in (('y8s', 'YOLOv8s'), ('y11s', 'YOLO11s')):
        for lab, pat in (('92 frames (main)', f'{det}_stretch_s{{}}'), ('95 frames', f'{det}_stretch_fullval_s{{}}' if det == 'y11s' else f'{det}_stretch_s{{}}')):
            runs = [pat.format(42) if os.path.exists(f'runs/{pat.format(42)}') else f'{det}_stretch_s42'] + [f'{det}_stretch_s{s}' for s in (123, 3407)]
            S = [runstats(r) for r in runs]; per[(nm, lab)] = [x['crit'] for x in S]
            m = lambda k: np.nanmean([x[k] for x in S])
            rows.append(f"{nm} & {lab} & {f3(m('ap'))} & 0.15 & {f2(m('rho'))} & {f2(m('qwk'))} & {f2(m('top'))} & {'/'.join(str(x['crit']) for x in S)}")
    write('cleanval', cap, 'tab:s_cleanval', 'llrrrrrl', 'Detector & Validation frames & AP$_{50}$ & Threshold & Frame $\\rho$ & Frame QWK & Top 10\\% & Critical frames found',
          rows, f'Critical frames found: number of the {len(crit)} reference Critical frames placed in the Critical band, for the runs with seeds 42/123/3407.')
    json.dump({f'{a}|{b}': v for (a, b), v in per.items()}, open('results/review1/cleanval_critical.json', 'w'), indent=1)
except Exception as e:
    print('cleanval failed', e); placeholder('cleanval', cap, 'tab:s_cleanval')

# ---------------------------------------------------------------- variants (from the backed-up revision outputs)
cap = 'Training variants of YOLO11s on the stretch-separated partition, checkpoints selected on all 95 validation frames.'
rows = []
for nm, tag in (('Pothole oversampling (3 runs)', 'y11s_stretchpit'), ('150 epochs (1 run)', 'y11s_stretch_e150_s42')):
    R = J(f'results/revision/{tag}/revision.json')
    if R:
        k = f"t{R['t_sel']:.2f}"; g, t = R[k]['group'], R[k]['tile']
        rows.append(f"{nm} & {R['t_sel']:.2f} & {f2(t['spearman'][0])} & {f2(t['qwk'][0])} & {f2(g['spearman'][0])} & {f2(g['qwk'][0])}")
if rows: write('variants', cap, 'tab:s_variants', 'lrrrrr', 'Variant & Threshold & Tile $\\rho$ & Tile QWK & Frame $\\rho$ & Frame QWK', rows,
               'Detection accuracy of the variants is given in the text.')
else: placeholder('variants', cap, 'tab:s_variants')

# ---------------------------------------------------------------- ranks over designs
cap = 'Test frames that entered the reference top 10\\% in at least one of the 17 score designs.'
if os.path.exists('results/review1/design_frequency.csv'):
    F = pd.read_csv('results/review1/design_frequency.csv'); bno = {b: str(i + 1) for i, b in enumerate(pd.unique(F.block))}
    F['block'] = F.block.map(bno); F = F[F.ref_top10_share > 0].sort_values(['ref_top10_share', 'ref_rank_median'], ascending=[False, True])
    rows = [f"{r.src.replace('_', '\\_')} & {r.block.replace('_', '\\_')} & {round(r.ref_top10_share * 17)} & {r.ref_rank_median:.0f} & {r.ref_rank_min}--{r.ref_rank_max} & {round(r.det_top10_share * 17)} & {r.det_rank_median:.0f}" for r in F.itertuples()]
    write('ranks', cap, 'tab:s_ranks', 'llrrrrr', 'Frame & Capture block & \\multicolumn{3}{c}{Reference} & \\multicolumn{2}{c}{Detections (YOLO11s)} \\\\ & & Designs in top 10\\% & Median rank & Rank range & Designs in top 10\\% & Median rank', rows)
else: placeholder('ranks', cap, 'tab:s_ranks')

# ---------------------------------------------------------------- tracing
T = J('results/review1/trace_analysis.json'); cap = 'Extent traced by hand inside 75 annotated HighRPD boxes against the box measure.'
if T:
    rows = []
    CL = (('Linear cracking', 'line', 'Traced length / box diagonal'), ('Interconnected cracking', 'block', 'Outlined area / box area'), ('Potholes', 'pit', 'Outlined area / box area'))
    if 'block_network' in T:
        cap = 'Extent traced by hand inside annotated HighRPD boxes against the box measure.'
        CL = (CL[0], ('Interconnected cracking', 'block_network', 'Outlined area / box area'), CL[2])
    for nm, k, lab in CL:
        q = T[k]['ratio']; rho = T[k].get('rho_length_diag', T[k].get('rho_area_boxarea'))
        rows.append(f"{nm} & {lab} & {q['n']} & {f2(q['median'])} & {f2(q['q25'])}--{f2(q['q75'])} & {f2(q['p10'])}--{f2(q['p90'])} & {f2(rho)}")
    write('trace', cap, 'tab:s_trace', 'llrrrrr', 'Class & Ratio & $n$ & Median & Interquartile range & 10th--90th percentile & $\\rho$', rows,
          '$\\rho$: rank correlation between the traced quantity and the box quantity.')
else: placeholder('trace', cap, 'tab:s_trace')

# ---------------------------------------------------------------- visual audit
V = J('results/review1/verification_analysis.json'); cap = 'Visual audit of resampled UAV-PDD2023 tiles with at least one detection.'
if V:
    B = V['B']; c = B['counts']; z = 1.96
    def wilson(k, n):
        p = k / n; m = (p + z * z / (2 * n)) / (1 + z * z / n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n); return m - h, m + h
    rows = []
    for g, nm in (('unannotated', 'Unannotated tiles'), ('control', 'Annotated tiles (controls)')):
        n = sum(c[g].values()); lo, hi = wilson(c[g].get('none', 0), n)
        rows.append(f"{nm} & {n} & {c[g].get('distress', 0)} & {c[g].get('repair', 0)} & {c[g].get('none', 0)} ({100 * lo:.0f}--{100 * hi:.0f}\\%) & {c[g].get('unsure', 0)}")
    write('audit', cap, 'tab:s_audit', 'lrrrrr', 'Stratum & Tiles & Distress & Repair, sealed or crack-like & No distress (95\\% interval) & Cannot judge', rows,
          f"Strata drawn from {B['pool']['unannotated_with_detection']} unannotated and {B['pool']['annotated_with_detection']} annotated tiles with detections among the {B['pool']['all_valid']} tiles with at least half of their area inside the image.")
else: placeholder('audit', cap, 'tab:s_audit')
print('supplementary tables written')
