"""LaTeX tables for the operating point, the uncertainty of the frame-level results and the inspection yield.
Inputs: results/review1/operating_point.json, results/revision/block_sensitivity.json, results/revision/score_robustness.json,
results/review1/inspection_yield.json, results/review1/alt_eval.json (when available).
Outputs: revision/paper/tables/{operating,blocks,yield}.tex"""
import json, os, numpy as np
OUT = 'revision/paper/tables'
PEND = r'\pend{pending}'


def f2(v, d=2): s = f'{v:.{d}f}'; s = '0.' + '0' * d if float(s) == 0 else s; return s.replace('-', '$-$')


def ci(c, d=2): return f'[{f2(c[0], d)}, {f2(c[1], d)}]'


# operating point ------------------------------------------------------------------------------------------------
O = json.load(open('results/review1/operating_point.json'))
rows = [('All classes, strict (IoU 0.5, same class)', 'strict_all'), ('\\quad Line cracks', 'strict_0'), ('\\quad Block cracks', 'strict_1'), ('\\quad Pits', 'strict_2'),
        ('All classes, lenient (IoU 0.1, any class)', 'lenient_all'),
        ('Tiles with line cracks', 'tile_line'), ('Tiles with block cracks', 'tile_block'), ('Tiles with pits', 'tile_pit')]
L = [r'\begin{table}[t]', r'\centering', r'\footnotesize',
     r'\caption{Share of annotated distress found (recall) and share of detections that are correct (precision) at the operating threshold of 0.15, mean over three seeds.}\label{tab:operating}',
     r'\begin{tabular}{lrrrrrr}', r'\toprule',
     r' & \multicolumn{4}{c}{HighRPD test set} & \multicolumn{2}{c}{UAV-PDD2023, 6.3 mm} \\',
     r' & \multicolumn{2}{c}{YOLOv8s} & \multicolumn{2}{c}{YOLO11s} & \multicolumn{2}{c}{YOLO11s} \\',
     r'Criterion & Recall & Precision & Recall & Precision & Recall & Precision \\', r'\midrule']
for lab, k in rows:
    vals = []
    for key in ['y8s_highrpd', 'y11s_highrpd', 'y11s_uavpdd_gsd']:
        vals += [f2(O[key][f'{k}_recall'][0]), f2(O[key][f'{k}_precision'][0])]
    L.append(lab + ' & ' + ' & '.join(vals) + r' \\')
    if k in ('strict_2', 'lenient_all'): L.append(r'\addlinespace')
L += [r'\bottomrule', r'\end{tabular}',
      r'\par\smallskip\parbox{\linewidth}{\footnotesize Box criteria pair each detection with at most one annotated box. Tile rows give the share of tiles carrying an annotated class on which that class is detected (recall) and the share of tiles with a detection of the class that carry it (precision).}',
      r'\end{table}']
open(f'{OUT}/operating.tex', 'w').write('\n'.join(L) + '\n')

# uncertainty of frame-level results -----------------------------------------------------------------------------
B = json.load(open('results/revision/block_sensitivity.json')); R = json.load(open('results/revision/score_robustness.json'))
A = json.load(open('results/review1/alt_eval.json')) if os.path.exists('results/review1/alt_eval.json') else None
L = [r'\begin{table}[t]', r'\centering', r'\footnotesize',
     r'\caption{Uncertainty of the frame-level rank correlation $\rho$ of the combined score and of its difference from ranking frames by the number of tiles with detections.}\label{tab:blocks}',
     r'\begin{tabular}{lrrrr}', r'\toprule', r' & \multicolumn{2}{c}{YOLOv8s} & \multicolumn{2}{c}{YOLO11s} \\',
     r'Resampling scheme & $\rho$ & Difference & $\rho$ & Difference \\', r'\midrule']
pt = []
for det in ['y8s', 'y11s']:
    p = B[det]['eight blocks']['point']; pt += [f2(p['rho']), f2(p['diff'])]
L.append('Point estimate (main partition) & ' + ' & '.join(pt) + r' \\')
for scheme, lab in [('eight blocks', 'Block bootstrap, 8 blocks'), ('adjacent blocks merged', 'Block bootstrap, 7 units'),
                    ('adjacent blocks and close single frames merged', 'Block bootstrap, 6 units')]:
    v = []
    for det in ['y8s', 'y11s']:
        c = B[det][scheme]['ci']; v += [ci(c['rho']), ci(c['diff'])]
    L.append(lab + ' & ' + ' & '.join(v) + r' \\')
lobo = []
for name in ['YOLOv8s', 'YOLO11s']:
    r = [x['rho'] for x in R['lobo'].get(name, [])]
    lobo += [f'{f2(min(r))}--{f2(max(r))}' if r else PEND, '']
L.append('Leave one block out, range & ' + ' & '.join(lobo) + r' \\')
sd = []
for det in ['y8s', 'y11s']:
    RV = json.load(open(f'results/revision/{det}_stretch/revision.json')); sd += [f2(RV[f"t{RV['t_sel']:.2f}"]['group']['spearman'][1]), '']
L.append('Standard deviation between training runs & ' + ' & '.join(sd) + r' \\')
PV = json.load(open('results/review1/partition_variance.json')) if os.path.exists('results/review1/partition_variance.json') else None
if PV and 'decomposition' in PV:
    D = PV['decomposition']
    L.append(r'Five partitions $\times$ three runs, range & -- & -- & ' + f"{f2(D['frame_rho']['min'])}--{f2(D['frame_rho']['max'])} & {f2(D['diff']['min'])}--{f2(D['diff']['max'])}" + r' \\')
    L.append(r'Five partitions, SD between partitions & -- & -- & ' + f"{f2(D['frame_rho']['sd_between'])} & {f2(D['diff']['sd_between'])}" + r' \\')
    L.append(r'Five partitions, SD between runs & -- & -- & ' + f"{f2(D['frame_rho']['sd_within'])} & {f2(D['diff']['sd_within'])}" + r' \\')
else:
    L.append(r'Five partitions $\times$ three runs, range & -- & -- & ' + PEND + ' & ' + PEND + r' \\')
L += [r'\bottomrule', r'\end{tabular}',
      r'\par\smallskip\parbox{\linewidth}{\footnotesize Intervals are 95\% percentile intervals of 1{,}000 block-bootstrap replicates of the eight capture blocks, the two adjacent capture blocks merged into one unit (7 units) and, in addition, the two close single frames merged (6 units). The replicates of the eight-block scheme are the same as in Table~\ref{tab:agreement}. Difference: frame $\rho$ of the combined score minus that of the number of tiles with detections. The partition rows give YOLO11s on the main and four alternative partitions with three training runs each (Supplementary Table S2).}',
      r'\end{table}']
open(f'{OUT}/blocks.tex', 'w').write('\n'.join(L) + '\n')

# inspection yield -------------------------------------------------------------------------------------------------
Y = json.load(open('results/review1/inspection_yield.json'))
L = [r'\begin{table}[t]', r'\centering', r'\footnotesize',
     r'\caption{Annotation-based yield of inspection guided by the detection-based tile score on the resampled UAV-PDD2023 tiles. The top share of tiles by score, or by number of detections, is inspected, and the table gives what the inspected tiles contain according to the dataset annotations.}\label{tab:yield}',
     r'\begin{tabular}{lrrrrrr}', r'\toprule', r'Share of tiles & \multicolumn{2}{c}{Inspected tiles with} & \multicolumn{2}{c}{Annotated tiles} & \multicolumn{2}{c}{High or Critical tiles} \\',
     r'inspected & \multicolumn{2}{c}{annotated distress} & \multicolumn{2}{c}{inspected} & \multicolumn{2}{c}{inspected} \\',
     r' & YOLOv8s & YOLO11s & YOLOv8s & YOLO11s & YOLOv8s & YOLO11s \\', r'\midrule']
for f in ['5', '10', '20', '30']:
    v = []
    for m in ['yield_three_classes', 'annotated_tiles_inspected', 'high_critical_inspected']:
        v += [f2(Y['y8s'][f][m][0]), f2(Y['y11s'][f][m][0])]
    L.append(f'{f}\\% & ' + ' & '.join(v) + r' \\')
if 'count_10' in Y['y11s']:
    L.append(r'\addlinespace')
    for f in ['10', '30']:
        v = []
        for m in ['yield_three_classes', 'annotated_tiles_inspected', 'high_critical_inspected']:
            v += [f2(Y['y8s'][f'count_{f}'][m][0]), f2(Y['y11s'][f'count_{f}'][m][0])]
        L.append(f'{f}\\%, by number of detections & ' + ' & '.join(v) + r' \\')
L.append(r'\addlinespace')
L.append(f"Random order & \\multicolumn{{2}}{{c}}{{{f2(Y['base_rate_three_classes'])}}} & \\multicolumn{{2}}{{c}}{{share inspected}} & \\multicolumn{{2}}{{c}}{{share inspected}} \\\\")
L += [r'\bottomrule', r'\end{tabular}',
      r'\par\smallskip\parbox{\linewidth}{\footnotesize ' + f"{Y['tiles']:,}".replace(',', '{,}') + r' tiles with at least half of their area inside the image, of which ' + f"{Y['reference_high_or_critical']}" + r' are High or Critical in the reference. Detectors trained on HighRPD and applied without retraining, means over three seeds. Annotated distress refers to the three classes analysed. Inspection in random order finds annotated distress on the share of tiles given in the last row and includes the inspected share of the annotated and of the High or Critical tiles.}',
      r'\end{table}']
open(f'{OUT}/yield.tex', 'w').write('\n'.join(L) + '\n')
print('written')

# error types, both detectors (supplementary) ------------------------------------------------------------------------
os.makedirs('revision/paper/supp_tables', exist_ok=True)
E = json.load(open('results/review1/error_types.json')); E1 = json.load(open('results/review1/error_types_iou0.1.json'))
M = [('frame_rho', 'Frame $\\rho$'), ('frame_qwk', 'Frame QWK'), ('tile_rho', 'Tile $\\rho$'), ('frame_top10_recall', 'Top 10\\%'), ('frame_crit_recall', 'Critical frames')]
T = [('missed', 'Missed distress'), ('false', 'False detections'), ('class', 'Class confusion'), ('extent', 'Box extent')]
L = [r'\begin{table}[h]', r'\centering', r'\footnotesize',
     r'\caption{Change of agreement measures when each error type is corrected, mean over all 24 orders of correction (Shapley value) and, in the lower block, when the type is corrected alone. Means over three seeds.}\label{tab:s_errortypes}',
     r'\begin{tabular}{llrrrrr}', r'\toprule', r'Detector & Error type & ' + ' & '.join(m[1] for m in M) + r' \\', r'\midrule']
for det, name in [('y8s', 'YOLOv8s'), ('y11s', 'YOLO11s')]:
    L.append(name + r' & Baseline & ' + ' & '.join(f2(E[det]['baseline'][m][0]) for m, _ in M) + r' \\')
    for t, tl in T: L.append(r' & ' + tl + ' & ' + ' & '.join(f2(E[det][t]['shapley'][m][0]) for m, _ in M) + r' \\')
    L.append(r'\addlinespace')
L.append(r'\multicolumn{7}{l}{\textit{Corrected alone}} \\')
for det, name in [('y8s', 'YOLOv8s'), ('y11s', 'YOLO11s')]:
    for t, tl in T: L.append((name if t == 'missed' else '') + r' & ' + tl + ' & ' + ' & '.join(f2(E[det][t]['alone'][m][0]) for m, _ in M) + r' \\')
    L.append(r'\addlinespace')
L.append(r'\multicolumn{7}{l}{\textit{Lenient pairing (IoU 0.1), mean over orders}} \\')
for det, name in [('y8s', 'YOLOv8s'), ('y11s', 'YOLO11s')]:
    for t, tl in T: L.append((name if t == 'missed' else '') + r' & ' + tl + ' & ' + ' & '.join(f2(E1[det][t]['shapley'][m][0]) for m, _ in M) + r' \\')
    if det == 'y8s': L.append(r'\addlinespace')
L += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
open('revision/paper/supp_tables/errortypes.tex', 'w').write('\n'.join(L) + '\n')
print('errortypes written')
