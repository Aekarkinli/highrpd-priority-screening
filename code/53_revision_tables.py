"""Tables of the revised manuscript (revision/paper/tables) derived from the tables of code/20_tables_ijpe.py
(paper_ijpe/tables): pavement-engineering class names, the training variants moved to the supplementary material,
the validation subset without overlapping frames in the partition table, the coverage-matched tiling and the retraining
rows in the external table, and footnotes stating the notation. Run after 20_tables_ijpe.py and 44_tables_review.py."""
import io, json, numpy as np, pandas as pd
SRC, OUT = 'paper_ijpe/tables', 'revision/paper/tables'
NOTE = 'Values are means over three training runs, with the standard deviation in parentheses in units of the last digit.'
rd = lambda n: io.open(f'{SRC}/{n}.tex', encoding='utf-8').read().replace('\r\n', '\n')
def wr(n, s): io.open(f'{OUT}/{n}.tex', 'w', encoding='utf-8', newline='\n').write(s)
def sub(s, pairs):
    for a, b in pairs:
        assert a in s, a[:60]; s = s.replace(a, b)
    return s
def vsd(m, sd, nd):
    return f'{m:.{nd}f}({int(round(sd * 10 ** nd))})'

# detection accuracy: main partitions only
s = rd('detection')
lines = [l for l in s.split('\n') if 'pit oversampling' not in l and '150 epochs' not in l]
s = '\n'.join(lines)
s = s.replace('\\addlinespace\n\\bottomrule', '\\bottomrule')
s = sub(s, [('AP$_{50}$ line & AP$_{50}$ block & AP$_{50}$ pit', 'Linear & Interconnected & Pothole'),
            ('& Seeds &', '& Runs &'),
            ('\\par\\smallskip\\parbox{\\linewidth}{\\footnotesize Pit oversampling and the 150-epoch schedule refer to the stretch-separated partition.}',
             '\\par\\smallskip\\parbox{\\linewidth}{\\footnotesize Linear, Interconnected and Pothole give the AP$_{50}$ of each class. ' + NOTE + ' Training variants are given in the supplementary material.}')])
wr('detection', s)

# agreement
s = rd('agreement')
s = sub(s, [('Weighted kappa', 'QWK'),
            ('Critical recall is not reported for frames because only 5 test frames are Critical in the reference, and top 10\\% recall refers to the 8 frames with the highest reference scores. Intervals are block-bootstrap intervals of the seed mean.',
             'Recall of the five reference Critical frames takes only six values and is given in the text and in Supplementary Table S3, and top 10\\% recall refers to the 8 frames with the highest reference scores. ' + NOTE + ' Intervals are 95\\% block-bootstrap intervals of the three-run mean.')])
wr('agreement', s)

# design
s = rd('design')
s = sub(s, [('Pit area only', 'Pothole area only'), ('Pit count only', 'Pothole count only'), ('Pit weights halved', 'Pothole weights halved'),
            ('Without line cracks', 'Without linear cracking'), ('Without block cracks', 'Without interconnected cracking'), ('Without pits', 'Without potholes'),
            ('Detector columns are means over three seeds.', 'Detector columns are means over three training runs.')])
wr('design', s)

# frames and inventory (supplementary)
s = rd('frames')
s = sub(s, [('Summed line length', 'Summed linear-crack length'), ('Summed block area', 'Summed interconnected-crack area'), ('Summed pit count', 'Summed pothole count'),
            ('(line / block / pit)', '(linear / interconnected / pothole)')])
wr('frames', s.replace('\\end{tabular}\n\\par\\smallskip\\parbox{\\linewidth}{\\footnotesize ', '\\end{tabular}\n\\par\\smallskip\\parbox{\\linewidth}{\\footnotesize ' + NOTE + ' '))
s = rd('inventory')
s = sub(s, [('{Line count}', '{Linear count}'), ('{Block count}', '{Interconnected count}'), ('{Pit count}', '{Pothole count}'), ('{Pit presence}', '{Pothole presence}'),
            ('pits $\\times$3', 'potholes oversampled $\\times$3')])
wr('inventory', s)

# decomposition: the box-prompted proxy scenario is replaced by the tracing analysis (Supplementary S5)
s = rd('decomposition')
s = '\n'.join(l for l in s.split('\n') if 'proxy approximation' not in l)
s = sub(s, [('line/block label changes', 'linear/interconnected label changes'),
            ('(Section~\\ref{sec:decomp}). The proxy sensitivity at frame level is given for within-frame correlations of 0 and 1.', '(Equation~S1).')])
wr('decomposition', s)

# partitions: validation without the three overlapping frames
G = pd.read_csv('results/tiles_gt_inventory.csv')
def row(d): return f"{len(d):,}".replace(',', '{,}'), f"{d.src.nunique()}", *(f"{int(d[c].sum()):,}".replace(',', '{,}') for c in ('n0', 'n1', 'n2'))
v = G[G.split_stretch == 'val']; rm = G[(G.split_stretch_alloc == 'val') & (G.split_stretch == 'drop')]
s = rd('splits')
old = [l for l in s.split('\n') if l.startswith(' & Validation & 1{,}620')][0]
s = s.replace(old, ' & Validation & ' + ' & '.join(row(v)) + ' & 0.0 \\\\\n & Removed from validation & ' + ' & '.join(row(rm)) + ' & -- \\\\')
s = sub(s, [('& Line & Block & Pit &', '& Linear & Interconnected & Pothole &')])
s = s.replace('from the exhaustive audit for the stretch-separated partition.', 'from the exhaustive audit for the stretch-separated partition. The three validation frames that overlap training frames were removed from the validation subset.')
wr('splits', s)

# external: without retraining (three tilings) and after retraining on the sequence partition
s = rd('external'); L = s.split('\n')
C = json.load(open('results/review1/external_coverage.json'))
def cov(det, name):
    c = C[det]
    return (f"{name} & 3 mm{{,}} 4 m tiles & 3{{,}}252 & {vsd(*c['map50'], 3)} & {vsd(*c['ap50_line'], 3)} & {vsd(*c['ap50_block'], 3)} & {vsd(*c['ap50_pit'], 3)} & "
            f"{vsd(*c['tile_rho'], 2)} & {vsd(*c['tile_qwk'], 2)} & {vsd(*c['view_rho'], 2)} & {vsd(*c['view_qwk'], 2)} \\\\")
out = []
for l in L:
    if l.startswith('Tuned, random views'): continue
    l = l.replace('Tuned, sequence & HighRPD start', 'YOLO11s, retrained & HighRPD weights').replace('Tuned, sequence & COCO start', 'YOLO11s, retrained & COCO weights')
    out.append(l)
    if l.startswith('YOLOv8s & 6.3 mm'): out.append(cov('y8s', 'YOLOv8s'))
    if l.startswith('YOLO11s & 6.3 mm'): out.append(cov('y11s', 'YOLO11s')); out.append('\\addlinespace')
s = '\n'.join(out)
s = s.replace('\\begin{tabular}{llrrrrrrrrr}', '\\resizebox{\\textwidth}{!}{\\begin{tabular}{llrrrrrrrrr}').replace('\\end{tabular}', '\\end{tabular}}')
s = sub(s, [('Zero-shot application to UAV-PDD2023 and diagnostic fine-tuning.', 'HighRPD detectors applied to UAV-PDD2023 without retraining, and YOLO11s retrained with local data.'),
            ('Model & GSD or start &', 'Model & Tiling or initial weights &'),
            ('& line & block & pit &', '& Linear & Interconnected & Pothole &')])
foot = [l for l in s.split('\n') if l.startswith('\\par\\smallskip')][0]
s = s.replace(foot, '\\par\\smallskip\\parbox{\\linewidth}{\\footnotesize The first six rows apply the HighRPD detectors without retraining to native tiles (3 mm, 2 m), resampled tiles (6.3 mm, 4 m) and coverage-matched tiles (3 mm, 4 m). The retrained rows give YOLO11s trained on the native tiles of the sequence-separated partition (32 test views) from the HighRPD checkpoints or from the COCO weights. ' + NOTE + ' Accuracy and tile agreement use all tiles of each tiling, whereas the inspection analysis (Table~\\ref{tab:yield}) uses the 1{,}626 eligible resampled tiles. The 32 test views of the retraining partition contain 12 pothole annotations.}')
wr('external', s)

# tables written by code/44: class names and wording
for n, pairs in (('operating', [('Line', 'Linear'), ('Block', 'Interconnected'), ('Pit', 'Pothole'), ('seeds', 'training runs'),
                                 ('Tiles with line cracks', 'Tiles with linear cracking'), ('Tiles with block cracks', 'Tiles with interconnected cracking'),
                                 ('Tiles with pits', 'Tiles with potholes')]),
                 ('yield', [('seeds', 'training runs')]), ('blocks', [('seeds', 'training runs')])):
    p = f'{OUT}/{n}.tex'; t = io.open(p, encoding='utf-8').read()
    for a, b in pairs: t = t.replace(a, b)
    io.open(p, 'w', encoding='utf-8', newline='\n').write(t)
# box-prompted masks: only their orientation behaviour is used (Supplementary S5)
P = [r'\begin{table}[h]', r'\centering', r'\small',
     r'\caption{Orientation behaviour of the box measures for box-prompted linear-crack masks rotated from 0 to 90 degrees.}\label{tab:proxy}',
     r'\begin{tabular}{lrrr}', r'\toprule', r'Class & Masks & \multicolumn{2}{c}{Median ratio of largest to smallest value} \\',
     r' & & Box area & Box diagonal \\', r'\midrule', r'Linear cracking & 120 & 2.88 & 1.06 \\', r'\bottomrule', r'\end{tabular}', r'\end{table}']
wr('proxy', '\n'.join(P) + '\n')
print('revision tables written')
