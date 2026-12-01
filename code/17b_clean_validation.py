"""Removes from the validation subset of the stretch-separated partition the frames that the rotation-tolerant overlap
check (code/28_val_overlap_check.py) found to overlap a training frame. Their tiles are marked 'drop', so checkpoint
and operating-threshold selection use validation pavement that does not overlap training pavement. The original
allocation is kept in the column split_stretch_alloc. Run after 17_make_stretch_split.py and 28_val_overlap_check.py.
Outputs: split_stretch in results/tiles_index.csv, results/tiles_gt_inventory.csv and results/stretch_blocks.csv;
data/splits/stretch_val.txt"""
import os, json, pandas as pd

V = json.load(open('results/revision/val_overlap_check.json'))['val_frames']
for f in ('results/tiles_index.csv', 'results/tiles_gt_inventory.csv', 'results/stretch_blocks.csv'):
    d = pd.read_csv(f)
    if 'split_stretch_alloc' not in d.columns: d['split_stretch_alloc'] = d['split_stretch']
    d['split_stretch'] = d['split_stretch_alloc']
    d.loc[d.src.isin(V) & (d.split_stretch == 'val'), 'split_stretch'] = 'drop'
    d.to_csv(f, index=False)
    if f.endswith('tiles_gt_inventory.csv'):
        val = d[d.split_stretch == 'val']
        with open('data/splits/stretch_val.txt', 'w') as fh:
            fh.write('\n'.join(os.path.abspath(f'data/HighRPD/images/{s}.jpg') for s in val.stem) + '\n')
        print('validation frames', val.src.nunique(), 'tiles', len(val), 'removed frames', len(V))
