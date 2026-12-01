"""Analysis of the blind check of inspection yield (revision/verification/verify_C_results.json, items from
code/56_make_verify_c.py). For the top 10% by the detection-based score and for the random sample, the share of tiles
in each category is reported with Wilson 95% intervals, together with the difference in the share of active distress
(bootstrap interval over tiles, tiles in both lists counted in both). The random sample also gives the agreement between
the rater's judgement and the dataset annotations of the three classes.
Output: results/review1/verify_c_analysis.json and revision/paper/supp_tables/blind.tex"""
import sys, json, numpy as np, pandas as pd
RES = sys.argv[1] if len(sys.argv) > 1 else 'revision/verification/verify_C_results.json'
PRE = sys.argv[2] if len(sys.argv) > 2 else ''
from scipy.stats import norm

K = json.load(open('results/review1/verify_c_items.json'))
R = json.load(open(RES))['results']
U = pd.read_csv('results/uavpdd_tiles_gsd_index.csv').set_index('stem')
CATS = ['active', 'repair', 'other', 'none', 'unsure']
NAMES = {'active': 'Active distress', 'repair': 'Repair or sealed crack', 'other': 'Other distress', 'none': 'No visible distress', 'unsure': 'Cannot be judged'}


def wilson(k, n, z=norm.ppf(0.975)):
    if n == 0: return [np.nan, np.nan]
    p = k / n; c = (p + z * z / (2 * n)) / (1 + z * z / n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [float(c - h), float(c + h)]


out = dict(judged=len(R), shown=len(K['shown']))
lab = {s: R[s]['label'] for s in K['shown'] if s in R}
for name in ('top', 'random'):
    L = [lab[s] for s in K[name] if s in lab]; n = len(L)
    out[name] = dict(n=n, **{c: dict(k=L.count(c), share=L.count(c) / n if n else np.nan, ci=wilson(L.count(c), n)) for c in CATS})
rng = np.random.default_rng(5)
a = np.array([lab[s] == 'active' for s in K['top'] if s in lab], float); b = np.array([lab[s] == 'active' for s in K['random'] if s in lab], float)
d = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(10000)]
out['active_difference'] = dict(point=float(a.mean() - b.mean()), ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))])
# agreement with the annotations of the three classes on the random sample
ann = {s: int(U.loc[s, 'n'] > 0) for s in K['random']}
rs = [s for s in K['random'] if s in lab]
tab = pd.crosstab(pd.Series([lab[s] for s in rs], name='judged'), pd.Series([ann[s] for s in rs], name='annotated'))
out['random_vs_annotation'] = {str(k): {str(c): int(v) for c, v in r.items()} for k, r in tab.to_dict('index').items()}
json.dump(out, open(PRE + 'results/review1/verify_c_analysis.json' if not PRE else PRE + 'verify_c_analysis.json', 'w'), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))

f = lambda x: f'{100 * x:.0f}'
rows = []
for c in CATS:
    t, r = out['top'][c], out['random'][c]
    rows.append(f"{NAMES[c]} & {t['k']} & {f(t['share'])} & {r['k']} & {f(r['share'])} \\\\")
T = [r'\begin{table}[h]', r'\centering\footnotesize',
     r'\caption{Blind check of inspected tiles on UAV-PDD2023 at the native resolution: the 10\% of eligible tiles ranked highest by the detection-based score of one YOLO11s training run and a random sample of the same size.}\label{tab:s_blind}',
     r'\begin{tabular}{lrrrr}', r'\toprule', r' & \multicolumn{2}{c}{Top 10\% by score} & \multicolumn{2}{c}{Random sample} \\',
     r'Judgement & Tiles & Share, \% & Tiles & Share, \% \\', r'\midrule'] + rows + [
     r'\midrule', f"Tiles judged & {out['top']['n']} & & {out['random']['n']} & \\\\", r'\bottomrule', r'\end{tabular}',
     r'\par\smallskip\parbox{0.95\textwidth}{\scriptsize Tiles in both lists were judged once and are counted in both columns. When several categories applied, the first in the order of the table was chosen.}',
     r'\end{table}']
open(PRE + 'blind.tex' if PRE else 'revision/paper/supp_tables/blind.tex', 'w', encoding='utf-8').write('\n'.join(T) + '\n')
