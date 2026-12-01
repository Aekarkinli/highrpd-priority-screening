"""Second tracing set for interconnected cracking (block label). It contains 25 further block boxes from
stretch-separated test tiles not used in the first set (code/49_make_trace.py) and the 20 block boxes of the first set
again, all to be outlined with one explicit rule: the outer boundary of the connected crack network inside the box,
including the pavement cells enclosed by the cracks, as the affected area is measured in a condition survey; a single
crack branch without a network is outlined as a narrow band. In the first set many large-cell patterns were outlined as
crack bands, so the first-set outlines are kept as a separate measure (crack-band area). The help page shows the rater's
own first-set outlines as real examples. Results are stored under a separate browser key and exported as
trace_results_2.json.
Outputs: revision/verification/trace2.html, results/review1/trace_items_2.json"""
import os, io, json, base64, random, numpy as np, pandas as pd
import sys; sys.path.insert(0, 'code'); from inventory import read_yolo_txt
from PIL import Image, ImageDraw
from scipy.spatial import ConvexHull

S = 640; OUT = 'revision/verification'; N = 25
rng = random.Random(2028)
first = json.load(open('results/review1/trace_items.json')); IT = {i['id']: i for i in first['items']}
used = {i['stem'] for i in first['items']}
GT = pd.read_csv('results/tiles_gt_inventory.csv'); te = GT[GT.split_stretch == 'test']
rows = []
for stem in te.stem:
    for k, b in enumerate(read_yolo_txt(f'data/HighRPD/labels/{stem}.txt')):
        c = int(b[0]); x, y, w, h = [float(v) * S for v in b[1:5]]
        if c == 1 and min(w, h) >= 8 and stem not in used: rows.append(dict(stem=stem, k=k, cls=c, x=x, y=y, w=w, h=h))
B = pd.DataFrame(rows).sample(frac=1, random_state=41)
chosen = B.drop_duplicates('stem').head(N)


def b64(im, q=92):
    buf = io.BytesIO(); im.save(buf, 'JPEG', quality=q); return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()


items = []
for r in chosen.itertuples():
    m = max(24.0, 0.25 * max(r.w, r.h))
    x0, y0 = max(0, int(r.x - r.w / 2 - m)), max(0, int(r.y - r.h / 2 - m))
    x1, y1 = min(S, int(np.ceil(r.x + r.w / 2 + m))), min(S, int(np.ceil(r.y + r.h / 2 + m)))
    im = Image.open(f'data/HighRPD/images/{r.stem}.jpg').convert('RGB').crop((x0, y0, x1, y1))
    items.append(dict(id=f'T2_{r.stem}_{r.k}', stem=r.stem, k=int(r.k), cls=1, set='new', crop=[x0, y0, x1, y1],
                      box=[r.x - r.w / 2, r.y - r.h / 2, r.x + r.w / 2, r.y + r.h / 2], img=b64(im)))
for it in first['items']:                                   # the 20 block boxes of the first set, outlined again
    if it['cls'] != 1: continue
    x0, y0, x1, y1 = it['crop']
    im = Image.open(f'data/HighRPD/images/{it["stem"]}.jpg').convert('RGB').crop((x0, y0, x1, y1))
    items.append(dict(id='T2R_' + it['id'][2:], stem=it['stem'], k=it['k'], cls=1, set='repeat', crop=it['crop'], box=it['box'], img=b64(im)))
rng.shuffle(items)
json.dump(dict(filter='block boxes, side >= 8 px, one box per tile; 25 new boxes and the 20 block boxes of the first set', pool=int(B.stem.nunique()),
               rule='outer boundary of the connected crack network inside the box, enclosed cells included; single branch as narrow band',
               items=[{k: v for k, v in i.items() if k != 'img'} for i in items]), open('results/review1/trace_items_2.json', 'w'), indent=1)

# ---------------------------------------------------------------- real examples from the rater's first-set outlines
M = pd.read_csv('results/review1/trace_items_measured.csv'); TR = json.load(open('revision/verification/trace_results.json'))['results']


def render(item_id, hull=False, W=400):
    it = IT[item_id]; x0, y0, x1, y1 = it['crop']
    im = Image.open(f'data/HighRPD/images/{it["stem"]}.jpg').convert('RGB').crop((x0, y0, x1, y1))
    sc = W / max(im.size); im = im.resize((round(im.width * sc), round(im.height * sc)))
    ov = Image.new('RGBA', im.size, (0, 0, 0, 0)); g = ImageDraw.Draw(ov)
    polys = [[((px - x0) * sc, (py - y0) * sc) for px, py in sh['pts']] for sh in TR[item_id]['shapes'] if len(sh['pts']) > 2]
    if hull:
        P = np.array([p for q in polys for p in q]); H = P[ConvexHull(P).vertices]
        g.polygon([tuple(p) for p in H], fill=(40, 180, 90, 80), outline=(40, 180, 90, 255))
    else:
        for q in polys: g.polygon(q, fill=(47, 128, 255, 70), outline=(47, 128, 255, 255))
    g.rectangle([(v - o) * sc for v, o in zip(it['box'], (x0, y0, x0, y0))], outline=(255, 255, 255, 255), width=2)
    return b64(Image.alpha_composite(im.convert('RGBA'), ov).convert('RGB'), 88)


d = M[(M.cls == 1) & M.ratio.notna()].sort_values('ratio')
fine = d.iloc[-1].id                                          # dense fine network, outlined by its outer boundary
large = d.iloc[(d.ratio - 0.17).abs().argsort().iloc[0]].id   # large-cell pattern, outlined as crack bands
fig = lambda u, cap, col: (f'<figure style="display:inline-block;margin:6px;vertical-align:top;max-width:420px"><img src="{u}" style="max-width:100%">'
                           f'<figcaption><span style="color:{col};font-weight:600">{cap[0]}</span> {cap[1]}</figcaption></figure>')
block = ('<h3>Bu set için kural ve sizin ilk setteki gerçek çizimleriniz</h3>'
         '<p>Bu sette <b>45 ağ (blok) çatlağı kutusu</b> var: 25 yeni kutu ve ilk setteki 20 ağ çatlağı kutusu yeniden. İlk sette büyük hücreli '
         'desenlerin çoğunda yalnızca çatlak şeritleri çizilmişti; ince ve sık ağlarda ise dış sınır çizilmişti. Bu iki çizim farklı büyüklükleri '
         'ölçüyor. Makalede bozulma etütlerindeki tanımı kullanmak için bu sette <b>tek kural</b> uygulayın:</p>'
         '<ul><li><b>Birbirine bağlı çatlaklar</b> (ağ): çatlakların birbirine bağlandığı bölgenin <b>dış sınırını</b> tek bir çokgenle çizin. '
         'Çatlakların çevrelediği hücreler, büyük de olsalar, <b>içeride</b> kalır. Ağın dışında kalan sağlam kaplama dışarıda kalır.</li>'
         '<li><b>Ağ oluşturmayan tek bir çatlak kolu</b> kutudan geçiyorsa yalnızca o kolun dar şeridini çizin.</li>'
         '<li>Kutuda birbirinden ayrı iki ağ varsa her birini ayrı çokgen olarak çizin.</li></ul>'
         + fig(render(fine), ('Doğru:', 'ince, sık ağ; dış sınır çizilmiş, hücreler içeride. İlk setteki çiziminiz.'), '#1a7f37')
         + fig(render(large), ('Bu sette böyle çizmeyin:', 'büyük hücreli desende yalnız çatlak şeritleri çizilmiş. İlk setteki çiziminiz.'), '#c0392b')
         + fig(render(large, hull=True), ('Bu sette istenen:', 'aynı desende çatlakların bağlandığı bölgenin dış sınırı (yeşil, şeritlerinizin dış zarfından yaklaşık olarak çizildi); hücreler içeride.'), '#1a7f37')
         + '<p class="muted">Kutu sınırının dışına taşmayın; ağ kutudan dışarı devam ediyorsa çokgeni kutu kenarında kapatın.</p>')

html = open('code/trace_template.html', encoding='utf-8').read()
for a, b in (("const KEY='trace_results_v1';", "const KEY='trace_results_v2';"),
             ("a.download='trace_results.json'", "a.download='trace_results_2.json'"),
             ('<title>Bozulma izleme</title>', '<title>Ağ çatlağı izleme</title>')):
    assert a in html; html = html.replace(a, b)
i0 = html.index('<p>Toplam 75'); i1 = html.index('</p>', i0) + 4
html = html[:i0] + '<p>Bu ikinci sette yalnızca ağ (blok) çatlağı kutuları var. Her öğe yarım dakika kadar sürer; toplam yaklaşık 20–25 dakika.</p>' + block + html[i1:]
html = html.replace('/*ITEMS*/', 'const ITEMS = ' + json.dumps(items) + ';')
open(f'{OUT}/trace2.html', 'w', encoding='utf-8').write(html)
print('items', len(items), 'new', sum(i['set'] == 'new' for i in items), 'pool tiles', B.stem.nunique(), 'MB', round(os.path.getsize(f'{OUT}/trace2.html') / 1e6, 2))
