"""Blind check of inspection yield on UAV-PDD2023 (comment R2.7). Of the 1,626 resampled tiles with at least half of
their area inside the image, the top 10% (163 tiles) by the detection-based score of YOLO11s (main partition, seed 42,
operating threshold 0.15; ties broken at random with a fixed seed) and a simple random sample of 163 tiles are merged;
tiles in both lists are shown once. Each tile is shown at the native resolution of about 3 mm per pixel (the 4 m
footprint cropped from the original image), without detections or annotations and in random order, so the rater does
not know to which list a tile belongs. The rater assigns one of five categories.
Outputs: revision/verification/verify_C.html, revision/verification/C/*.jpg, results/review1/verify_c_items.json"""
import os, sys, json, numpy as np, pandas as pd
from importlib import import_module
from PIL import Image
sys.path.insert(0, 'code')
RA = import_module('18_revision_analyses')

F, S = 3.0 / 6.3, 640; NAT = S / F
OUT = 'revision/verification'; os.makedirs(f'{OUT}/C', exist_ok=True)
U = pd.read_csv('results/uavpdd_tiles_gsd_index.csv'); U = U[U.valid_fraction >= 0.5].reset_index(drop=True); us = list(U.stem)
T = json.load(open('results/revision/y11s_stretch/revision.json'))['t_sel']
P0 = json.load(open('results/runs/y11s_stretch_s42/pred_uavpdd_gsd_matched_conf005.json'))
Fp = RA.features({s: P0.get(s, []) for s in us}, us, T); pr, _ = RA.score(Fp)
rng = np.random.default_rng(2029)
k = int(round(0.10 * len(us)))
order = np.lexsort((rng.random(len(us)), -np.asarray(pr)))
top = set(np.array(us)[order[:k]]); rand = set(rng.choice(us, k, replace=False))
stems = sorted(top | rand); rng.shuffle(stems)
for s in stems:
    r = U[U.stem == s].iloc[0]
    im = Image.open(f'data/external/JPEGImages/{r.image}.jpg').convert('RGB')
    x0, y0 = int(round(r.col * NAT)), int(round(r.row * NAT))
    im.crop((x0, y0, min(im.width, int(round(x0 + NAT))), min(im.height, int(round(y0 + NAT))))).save(f'{OUT}/C/{s}.jpg', quality=90)
json.dump(dict(threshold=T, k=k, eligible=len(us), top=sorted(top), random=sorted(rand), shown=stems,
               score={s: float(v) for s, v in zip(us, pr) if s in top | rand}, n_det={s: int(v) for s, v in zip(us, Fp.n_boxes.values) if s in top | rand}),
          open('results/review1/verify_c_items.json', 'w'), indent=1)

html = r"""<!doctype html><html lang="tr"><head><meta charset="utf-8"><title>Kör denetim</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#f6f6f4;--fg:#1d1d1b;--mut:#6b6b66;--line:#d6d6d0;--card:#fff;--acc:#2456c8}
@media (prefers-color-scheme:dark){:root{--bg:#1b1b1a;--fg:#ecece8;--mut:#a3a39c;--line:#3a3a37;--card:#252523;--acc:#7da2ff}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,Segoe UI,sans-serif}
header{display:flex;gap:12px;align-items:center;padding:10px 16px;border-bottom:1px solid var(--line);flex-wrap:wrap}
header b{font-size:16px}.sp{flex:1}button{font:inherit;padding:6px 12px;border:1px solid var(--line);background:var(--card);color:var(--fg);border-radius:6px;cursor:pointer}
button.on{background:var(--acc);color:#fff;border-color:var(--acc)}
main{display:flex;gap:16px;padding:16px;flex-wrap:wrap}#wrap{flex:1 1 640px;min-width:300px;overflow:auto;background:#000;border-radius:6px;max-height:calc(100vh - 90px)}
#wrap img{display:block;width:100%;height:auto;cursor:zoom-in}#wrap.z img{width:auto;max-width:none;cursor:zoom-out}
aside{flex:0 1 330px;display:flex;flex-direction:column;gap:8px}.opt{display:flex;gap:8px;align-items:flex-start;text-align:left;width:100%}
.k{display:inline-block;min-width:22px;text-align:center;border:1px solid var(--line);border-radius:4px;font-size:13px}
.mut{color:var(--mut);font-size:13px}#help{position:fixed;inset:0;background:rgba(0,0,0,.55);display:none;align-items:center;justify-content:center;padding:16px}
#help .card{background:var(--card);max-width:760px;max-height:90vh;overflow:auto;padding:20px 24px;border-radius:10px}
</style></head><body>
<header><b>Kör denetim (R2.7)</b><span id="prog" class="mut"></span><span class="sp"></span>
<button onclick="go(-1)">← Önceki</button><button onclick="go(1)">Sonraki →</button><button onclick="showHelp(1)">? Açıklama</button><button onclick="exp()">Sonuçları indir</button></header>
<main><div id="wrap"><img id="im" alt="" onclick="document.getElementById('wrap').classList.toggle('z')"></div>
<aside><div class="mut">Görüntünün tamamına bakın; ayrıntı için resme tıklayarak gerçek boyuta büyütün. Karodaki en önemli durumu seçin (sıra: 1 &gt; 2 &gt; 3 &gt; 4).</div>
<div id="opts"></div><div class="mut" id="cur"></div>
<div class="mut">Çalışmanız bu tarayıcıda otomatik saklanır. Bitince <b>Sonuçları indir</b> ile <code>verify_C_results.json</code> dosyasını <code>revision/verification</code> klasörüne koyun.</div></aside></main>
<div id="help" onclick="if(event.target===this)showHelp(0)"><div class="card">
<h2>Ne yapıyoruz?</h2>
<p>Hakem 2 (R2.7), puana göre öncelik verilen karolarda gerçekten bozulma olup olmadığının elle doğrulanmasını istedi. Bu sayfada ikinci veri setinden (UAV-PDD2023) yaklaşık 4 m × 4 m'lik karolar, asıl çözünürlükte (yaklaşık 3 mm/piksel) gösteriliyor. Karoların bir kısmı modelin en yüksek öncelik verdiği %10'dan, bir kısmı rastgele seçildi; hangisinin hangisi olduğu gösterilmiyor ve tespit kutuları çizilmiyor. Böylece değerlendirme kör yapılıyor.</p>
<h3>Kategoriler (klavye 1–5)</h3>
<ol>
<li><b>Aktif bozulma</b>: açık (dolgusuz) çatlak, birbirine bağlı çatlak ağı ya da çukur. İnce ama açıkça görülen açık çatlaklar da buraya girer.</li>
<li><b>Onarım ya da yalıtılmış çatlak</b>: yama, dolgu malzemesiyle kapatılmış (koyu, düzgün kenarlı şerit) çatlak; aktif açık çatlak görünmüyor.</li>
<li><b>Başka bozulma</b>: analizdeki sınıflar dışında bir bozulma (ör. tekerlek izi oturması, yüzey ayrışması, kabarma) var; aktif çatlak ya da çukur yok.</li>
<li><b>Görünür bozulma yok</b>: sağlam kaplama; şerit çizgisi, gölge, leke, ek yeri ya da kaplama dokusu bozulma sayılmaz.</li>
<li><b>Karar verilemez</b>: görüntü kalitesi, gölge ya da karonun büyük kısmının boş olması nedeniyle karar verilemiyor.</li>
</ol>
<p><b>Birden çok durum varsa</b> sıradaki ilkini seçin: aktif bozulma varsa her zaman 1; yoksa onarım varsa 2; yoksa başka bozulma varsa 3.</p>
<p><b>Örnekler.</b> Yamanın kenarında açık çatlak görünüyorsa → 1. Koyu dolgulu düz bir şerit, yanında açık çatlak yok → 2. Yalnız beyaz şerit çizgisi ve yağ lekesi → 4. Karonun yarısı siyah (görüntü dışı), kalan kısım sağlam → 4. Çok bulanık ve çatlak mı gölge mi ayırt edilemiyor → 5.</p>
/*EXAMPLES*/
<p>Klavye: <span class="k">1</span>–<span class="k">5</span> seç ve sonrakine geç, <span class="k">←</span> <span class="k">→</span> gezin, <span class="k">Z</span> büyüt/küçült. Her karo birkaç saniye sürer; toplam yaklaşık 30–45 dakika.</p>
<p style="text-align:right"><button class="on" onclick="showHelp(0)">Başla</button></p></div></div>
<script>
const ITEMS=/*ITEMS*/;
const LAB=[['active','Aktif bozulma (açık çatlak, çatlak ağı, çukur)'],['repair','Onarım ya da yalıtılmış çatlak'],['other','Başka bozulma'],['none','Görünür bozulma yok'],['unsure','Karar verilemez']];
const KEY='verify_c_v1';let R={};try{R=JSON.parse(localStorage.getItem(KEY)||'{}')}catch(e){R={}}
let idx=0;try{idx=+localStorage.getItem(KEY+'_idx')||0}catch(e){}
const save=()=>{try{localStorage.setItem(KEY,JSON.stringify(R));localStorage.setItem(KEY+'_idx',idx)}catch(e){}};
const opts=document.getElementById('opts');
LAB.forEach(([v,t],i)=>{const b=document.createElement('button');b.className='opt';b.id='o_'+v;b.innerHTML=`<span class="k">${i+1}</span><span>${t}</span>`;b.onclick=()=>pick(v);opts.appendChild(b)});
function show(){const s=ITEMS[idx];document.getElementById('im').src='C/'+s+'.jpg';document.getElementById('wrap').classList.remove('z');
 const n=Object.keys(R).length;document.getElementById('prog').textContent=`Karo ${idx+1}/${ITEMS.length}, değerlendirilen ${n}/${ITEMS.length}`;
 LAB.forEach(([v])=>document.getElementById('o_'+v).classList.toggle('on',R[s]&&R[s].label===v));
 document.getElementById('cur').textContent=R[s]?'Seçili: '+LAB.find(l=>l[0]===R[s].label)[1]:'Henüz seçilmedi';save()}
function pick(v){R[ITEMS[idx]]={label:v};save();if(idx<ITEMS.length-1)idx++;show()}
function go(d){idx=Math.max(0,Math.min(ITEMS.length-1,idx+d));show()}
function showHelp(v){document.getElementById('help').style.display=v?'flex':'none';try{localStorage.setItem(KEY+'_seen','1')}catch(e){}}
function exp(){const blob=new Blob([JSON.stringify({saved:new Date().toISOString(),results:R},null,1)],{type:'application/json'});const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='verify_C_results.json';a.click()}
document.addEventListener('keydown',e=>{if(document.getElementById('help').style.display==='flex'){if(e.key==='Escape'||e.key==='Enter')showHelp(0);return}
 if(e.key>='1'&&e.key<='5')pick(LAB[+e.key-1][0]);else if(e.key==='ArrowRight')go(1);else if(e.key==='ArrowLeft')go(-1);else if(e.key==='z'||e.key==='Z')document.getElementById('wrap').classList.toggle('z')});
let seen=null;try{seen=localStorage.getItem(KEY+'_seen')}catch(e){}if(!seen)showHelp(1);show();
</script></body></html>"""
from importlib import import_module as _im
EX = _im('59_verify_examples_html').html()
open(f'{OUT}/verify_C.html', 'w', encoding='utf-8').write(html.replace('/*ITEMS*/', json.dumps(stems)).replace('/*EXAMPLES*/', EX))
print('top', len(top), 'random', len(rand), 'both', len(top & rand), 'shown', len(stems))
