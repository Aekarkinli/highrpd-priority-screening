"""Real example tiles for the help page of the blind check (code/56_make_verify_c.py). The tiles were chosen by eye from
the candidates of code/58_verify_examples.py: eligible UAV-PDD2023 tiles that are not among the tiles to be judged.
The dataset annotation of the feature is drawn as a red frame to point it out; the tiles to be judged are shown without
any frame."""
import io, base64, xml.etree.ElementTree as ET
import pandas as pd
from PIL import Image, ImageDraw

F, S = 3.0 / 6.3, 640; NAT = S / F
EXAMPLES = [
    ('1', 'Aktif bozulma: açık çatlaklar', 'lr_00029_bottom_left_g00', 'Enine ve boyuna açık çatlaklar; kenarları düzensiz, içleri koyu ve dolgusuz.'),
    ('1', 'Aktif bozulma: ince açık çatlaklar', 'lr_00036_bottom_right_g00', 'İnce ama açıkça görülen kıvrımlı çatlaklar. Büyütünce net seçiliyorsa 1 seçin.'),
    ('1', 'Aktif bozulma: çatlak ağı', 'lr_00038_bottom_right_g00', 'Birbirine bağlanan çatlaklar küçük hücreler oluşturuyor.'),
    ('1', 'Aktif bozulma: çukur', 'lr_00378_top_left_g00', 'Şerit kenarında küçük çukur; malzeme kaybı, koyu ve düzensiz iç kısım.'),
    ('2', 'Onarım: yalıtılmış (dolgulu) çatlak', 'lr_00084_bottom_right_g00', 'Koyu, düzgün kenarlı, kalın şerit: çatlak bitümle doldurulmuş. Yanında açık çatlak yoksa 2.'),
    ('2', 'Onarım: yama', 'lr_00445_top_left_g00', 'Çevresinden biraz farklı tonda, düz kenarlı dikdörtgen bölge.'),
    ('4', 'Görünür bozulma yok: lekeler', 'lr_00387_top_left_g00', 'Koyu yağ ve su lekeleri, tekerlek izleri boyunca kirlenme bozulma sayılmaz.'),
    ('4', 'Görünür bozulma yok: çizgi ve kenar', 'lr_00382_bottom_left_g00', 'Şerit çizgileri, bordür, oluk ve kaplama dokusu bozulma sayılmaz.'),
]


def html(width=460):
    U = pd.read_csv('results/uavpdd_tiles_gsd_index.csv').set_index('stem')
    out = ['<h3>Gerçek örnekler</h3><p>Aşağıdaki karolar aynı veri setinden, ama değerlendireceğiniz karoların dışından seçildi. '
           'Kırmızı çerçeve yalnızca burada, özelliği göstermek için çizildi; değerlendirmede hiçbir çerçeve gösterilmeyecek.</p>']
    for key, title, stem, cap in EXAMPLES:
        r = U.loc[stem]; im = Image.open(f'data/external/JPEGImages/{r.image}.jpg').convert('RGB')
        x0, y0 = int(round(r.col * NAT)), int(round(r.row * NAT))
        t = im.crop((x0, y0, min(im.width, int(x0 + NAT)), min(im.height, int(y0 + NAT)))); g = ImageDraw.Draw(t)
        for o in ET.parse(f'data/external/Annotations/{r.image}.xml').getroot().findall('object'):
            bb = o.find('bndbox'); b = [float(bb.find(k).text) for k in ('xmin', 'ymin', 'xmax', 'ymax')]
            b = [b[0] - x0, b[1] - y0, b[2] - x0, b[3] - y0]
            if min(b[2], NAT) - max(b[0], 0) > 20 and min(b[3], NAT) - max(b[1], 0) > 20: g.rectangle(b, outline=(230, 30, 30), width=7)
        t.thumbnail((width, width)); buf = io.BytesIO(); t.save(buf, 'JPEG', quality=85)
        out.append(f'<figure style="display:inline-block;margin:6px;vertical-align:top;max-width:{width}px"><img src="data:image/jpeg;base64,'
                   f'{base64.b64encode(buf.getvalue()).decode()}" style="max-width:100%"><figcaption><b>{key} – {title}.</b> {cap}</figcaption></figure>')
    out.append('<p><b>3 – Başka bozulma</b> için örnek: tekerlek izinde oturma (şerit boyunca çökmüş, gölgeli bant), yüzeyde agrega kaybı '
               '(pürüzlü, açık renkli geniş alan) ya da kabarma. Bu veri setinde nadirdir. <b>5 – Karar verilemez</b>: yoğun gölge, bulanıklık ya da '
               'yansıma nedeniyle çatlak mı leke mi ayırt edilemiyorsa.</p>')
    return '\n'.join(out)
