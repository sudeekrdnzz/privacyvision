"""Değerlendirme ölçütleri: IoU, IoA ve sınıf bazında P/R/F1."""
from collections import defaultdict


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    kes = ix * iy
    bir = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - kes
    return kes / bir if bir else 0.0


def ioa(t, g):
    """Tahmin kutusunun etiket içinde kalan oranı (yüz için)."""
    ix = max(0, min(t[2], g[2]) - max(t[0], g[0]))
    iy = max(0, min(t[3], g[3]) - max(t[1], g[1]))
    alan = (t[2] - t[0]) * (t[3] - t[1])
    return ix * iy / alan if alan else 0.0


def metin_kapsama(t, g):
    """Elle çizilmiş metin kutuları için ölçüt (gerçek fotoğraflar).
    Elle çizilen kutular satır yüksekliğinden daha uzun çizilir, OCR kutuları ise
    harflere sıkı oturur; bu yüzden IoU düşük çıkar. Bu ölçütte tahmin kutusunun
    büyük kısmı etiketin içinde olmalı VE etiketin yatay genişliğinin yeterli kısmını
    kapsamalıdır (metnin yarısını kaçıran tespit kabul edilmez)."""
    ix = max(0, min(t[2], g[2]) - max(t[0], g[0]))
    genislik = g[2] - g[0]
    return min(ioa(t, g), ix / genislik if genislik else 0.0)


def eslestir(tahmin, gercek, siniflar=("phone", "email", "face"), esik=0.5, metin_olcut="iou"):
    """-> {sinif: [TP, FP, FN]}
    metin_olcut: "iou" (sentetik veri, kutular piksel hassasiyetinde) veya
                 "kapsama" (gerçek fotoğraf, elle çizilmiş kutular)."""
    sonuc = defaultdict(lambda: [0, 0, 0])
    for s in siniflar:
        olcut = ioa if s == "face" else (iou if metin_olcut == "iou" else metin_kapsama)
        t = [d["bbox"] for d in tahmin if d["class"] == s]
        g = [d["bbox"] for d in gercek if d["class"] == s]
        kullanildi = set()
        for tb in t:
            en_iyi, j = 0.0, -1
            for k, gb in enumerate(g):
                if k not in kullanildi and (v := olcut(tb, gb)) > en_iyi:
                    en_iyi, j = v, k
            if en_iyi >= esik:
                kullanildi.add(j)
                sonuc[s][0] += 1
            elif s == "face" and any(olcut(tb, g[k]) >= esik for k in kullanildi):
                # Etiket portrenin tamamı; grup fotoğrafında 2. ve 3. yüz de aynı
                # bölgenin içinde doğru tespittir -> ne TP ne FP (yok sayılır).
                continue
            else:
                sonuc[s][1] += 1
        sonuc[s][2] += len(g) - len(kullanildi)
    return sonuc


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)
