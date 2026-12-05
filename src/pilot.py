"""
PrivacyVision - Hafta 1 pilot denemesi

Tesseract OCR + regex (telefon/e-posta) ve OpenCV Haar yüz tespitini
sentetik görüntülerde çalıştırır; ön işlemesiz (raw) ve ön işlemeli (pre)
sonuçları etiketlerle karşılaştırır (IoU >= 0.5).

Kullanım:
    python src/pilot.py --data data/synthetic --conds clean noise blur --limit 30
Çıktılar:
    results/pilot/summary.csv          -> koşul / mod / sınıf bazında TP-FP-FN, P, R, F1
    results/pilot/vis/<kosul>_<mod>_*.png  -> kutu çizilmiş örnek görseller
"""
import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import cv2
import pytesseract

TELEFON_RE = re.compile(r"(?:\+90[\s-]?|0)?\(?5\d{2}\)?[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}")
EPOSTA_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
RENK = {"phone": (0, 0, 255), "email": (255, 0, 0), "face": (0, 180, 0)}


# ---------------------------------------------------------------- ön işleme
def on_isle(bgr):
    gri = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gri = cv2.fastNlMeansDenoising(gri, None, h=10)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gri)


# ---------------------------------------------------------------- OCR + regex
def ocr_tespit(img, dil):
    veri = pytesseract.image_to_data(img, lang=dil, output_type=pytesseract.Output.DICT)
    satirlar = defaultdict(list)
    for i, metin in enumerate(veri["text"]):
        if metin.strip() and float(veri["conf"][i]) > 0:
            anahtar = (veri["block_num"][i], veri["par_num"][i], veri["line_num"][i])
            x, y, w, h = veri["left"][i], veri["top"][i], veri["width"][i], veri["height"][i]
            satirlar[anahtar].append((metin, (x, y, x + w, y + h)))

    tespitler = []
    for kelimeler in satirlar.values():
        # satırı birleştir, her kelimenin karakter aralığını tut
        metin, araliklar = "", []
        for k, kutu in kelimeler:
            bas = len(metin)
            metin += k + " "
            araliklar.append((bas, bas + len(k), kutu))
        for sinif, desen in (("email", EPOSTA_RE), ("phone", TELEFON_RE)):
            for m in desen.finditer(metin):
                kutular = [kt for b, s, kt in araliklar if b < m.end() and s > m.start()]
                if kutular:
                    tespitler.append({"class": sinif, "text": m.group(),
                                      "bbox": [min(k[0] for k in kutular), min(k[1] for k in kutular),
                                               max(k[2] for k in kutular), max(k[3] for k in kutular)]})
    return tespitler


# ---------------------------------------------------------------- yüz
YUZ = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
if YUZ.empty():
    print("UYARI: Haar yüz modeli bulunamadı, yüz tespiti atlanıyor. (pip install opencv-python==4.10.0.84)")


def yuz_tespit(img):
    if YUZ.empty():
        return []
    gri = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    kutular = YUZ.detectMultiScale(gri, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    return [{"class": "face", "bbox": [int(x), int(y), int(x + w), int(y + h)]} for x, y, w, h in kutular]


# ---------------------------------------------------------------- değerlendirme
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    kes = ix * iy
    bir = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - kes
    return kes / bir if bir else 0.0


def ioa(tahmin_kutu, gercek_kutu):
    """Tahmin kutusunun ne kadarı etiket kutusunun içinde (intersection over prediction area)."""
    ix = max(0, min(tahmin_kutu[2], gercek_kutu[2]) - max(tahmin_kutu[0], gercek_kutu[0]))
    iy = max(0, min(tahmin_kutu[3], gercek_kutu[3]) - max(tahmin_kutu[1], gercek_kutu[1]))
    alan = (tahmin_kutu[2] - tahmin_kutu[0]) * (tahmin_kutu[3] - tahmin_kutu[1])
    return ix * iy / alan if alan else 0.0


def eslestir(tahmin, gercek, esik=0.5, yuz_olcut="ioa"):
    """Sınıf bazında açgözlü eşleştirme -> {sinif: [TP, FP, FN, iou_toplam]}

    Yüz etiketi yapıştırılan portrenin tamamıdır; dedektör ise sadece yüzü
    (daha küçük kutu) döndürür. Bu yüzden yüz için varsayılan ölçüt IoA:
    tahmin kutusunun >= %50'si etiket kutusunun içindeyse doğru sayılır.
    """
    sonuc = defaultdict(lambda: [0, 0, 0, 0.0])
    for sinif in ("phone", "email", "face"):
        olcut = ioa if (sinif == "face" and yuz_olcut == "ioa") else iou
        t = [d["bbox"] for d in tahmin if d["class"] == sinif]
        g = [d["bbox"] for d in gercek if d["class"] == sinif]
        kullanildi = set()
        for tb in t:
            en_iyi, j = 0.0, -1
            for k, gb in enumerate(g):
                if k not in kullanildi and (v := olcut(tb, gb)) > en_iyi:
                    en_iyi, j = v, k
            if en_iyi >= esik:
                kullanildi.add(j)
                sonuc[sinif][0] += 1
                sonuc[sinif][3] += iou(tb, g[j])
            else:
                sonuc[sinif][1] += 1
        sonuc[sinif][2] += len(g) - len(kullanildi)
    return sonuc


def ciz(bgr, tespitler, gercek):
    vis = bgr.copy()
    for g in gercek:
        x0, y0, x1, y1 = g["bbox"]
        cv2.rectangle(vis, (x0, y0), (x1, y1), (160, 160, 160), 1)
    for d in tespitler:
        x0, y0, x1, y1 = d["bbox"]
        cv2.rectangle(vis, (x0, y0), (x1, y1), RENK[d["class"]], 2)
        cv2.putText(vis, d["class"], (x0, max(12, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, RENK[d["class"]], 1)
    return vis


# ---------------------------------------------------------------- ana akış
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synthetic")
    ap.add_argument("--conds", nargs="+", default=["clean", "noise", "blur", "low_contrast", "jpeg_q15", "downscale"])
    ap.add_argument("--limit", type=int, default=30)
    ap.add_argument("--out", default="results/pilot")
    ap.add_argument("--vis", type=int, default=3, help="koşul/mod başına kaydedilecek görsel sayısı")
    a = ap.parse_args()

    diller = pytesseract.get_tesseract_languages() if hasattr(pytesseract, "get_tesseract_languages") \
        else pytesseract.get_languages(config="")
    dil = "tur+eng" if "tur" in diller else "eng"
    print("Tesseract dili:", dil, "" if dil == "tur+eng" else "(Türkçe paket yok, eng ile devam)")

    veri, out = Path(a.data), Path(a.out)
    (out / "vis").mkdir(parents=True, exist_ok=True)
    etiketler = sorted((veri / "labels").glob("*.json"))[: a.limit]

    satirlar = []
    for kosul in a.conds:
        for mod in ("raw", "pre"):
            toplam = defaultdict(lambda: [0, 0, 0, 0.0])
            for n, ep in enumerate(etiketler):
                etiket = json.loads(ep.read_text(encoding="utf-8"))
                bgr = cv2.imread(str(veri / kosul / etiket["image"]))
                girdi = bgr if mod == "raw" else on_isle(bgr)
                tahmin = ocr_tespit(girdi, dil) + yuz_tespit(girdi)
                for s, v in eslestir(tahmin, etiket["objects"]).items():
                    for i in range(4):
                        toplam[s][i] += v[i]
                if n < a.vis:
                    cv2.imwrite(str(out / "vis" / f"{kosul}_{mod}_{ep.stem}.png"), ciz(bgr, tahmin, etiket["objects"]))
            for s, (tp, fp, fn, iou_t) in toplam.items():
                p = tp / (tp + fp) if tp + fp else 0.0
                r = tp / (tp + fn) if tp + fn else 0.0
                f1 = 2 * p * r / (p + r) if p + r else 0.0
                satirlar.append([kosul, mod, s, tp, fp, fn, round(p, 3), round(r, 3), round(f1, 3),
                                 round(iou_t / tp, 3) if tp else 0.0])
                print(f"{kosul:13s} {mod:4s} {s:6s} TP={tp:3d} FP={fp:3d} FN={fn:3d} "
                      f"P={p:.2f} R={r:.2f} F1={f1:.2f}")

    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["condition", "mode", "class", "TP", "FP", "FN", "precision", "recall", "f1", "mean_iou"])
        w.writerows(satirlar)
    print("Özet ->", out / "summary.csv")


if __name__ == "__main__":
    main()
