"""
Gerçek fotoğrafların etiketli değerlendirmesi (makesense.ai etiketleri)

Etiket dosyası: makesense.ai'den "VOC XML" (zip) veya "CSV" olarak dışa aktarılır.
Etiket adları: phone, email, face  (telefon / e-posta / yüz de kabul edilir)

Kullanım:
    python src/eval_real.py --images data/real --labels data/real_labels.zip
Çıktı: results/real_eval.csv  (alt küme x ön işleme x sınıf: TP, FP, FN, P, R, F1)
Alt küme dosya adının başından alınır: basili..., elyazisi...
"""
import argparse
import csv
import re
import zipfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import cv2
import pytesseract

import detect_face
from metrics import eslestir, prf
from privacyvision import isle

AD_ESLE = {"phone": "phone", "telefon": "phone", "tel": "phone",
           "email": "email", "e-mail": "email", "eposta": "email", "e-posta": "email", "mail": "email",
           "face": "face", "yuz": "face", "yüz": "face"}


def anahtar(ad):
    """Dosya adını karşılaştırma anahtarına çevirir: klasör ve tüm resim uzantıları atılır.
    'basili1.jpg.jpeg', 'basili1.jpg', 'images/basili1.JPEG' -> 'basili1'"""
    ad = Path(str(ad).replace("\\", "/")).name.strip().lower()
    while True:
        yeni = re.sub(r"\.(jpe?g|png)$", "", ad)
        if yeni == ad:
            return ad
        ad = yeni


def _sinif(ad):
    s = AD_ESLE.get(ad.strip().lower())
    if s is None:
        raise ValueError(f"Bilinmeyen etiket adı: '{ad}' (phone / email / face kullanın)")
    return s


def _voc_oku(metin, etiketler, xml_adi=""):
    kok = ET.fromstring(metin)
    dosya = anahtar(kok.findtext("filename") or xml_adi.rsplit(".", 1)[0])
    for o in kok.findall("object"):
        b = o.find("bndbox")
        kutu = [int(float(b.findtext(k))) for k in ("xmin", "ymin", "xmax", "ymax")]
        etiketler[dosya].append({"class": _sinif(o.findtext("name")), "bbox": kutu})


def etiket_yukle(yol):
    yol = Path(yol)
    etiketler = defaultdict(list)
    if yol.suffix.lower() == ".zip":
        with zipfile.ZipFile(yol) as z:
            for ad in z.namelist():
                if ad.lower().endswith(".xml"):
                    _voc_oku(z.read(ad), etiketler, Path(ad).name)
                elif ad.lower().endswith(".csv"):
                    _csv_oku(z.read(ad).decode("utf-8-sig").splitlines(), etiketler)
    elif yol.is_dir():
        for p in yol.glob("*.xml"):
            _voc_oku(p.read_bytes(), etiketler, p.name)
    elif yol.suffix.lower() == ".csv":
        _csv_oku(yol.read_text(encoding="utf-8-sig").splitlines(), etiketler)
    else:
        raise ValueError("Etiket dosyası .zip (VOC XML), .csv veya XML klasörü olmalı.")
    return etiketler


def _csv_oku(satirlar, etiketler):
    # makesense CSV: label_name,bbox_x,bbox_y,bbox_width,bbox_height,image_name,image_width,image_height
    for r in csv.reader(satirlar):
        if len(r) < 6 or not re.fullmatch(r"-?\d+(\.\d+)?", r[1].strip()):
            continue  # başlık veya boş satır
        x, y, w, h = (int(float(v)) for v in r[1:5])
        etiketler[anahtar(r[5])].append({"class": _sinif(r[0]), "bbox": [x, y, x + w, y + h]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="data/real")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--pre", nargs="+", default=["none", "clahe"])
    ap.add_argument("--face", default="yunet")
    ap.add_argument("--max-side", type=int, default=1600)
    ap.add_argument("--out", default="results/real_eval.csv")
    ap.add_argument("--metric", default="kapsama", choices=["kapsama", "iou"],
                    help="metin eşleşme ölçütü (varsayılan: kapsama; elle çizilmiş kutular için)")
    a = ap.parse_args()

    etiketler = etiket_yukle(a.labels)
    dil = "tur+eng" if "tur" in pytesseract.get_languages(config="") else "eng"
    yuz = None if a.face == "none" else detect_face.olustur(a.face)
    dosyalar = sorted(p for p in Path(a.images).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    print(f"Etiket dosyasında {len(etiketler)} görüntü, {sum(map(len, etiketler.values()))} kutu bulundu.")
    eksik = [p.name for p in dosyalar if anahtar(p.name) not in etiketler]
    if eksik:
        print("UYARI: etiketi olmayan görüntüler:", eksik)
        print("       Etiket dosyasındaki adlar:", sorted(etiketler))
        if len(eksik) == len(dosyalar):
            raise SystemExit("Hiçbir görüntü etiketle eşleşmedi; durduruldu.")

    sayac = defaultdict(lambda: [0, 0, 0])
    for p in dosyalar:
        bgr = cv2.imread(str(p))
        h, w = bgr.shape[:2]
        k = min(1.0, a.max_side / max(h, w))
        if k < 1:
            bgr = cv2.resize(bgr, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)
        gercek = [{"class": e["class"], "bbox": [int(v * k) for v in e["bbox"]]} for e in etiketler.get(anahtar(p.name), [])]
        alt_kume = re.match(r"[a-zA-ZçğıöşüÇĞİÖŞÜ_]+", p.stem).group().rstrip("_")
        for on_isleme in a.pre:
            tahmin = isle(bgr, yuz, on_isleme, dil)
            for s, (tp, fp, fn) in eslestir(tahmin, gercek, metin_olcut=a.metric).items():
                for grup in ((alt_kume, on_isleme, s), ("tümü", on_isleme, s)):
                    sayac[grup][0] += tp; sayac[grup][1] += fp; sayac[grup][2] += fn
        print("işlendi:", p.name, f"({len(gercek)} etiket)")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as fp_:
        wr = csv.writer(fp_)
        wr.writerow(["subset", "preprocess", "class", "TP", "FP", "FN", "precision", "recall", "f1"])
        print()
        for (alt, on, s), (tp, fp, fn) in sorted(sayac.items()):
            if tp + fp + fn == 0:
                continue
            pr, r, f1 = prf(tp, fp, fn)
            wr.writerow([alt, on, s, tp, fp, fn, round(pr, 3), round(r, 3), round(f1, 3)])
            print(f"{alt:9s} {on:9s} {s:5s} TP={tp:2d} FP={fp:2d} FN={fn:2d} P={pr:.2f} R={r:.2f} F1={f1:.2f}")
    print(f"Metin eşleşme ölçütü: {a.metric}")
    print("Sonuç ->", a.out)


if __name__ == "__main__":
    main()
