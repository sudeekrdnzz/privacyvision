"""OCR + regex ile telefon / e-posta tespiti (Hafta 2).

basic  : Hafta 1 pilot desenleri
robust : OCR hatalarına dayanıklı desenler
  - e-posta: yerel kısımda tek boşluk ('_' karakterinin boşluk okunması),
             '@' yerine okunan & © ®, '@' ve '.' etrafında boşluk
  - telefon: O/o -> 0, l/I/| -> 1 düzeltmesi; '.' ayırıcısı
"""
import re
from collections import defaultdict

import pytesseract

DESEN = {
    "basic": {
        "email": re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"),
        "phone": re.compile(r"(?:\+90[\s-]?|0)?\(?5\d{2}\)?[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}"),
    },
    "robust": {
        "email": re.compile(r"[\w.+-]+(?: [\w.+-]+)? ?[@&©®] ?[\w-]+(?: ?\. ?[\w-]+)+"),
        "phone": re.compile(r"(?:\+ ?90[\s.-]?|0)?\(?5\d{2}\)?[\s.-]?\d{3}[\s.-]?\d{2}[\s.-]?\d{2}"),
    },
}
# karakter sayısını koruyan düzeltme (konumlar değişmez)
RAKAM_DUZELT = str.maketrans({"O": "0", "o": "0", "l": "1", "I": "1", "|": "1"})


def ocr_satirlari(img, dil="tur+eng", olcek=1.0):
    """Tesseract kelime kutularını satır satır döndürür; kutular orijinal ölçektedir."""
    veri = pytesseract.image_to_data(img, lang=dil, output_type=pytesseract.Output.DICT)
    satirlar = defaultdict(list)
    for i, metin in enumerate(veri["text"]):
        if metin.strip() and float(veri["conf"][i]) > 0:
            anahtar = (veri["block_num"][i], veri["par_num"][i], veri["line_num"][i])
            x, y, w, h = (int(v / olcek) for v in (veri["left"][i], veri["top"][i], veri["width"][i], veri["height"][i]))
            satirlar[anahtar].append((metin, (x, y, x + w, y + h)))
    return list(satirlar.values())


def pii_bul(satirlar, mod="robust"):
    desen = DESEN[mod]
    tespitler = []
    for kelimeler in satirlar:
        metin, araliklar = "", []
        for k, kutu in kelimeler:
            bas = len(metin)
            metin += k + " "
            araliklar.append((bas, bas + len(k), kutu))

        def kutu_birlestir(bas, son):
            ks = [kt for b, s, kt in araliklar if b < son and s > bas]
            return [min(k[0] for k in ks), min(k[1] for k in ks), max(k[2] for k in ks), max(k[3] for k in ks)] if ks else None

        eposta_araliklari = []
        for m in desen["email"].finditer(metin):
            if (kutu := kutu_birlestir(m.start(), m.end())):
                tespitler.append({"class": "email", "text": m.group().strip(), "bbox": kutu})
                eposta_araliklari.append((m.start(), m.end()))

        tel_metin = metin.translate(RAKAM_DUZELT) if mod == "robust" else metin
        for m in desen["phone"].finditer(tel_metin):
            if any(m.start() < s and m.end() > b for b, s in eposta_araliklari):
                continue  # e-posta içindeki rakamlar telefon sayılmaz
            if (kutu := kutu_birlestir(m.start(), m.end())):
                tespitler.append({"class": "phone", "text": metin[m.start():m.end()].strip(), "bbox": kutu})
    return tespitler
