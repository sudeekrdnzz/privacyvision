"""
PrivacyVision - Türkçe sentetik test görüntüsü üretici (Hafta 1)

Üç şablon üretir: sohbet ekran görüntüsü, kartvizit, başvuru formu.
Telefon / e-posta / yüz alanlarının koordinatları çizim sırasında otomatik
kaydedilir, bu yüzden elle etiketleme gerekmez.

Kullanım:
    python src/generate_synthetic.py --n 60 --faces data/faces --out data/synthetic

--faces klasörüne YAPAY ÜRETİLMİŞ yüz görselleri (jpg/png) koyarsan şablonlara
yüz eklenir. Klasör boşsa / yoksa yüz eklenmez.
"""
import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------- sahte veri
ADLAR = ["Ayşe", "Mehmet", "Zeynep", "Mustafa", "Elif", "Emre", "Büşra", "Can",
         "Şeyma", "Oğuz", "İrem", "Çağrı", "Gökçe", "Burak", "Merve", "Hakan",
         "Özge", "Ümit", "Selin", "Kerem"]
SOYADLAR = ["Yılmaz", "Kaya", "Demir", "Şahin", "Çelik", "Yıldız", "Aydın",
            "Öztürk", "Arslan", "Doğan", "Koç", "Kurt", "Özdemir", "Güneş"]
DOMAINLER = ["gmail.com", "hotmail.com", "outlook.com", "yahoo.com",
             "ogr.samsun.edu.tr", "firma.com.tr", "mail.com"]
OPERATOR = ["530", "532", "533", "535", "536", "541", "542", "544", "505", "506", "552", "555"]
MESAJLAR = ["Merhaba, yarın görüşelim mi?", "Toplantı saat 14:00'te.",
            "Dosyayı gönderdim, kontrol eder misin?", "Tamamdır, teşekkürler!",
            "Ders notlarını paylaşır mısın?", "Akşam müsait misin?",
            "Kargo bugün geldi.", "Proje teslimi cuma günü."]
TR_ASCII = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")


def isim():
    return random.choice(ADLAR), random.choice(SOYADLAR)


def telefon():
    o = random.choice(OPERATOR)
    a, b, c = random.randint(100, 999), random.randint(10, 99), random.randint(10, 99)
    return random.choice([
        f"0{o} {a} {b} {c}",
        f"+90 {o} {a} {b} {c}",
        f"0{o}{a}{b}{c}",
        f"({o}) {a} {b}{c}",
        f"+90{o}{a}{b}{c}",
        f"0{o}-{a}-{b}-{c}",
    ])


def eposta(ad, soyad):
    ad, soyad = ad.translate(TR_ASCII).lower(), soyad.translate(TR_ASCII).lower()  # önce ASCII: "İ".lower() birleşik nokta üretir
    kullanici = random.choice([f"{ad}.{soyad}", f"{ad}{soyad}{random.randint(1, 99)}",
                               f"{ad[0]}{soyad}", f"{ad}_{soyad}"])
    return f"{kullanici}@{random.choice(DOMAINLER)}"


# ---------------------------------------------------------------- yardımcılar
FONT_ADAYLARI = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/segoeui.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf",
]


def font(boyut):
    for yol in FONT_ADAYLARI:
        if Path(yol).exists():
            return ImageFont.truetype(yol, boyut)
    raise FileNotFoundError("Türkçe karakter destekleyen bir .ttf bulunamadı; FONT_ADAYLARI listesine ekle.")


class Tuval:
    """PIL çizimi + etiket toplama."""

    def __init__(self, w, h, renk=(255, 255, 255)):
        self.img = Image.new("RGB", (w, h), renk)
        self.d = ImageDraw.Draw(self.img)
        self.etiketler = []

    def yaz(self, xy, parcalar, f, renk=(20, 20, 20)):
        """parcalar: [(metin, sinif_or_None), ...] — aynı satırda art arda çizilir.
        Sınıfı olan parçanın kutusu etikete eklenir."""
        x, y = xy
        for metin, sinif in parcalar:
            if sinif:
                x0, y0, x1, y1 = self.d.textbbox((x, y), metin, font=f)
                self.etiketler.append({"class": sinif, "text": metin,
                                       "bbox": [int(x0), int(y0), int(x1), int(y1)]})
            self.d.text((x, y), metin, font=f, fill=renk)
            x += self.d.textlength(metin, font=f)
        return x

    def yuz(self, yuz_img, kutu):
        x0, y0, x1, y1 = kutu
        self.img.paste(yuz_img.resize((x1 - x0, y1 - y0)), (x0, y0))
        self.etiketler.append({"class": "face", "bbox": [x0, y0, x1, y1]})


def yuz_sec(yuzler):
    return Image.open(random.choice(yuzler)).convert("RGB") if yuzler else None


# ---------------------------------------------------------------- şablonlar
def sablon_sohbet(yuzler):
    t = Tuval(720, 1280, (236, 229, 221))
    ad, soyad = isim()
    t.d.rectangle([0, 0, 720, 110], fill=(7, 94, 84))
    if (y := yuz_sec(yuzler)) and random.random() < 0.8:
        t.yuz(y, (20, 20, 90, 90))
    t.yaz((110, 38), [(f"{ad} {soyad}", None)], font(30), (255, 255, 255))

    f = font(random.choice([24, 26, 28]))
    yk = 140
    while yk < 1150:
        sag = random.random() < 0.5
        tur = random.random()
        if tur < 0.3:
            parcalar = [(random.choice(["Numaram: ", "Beni ara: ", "Tel: ", ""]), None), (telefon(), "phone")]
        elif tur < 0.5:
            a, s = isim()
            parcalar = [(random.choice(["Mail: ", "E-posta: ", "Şuraya at: ", ""]), None), (eposta(a, s), "email")]
        else:
            parcalar = [(random.choice(MESAJLAR), None)]
        metin = "".join(p for p, _ in parcalar)
        gen = t.d.textlength(metin, font=f) + 40
        x0 = 720 - gen - 20 if sag else 20
        t.d.rounded_rectangle([x0, yk, x0 + gen, yk + 60], 14,
                              fill=(220, 248, 198) if sag else (255, 255, 255))
        t.yaz((x0 + 20, yk + 15), parcalar, f)
        yk += random.randint(85, 120)
    return t


def sablon_kartvizit(yuzler):
    t = Tuval(1050, 600, random.choice([(255, 255, 255), (245, 245, 240), (230, 240, 250)]))
    ad, soyad = isim()
    x = 60
    if (y := yuz_sec(yuzler)):
        t.yuz(y, (60, 150, 330, 450))
        x = 380
    t.yaz((x, 120), [(f"{ad} {soyad}", None)], font(48))
    t.yaz((x, 190), [(random.choice(["Yazılım Mühendisi", "Satış Müdürü", "Avukat", "Mimar"]), None)], font(28), (90, 90, 90))
    t.yaz((x, 290), [("Tel: ", None), (telefon(), "phone")], font(30))
    if random.random() < 0.5:
        t.yaz((x, 340), [("Cep: ", None), (telefon(), "phone")], font(30))
    t.yaz((x, 400), [("E-posta: ", None), (eposta(ad, soyad), "email")], font(30))
    return t


def sablon_form(yuzler):
    t = Tuval(1240, 1754)
    ad, soyad = isim()
    t.yaz((80, 80), [("BAŞVURU FORMU", None)], font(48))
    if (y := yuz_sec(yuzler)):
        t.d.rectangle([949, 79, 1131, 321], outline=(0, 0, 0), width=2)
        t.yuz(y, (950, 80, 1130, 320))
    f = font(30)
    alanlar = [("Ad Soyad: ", f"{ad} {soyad}", None),
               ("Bölüm: ", "Yazılım Mühendisliği", None),
               ("Cep Telefonu: ", telefon(), "phone"),
               ("Ev Telefonu: ", telefon(), "phone"),
               ("E-posta: ", eposta(ad, soyad), "email"),
               ("Adres: ", "Atakum / Samsun", None)]
    yk = 380
    for etiket, deger, sinif in alanlar:
        t.yaz((80, yk), [(etiket, None), (deger, sinif)], f)
        t.d.line([80, yk + 45, 1160, yk + 45], fill=(180, 180, 180), width=1)
        yk += 90
    for _ in range(6):
        t.yaz((80, yk), [(" ".join(random.choices(MESAJLAR, k=2)), None)], font(24), (60, 60, 60))
        yk += 50
    return t


SABLONLAR = {"chat": sablon_sohbet, "card": sablon_kartvizit, "form": sablon_form}


# ---------------------------------------------------------------- bozulmalar
def bozulmalar(bgr):
    """Farklı görüntü koşulları. Geometriyi değiştirmeyenler etiketleri korur."""
    h, w = bgr.shape[:2]
    cikti = {}
    ok, enc = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 15])
    cikti["jpeg_q15"] = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    gurultu = np.random.normal(0, 18, bgr.shape)
    cikti["noise"] = np.clip(bgr.astype(np.float32) + gurultu, 0, 255).astype(np.uint8)
    cikti["blur"] = cv2.GaussianBlur(bgr, (5, 5), 1.5)
    cikti["low_contrast"] = cv2.convertScaleAbs(bgr, alpha=0.45, beta=90)
    cikti["downscale"] = cv2.resize(cv2.resize(bgr, (w // 2, h // 2)), (w, h))
    return cikti


# ---------------------------------------------------------------- ana akış
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60, help="toplam temiz görüntü sayısı")
    ap.add_argument("--faces", default="data/faces")
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    random.seed(a.seed)
    np.random.seed(a.seed)

    yuzler = [p for p in Path(a.faces).glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}] \
        if Path(a.faces).exists() else []
    out = Path(a.out)
    (out / "clean").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)

    sayac = {"phone": 0, "email": 0, "face": 0}
    adlar = list(SABLONLAR)
    for i in range(a.n):
        tur = adlar[i % len(adlar)]
        t = SABLONLAR[tur](yuzler)
        ad = f"{tur}_{i:03d}"
        t.img.save(out / "clean" / f"{ad}.png")
        bgr = cv2.cvtColor(np.array(t.img), cv2.COLOR_RGB2BGR)
        for kosul, img in bozulmalar(bgr).items():
            (out / kosul).mkdir(exist_ok=True)
            cv2.imwrite(str(out / kosul / f"{ad}.png"), img)
        with open(out / "labels" / f"{ad}.json", "w", encoding="utf-8") as fp:
            json.dump({"image": f"{ad}.png", "template": tur,
                       "width": t.img.width, "height": t.img.height,
                       "objects": t.etiketler}, fp, ensure_ascii=False, indent=2)
        for e in t.etiketler:
            sayac[e["class"]] += 1

    print(f"{a.n} temiz görüntü + {a.n * 5} bozulmuş kopya üretildi -> {out}")
    print("Sınıf başına nesne sayısı:", sayac)
    if not yuzler:
        print("Not: yüz klasörü boş, görüntülere yüz eklenmedi.")


if __name__ == "__main__":
    main()
