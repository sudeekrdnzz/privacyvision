"""Maskeleme modülü (Hafta 2 başlangıç sürümü): bulanıklaştırma, pikselleştirme, opak kutu."""
import cv2


def _genislet(kutu, w, h, pay=0.1):
    x0, y0, x1, y1 = kutu
    px, py = int((x1 - x0) * pay), int((y1 - y0) * pay)
    return max(0, x0 - px), max(0, y0 - py), min(w, x1 + px), min(h, y1 + py)


def bulaniklastir(bolge):
    # Çekirdek kısa kenarın 2 katı, iki geçiş: zayıf bulanıklık küçük metni okunur bırakıyordu.
    k = max(31, 2 * min(bolge.shape[:2])) | 1
    for _ in range(2):
        bolge = cv2.GaussianBlur(bolge, (k, k), 0)
    return bolge


def piksellestir(bolge):
    h, w = bolge.shape[:2]
    # Sabit 8 px blok büyük yüzleri tanınır bırakıyordu; kısa kenar ~6 bloğa bölünür.
    blok = max(8, min(h, w) // 6)
    kucuk = cv2.resize(bolge, (max(1, w // blok), max(1, h // blok)), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(kucuk, (w, h), interpolation=cv2.INTER_NEAREST)


def opak(bolge):
    bolge = bolge.copy()
    bolge[:] = 0
    return bolge


YONTEMLER = {"blur": bulaniklastir, "pixelate": piksellestir, "opaque": opak}


def maskele(bgr, tespitler, yontem="blur", pay=0.1):
    cikti = bgr.copy()
    h, w = cikti.shape[:2]
    for d in tespitler:
        x0, y0, x1, y1 = _genislet(d["bbox"], w, h, pay)
        if x1 > x0 and y1 > y0:
            cikti[y0:y1, x0:x1] = YONTEMLER[yontem](cikti[y0:y1, x0:x1])
    return cikti
