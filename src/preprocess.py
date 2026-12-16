"""Görüntü ön işleme modülü (Hafta 2).

Her fonksiyon (işlenmiş_görüntü, ölçek) döndürür. Ölçek, tespit kutularını
orijinal görüntü koordinatlarına geri çevirmek için kullanılır.
"""
import cv2


def none(bgr):
    """Ön işleme yok."""
    return bgr, 1.0


def clahe(bgr):
    """Gri seviye + Non-Local Means gürültü azaltma + CLAHE (Hafta 1 pilot sürümü)."""
    gri = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gri = cv2.fastNlMeansDenoising(gri, None, h=10)
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gri), 1.0


def clahe_x2(bgr):
    """Önce 2x büyütme (bikübik), sonra clahe. Küçük/düşük çözünürlüklü metin için."""
    buyuk = cv2.resize(bgr, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    img, _ = clahe(buyuk)
    return img, 2.0


def adaptive(bgr):
    """Gri seviye + gürültü azaltma + adaptif (yerel) eşikleme -> siyah/beyaz görüntü.
    Eşik her piksel için 31x31 komşuluğun Gauss ağırlıklı ortalamasından hesaplanır;
    düzensiz aydınlatma ve düşük kontrastta global eşiklemeden daha dayanıklıdır."""
    gri = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gri = cv2.fastNlMeansDenoising(gri, None, h=10)
    return cv2.adaptiveThreshold(gri, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15), 1.0


def adaptive_x2(bgr):
    """2x büyütme (bikübik) + adaptif eşikleme. Küçük/düşük çözünürlüklü metin için."""
    buyuk = cv2.resize(bgr, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    img, _ = adaptive(buyuk)
    return img, 2.0


YONTEMLER = {"none": none, "clahe": clahe, "clahe_x2": clahe_x2,
             "adaptive": adaptive, "adaptive_x2": adaptive_x2}


def uygula(bgr, ad):
    return YONTEMLER[ad](bgr)
