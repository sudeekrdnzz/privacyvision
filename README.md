# privacyvision
YZM209 Sayısal Görüntü İşleme – Görüntülerde kişisel veri tespiti ve gizlenmesi
# PrivacyVision – Görüntülerde Kişisel Verilerin Otomatik Tespiti ve Gizlenmesi

**Ders:** YZM209 – Sayısal Görüntü İşleme
**Öğrenci:** Sude Karadeniz (251478046)
**Öğretim Üyesi:** Doç. Dr. Muammer TÜRKOĞLU

Ekran görüntüsü ve belge fotoğraflarında **yüz, telefon numarası ve e-posta adreslerini**
tespit edip paylaşım öncesinde gizlemeyi amaçlayan bir prototip.
OCR (Tesseract), yüz tespiti (OpenCV) ve regex tabanlı sınıflandırma birlikte kullanılır.

## Klasör yapısı
- `src/generate_synthetic.py` – Türkçe sentetik test görüntüleri (sohbet ekranı, kartvizit, form) ve otomatik koordinat etiketleri üretir
- `src/pilot.py` – OCR + regex ve yüz tespitini çalıştırır, Precision / Recall / F1 / IoU hesaplar
- `results/pilot/summary.csv` – Pilot deney sonuçları
- `results/pilot/` – Örnek çıktı görselleri

## Kurulum
1. Python 3.13
2. Tesseract OCR 5.x (Türkçe dil paketiyle)
3. Paketler:
   python -m pip install -r requirements.txt

## Kullanım
   python src/generate_synthetic.py --n 60
   python src/pilot.py --limit 30

Yapay üretilmiş yüz görselleri `data/faces/` klasörüne konmalıdır (depoya dahil değildir).
Sentetik veri sabit seed ile üretildiği için aynı komutla yeniden oluşturulabilir.

## İlerleme
- [x] Hafta 1: Veri kaynaklarının incelenmesi, sentetik veri üretimi, pilot deneme
- [ ] Hafta 2: Ön işleme, OCR ve yüz tespit modülleri (YuNet karşılaştırması)
- [ ] Hafta 3: Sınıflandırma ve maskeleme modülleri, değerlendirme
- [ ] Hafta 4: Streamlit arayüzü ve final raporu
