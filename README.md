# PrivacyVision – Görüntülerde Kişisel Verilerin Otomatik Tespiti ve Gizlenmesi

- **Ders:** YZM209 – Sayısal Görüntü İşleme
- **Öğrenci:** Sude Karadeniz (251478046)
- **Öğretim Üyesi:** Doç. Dr. Muammer TÜRKOĞLU

Ekran görüntüsü ve belge fotoğraflarında **yüz, telefon numarası ve e-posta adreslerini**
tespit edip paylaşım öncesinde gizlemeyi amaçlayan bir prototip.
OCR (Tesseract), yüz tespiti (OpenCV) ve regex tabanlı sınıflandırma birlikte kullanılır.

## Klasör yapısı
- `src/generate_synthetic.py` – Türkçe sentetik test görüntüleri (sohbet ekranı, kartvizit, form) ve otomatik koordinat etiketleri üretir
- `src/pilot.py` – OCR + regex ve yüz tespitini çalıştırır, Precision / Recall / F1 / IoU hesaplar
- `results/summary.csv` – Pilot deney sonuçları
- `results/` – Örnek çıktı görselleri
- `src/privacyvision.py` – Uçtan uca akış: görüntü → tespit → maskeleme
- `src/week2.py` – Hafta 2 deneyleri (Haar–YuNet, ön işleme × regex, sızıntı testi)
- `models/` – YuNet yüz tespit modeli (OpenCV Zoo)

## Kurulum
1. Python 3.13
2. Tesseract OCR 5.x (Türkçe dil paketiyle)
3. Paketler:

```bash
python -m pip install -r requirements.txt
```

## Kullanım

```bash
python src/generate_synthetic.py --n 60
python src/pilot.py --limit 30
python src/week2.py --limit 30
python src/privacyvision.py --input data/real --out results/real
```

Yapay üretilmiş yüz görselleri `data/faces/` klasörüne konmalıdır (depoya dahil değildir).
Sentetik veri sabit seed ile üretildiği için aynı komutla yeniden oluşturulabilir.

## İlerleme
- [x] Hafta 1: Veri kaynaklarının incelenmesi, sentetik veri üretimi, pilot deneme
- [x] Hafta 2: Ön işleme, OCR ve yüz tespit modülleri (YuNet karşılaştırması)
- [ ] Hafta 3: Sınıflandırma ve maskeleme modülleri, değerlendirme
- [ ] Hafta 4: Streamlit arayüzü ve final raporu
