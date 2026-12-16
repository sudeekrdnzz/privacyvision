# Veri
- `real_labels_duzeltilmis.zip` – 10 gerçek fotoğrafın makesense.ai ile çizilmiş etiketleri (VOC XML; phone / email / face, 23 kutu). Fotoğraflardaki bilgiler uydurmadır.
- Sentetik veri depoda yoktur; `python src/generate_synthetic.py --n 60` komutuyla yeniden üretilir.
- Yapay yüz görselleri `data/faces/` klasörüne konmalıdır (depoya dahil değildir).
