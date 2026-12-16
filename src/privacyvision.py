"""
PrivacyVision uçtan uca akış: görüntü -> tespit -> maskeleme

Gerçek fotoğraflarda (etiketsiz) nitel deneme için:
    python src/privacyvision.py --input data/real --out results/real --method blur
Her görüntü için <ad>_masked.png, <ad>_boxes.png ve tespitlerin JSON listesi üretilir.
"""
import argparse
import json
from pathlib import Path

import cv2
import pytesseract

import detect_face
import detect_text
import masking
import preprocess

RENK = {"phone": (0, 0, 255), "email": (255, 0, 0), "face": (0, 200, 0)}


def isle(bgr, yuz_dedektoru, on_isleme="clahe", dil="tur+eng"):
    img, olcek = preprocess.uygula(bgr, on_isleme)
    tespit = detect_text.pii_bul(detect_text.ocr_satirlari(img, dil, olcek), "robust")
    if yuz_dedektoru is not None:
        tespit += yuz_dedektoru(bgr)
    return tespit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="görüntü dosyası veya klasör")
    ap.add_argument("--out", default="results/real")
    ap.add_argument("--method", default="blur", choices=list(masking.YONTEMLER))
    ap.add_argument("--face", default="yunet", choices=["haar", "yunet", "yunet_x2", "none"])
    ap.add_argument("--pre", default="clahe", choices=list(preprocess.YONTEMLER))
    ap.add_argument("--max-side", type=int, default=1600, help="büyük telefon fotoğraflarını bu boyuta küçült")
    a = ap.parse_args()

    girdi, out = Path(a.input), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dosyalar = [girdi] if girdi.is_file() else sorted(p for p in girdi.iterdir()
                                                       if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    dil = "tur+eng" if "tur" in pytesseract.get_languages(config="") else "eng"
    yuz = None if a.face == "none" else detect_face.olustur(a.face)

    for p in dosyalar:
        bgr = cv2.imread(str(p))
        if bgr is None:
            print("Okunamadı:", p); continue
        h, w = bgr.shape[:2]
        if max(h, w) > a.max_side:
            k = a.max_side / max(h, w)
            bgr = cv2.resize(bgr, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)
        tespit = isle(bgr, yuz, a.pre, dil)
        cv2.imwrite(str(out / f"{p.stem}_masked.png"), masking.maskele(bgr, tespit, a.method))
        kutulu = bgr.copy()
        for d in tespit:
            x0, y0, x1, y1 = d["bbox"]
            cv2.rectangle(kutulu, (x0, y0), (x1, y1), RENK[d["class"]], 3)
        cv2.imwrite(str(out / f"{p.stem}_boxes.png"), kutulu)
        (out / f"{p.stem}.json").write_text(json.dumps(tespit, ensure_ascii=False, indent=2), encoding="utf-8")
        ozet = {c: sum(d["class"] == c for d in tespit) for c in RENK}
        print(f"{p.name}: {ozet}")
    print("Çıktılar ->", out)


if __name__ == "__main__":
    main()
