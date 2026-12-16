"""
Hafta 2 deneyleri
  1) Yüz: Haar vs YuNet (1x ve 2x ölçek), 6 koşul, şablon bazında kırılım
  2) Metin: ön işleme (none / clahe / clahe_x2) x regex (basic / robust)
  3) Maskeleme örnekleri (blur / pixelate / opaque)
  4) Sızıntı testi: maskelenmiş görüntüde telefon/e-posta hâlâ okunabiliyor mu?

Kullanım:
    python src/week2.py --limit 30
    python src/week2.py --limit 30 --skip-text     (sadece yüz, hızlı)
    python src/week2.py --limit 30 --skip-face --skip-mask --pre adaptive adaptive_x2
Çıktılar: results/week2/face_compare.csv, text_compare.csv, leakage.csv, vis/, masked/
"""
import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import pytesseract

import detect_face
import detect_text
import masking
import preprocess
from metrics import eslestir, prf

KOSULLAR = ["clean", "noise", "blur", "low_contrast", "jpeg_q15", "downscale"]


def yukle(veri, limit):
    """Şablon başına eşit sayıda görüntü (limit=30 -> 10 card, 10 chat, 10 form).
    Not: Hafta 1'de alfabetik ilk 30 alındığı için form şablonu hiç değerlendirilmemişti."""
    sablonlar = ("card", "chat", "form")
    etiketler = []
    for sablon in sablonlar:
        for ep in sorted((veri / "labels").glob(f"{sablon}_*.json"))[: limit // len(sablonlar)]:
            etiketler.append(json.loads(ep.read_text(encoding="utf-8")))
    return etiketler


def ciz(bgr, tespitler, renk):
    for d in tespitler:
        x0, y0, x1, y1 = d["bbox"]
        cv2.rectangle(bgr, (x0, y0), (x1, y1), renk, 2)
    return bgr


def yuz_deneyi(veri, etiketler, kosullar, out):
    dedektorler = {}
    for ad in ("haar", "haar_x2", "yunet", "yunet_x2"):
        try:
            dedektorler[ad] = detect_face.olustur(ad)
        except (FileNotFoundError, RuntimeError) as e:
            print(f"UYARI: {ad} atlandı -> {e}")

    satirlar = []
    print("\n=== YÜZ TESPİTİ ===")
    for ad, dedektor in dedektorler.items():
        for kosul in kosullar:
            sayac = defaultdict(lambda: [0, 0, 0])
            sure = 0.0
            for e in etiketler:
                bgr = cv2.imread(str(veri / kosul / e["image"]))
                t0 = time.perf_counter()
                tahmin = dedektor(bgr)
                sure += time.perf_counter() - t0
                v = eslestir(tahmin, e["objects"], siniflar=("face",))["face"]
                for anahtar in ("all", e["template"]):
                    for i in range(3):
                        sayac[anahtar][i] += v[i]
            ms = 1000 * sure / len(etiketler)
            for sablon, (tp, fp, fn) in sayac.items():
                p, r, f1 = prf(tp, fp, fn)
                satirlar.append([ad, kosul, sablon, tp, fp, fn, round(p, 3), round(r, 3), round(f1, 3), round(ms, 1)])
            tp, fp, fn = sayac["all"]
            p, r, f1 = prf(tp, fp, fn)
            print(f"{ad:9s} {kosul:13s} TP={tp:3d} FP={fp:3d} FN={fn:3d} P={p:.2f} R={r:.2f} F1={f1:.2f}  {ms:6.1f} ms/görüntü")

    with open(out / "face_compare.csv", "w", newline="", encoding="utf-8") as fp_:
        w = csv.writer(fp_)
        w.writerow(["detector", "condition", "template", "TP", "FP", "FN", "precision", "recall", "f1", "ms_per_image"])
        w.writerows(satirlar)

    # şablon kırılımı (temiz görüntü)
    print("\nTemiz görüntüde şablon bazında Recall:")
    for s in satirlar:
        if s[1] == "clean" and s[2] != "all":
            print(f"  {s[0]:9s} {s[2]:5s} R={s[7]:.2f} (TP={s[3]}, FN={s[5]})")

    # karşılaştırma görselleri: Haar kırmızı, YuNet yeşil
    if "haar" in dedektorler and "yunet" in dedektorler:
        for e in [x for x in etiketler if x["template"] == "chat"][:2] + [x for x in etiketler if x["template"] == "card"][:1]:
            bgr = cv2.imread(str(veri / "clean" / e["image"]))
            ciz(bgr, dedektorler["haar"](bgr), (0, 0, 255))
            ciz(bgr, dedektorler["yunet"](bgr), (0, 200, 0))
            cv2.imwrite(str(out / "vis" / f"face_haar_kirmizi_yunet_yesil_{e['image']}"), bgr)
    return dedektorler


def metin_deneyi(veri, etiketler, kosullar, out, dil, on_islemeler):
    satirlar = []
    dosya_adi = "text_compare.csv" if on_islemeler == ["none", "clahe", "clahe_x2"] \
        else "text_compare_" + "_".join(on_islemeler) + ".csv"
    print("\n=== METİN (TELEFON / E-POSTA) ===")
    for kosul in kosullar:
        for on_isleme in on_islemeler:
            sayac = {m: defaultdict(lambda: [0, 0, 0]) for m in ("basic", "robust")}
            for e in etiketler:
                bgr = cv2.imread(str(veri / kosul / e["image"]))
                img, olcek = preprocess.uygula(bgr, on_isleme)
                ocr = detect_text.ocr_satirlari(img, dil, olcek)
                for mod in ("basic", "robust"):
                    v = eslestir(detect_text.pii_bul(ocr, mod), e["objects"], siniflar=("phone", "email"))
                    for s, (tp, fp, fn) in v.items():
                        sayac[mod][s][0] += tp; sayac[mod][s][1] += fp; sayac[mod][s][2] += fn
            for mod in ("basic", "robust"):
                for s in ("phone", "email"):
                    tp, fp, fn = sayac[mod][s]
                    p, r, f1 = prf(tp, fp, fn)
                    satirlar.append([kosul, on_isleme, mod, s, tp, fp, fn, round(p, 3), round(r, 3), round(f1, 3)])
                    print(f"{kosul:13s} {on_isleme:9s} {mod:6s} {s:5s} TP={tp:3d} FP={fp:3d} FN={fn:3d} "
                          f"P={p:.2f} R={r:.2f} F1={f1:.2f}")
    with open(out / dosya_adi, "w", newline="", encoding="utf-8") as fp_:
        w = csv.writer(fp_)
        w.writerow(["condition", "preprocess", "regex", "class", "TP", "FP", "FN", "precision", "recall", "f1"])
        w.writerows(satirlar)


def maskeleme_ornekleri(veri, etiketler, out, dil, yuz):
    print("\n=== MASKELEME ÖRNEKLERİ ===")
    secim = []
    for sablon in ("chat", "card", "form"):
        secim += [e for e in etiketler if e["template"] == sablon][:1]
    for e in secim:
        bgr = cv2.imread(str(veri / "clean" / e["image"]))
        img, olcek = preprocess.uygula(bgr, "clahe")
        tespit = detect_text.pii_bul(detect_text.ocr_satirlari(img, dil, olcek), "robust")
        if yuz is not None:
            tespit += yuz(bgr)
        for yontem in masking.YONTEMLER:
            cv2.imwrite(str(out / "masked" / f"{Path(e['image']).stem}_{yontem}.png"),
                        masking.maskele(bgr, tespit, yontem))
        print(f"  {e['image']}: {len(tespit)} alan maskelendi")


def sizinti_testi(veri, etiketler, out, dil):
    """Maskelenmiş görüntüye OCR tekrar uygulanır; etiketli telefon/e-postalardan hâlâ
    okunabilen var mı? (LeakageBench'teki 'kaçan alan' fikri)"""
    print("\n=== SIZINTI TESTİ (maskeleme sonrası yeniden OCR, temiz görüntüler) ===")
    toplam = sum(1 for e in etiketler for o in e["objects"] if o["class"] in ("phone", "email"))
    satirlar = []
    onbellek = {}
    for yontem in masking.YONTEMLER:
        sizan = 0
        for e in etiketler:
            bgr = cv2.imread(str(veri / "clean" / e["image"]))
            if e["image"] not in onbellek:
                img, olcek = preprocess.uygula(bgr, "clahe")
                onbellek[e["image"]] = detect_text.pii_bul(detect_text.ocr_satirlari(img, dil, olcek), "robust")
            maskeli = masking.maskele(bgr, onbellek[e["image"]], yontem)
            tekrar = detect_text.pii_bul(detect_text.ocr_satirlari(maskeli, dil), "robust")
            v = eslestir(tekrar, e["objects"], siniflar=("phone", "email"))
            sizan += sum(v[s][0] for s in ("phone", "email"))
        oran = sizan / toplam if toplam else 0.0
        satirlar.append([yontem, toplam, sizan, round(oran, 3)])
        print(f"  {yontem:9s} okunabilir kalan alan: {sizan}/{toplam} (sızıntı oranı {oran:.2%})")
    with open(out / "leakage.csv", "w", newline="", encoding="utf-8") as fp_:
        w = csv.writer(fp_)
        w.writerow(["method", "total_text_pii", "still_readable", "leak_rate"])
        w.writerows(satirlar)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synthetic")
    ap.add_argument("--limit", type=int, default=30)
    ap.add_argument("--conds", nargs="+", default=KOSULLAR)
    ap.add_argument("--out", default="results/week2")
    ap.add_argument("--skip-text", action="store_true")
    ap.add_argument("--skip-face", action="store_true")
    ap.add_argument("--skip-mask", action="store_true", help="maskeleme örnekleri ve sızıntı testini atla")
    ap.add_argument("--pre", nargs="+", default=["none", "clahe", "clahe_x2"],
                    help="denenecek ön işlemeler: " + ", ".join(preprocess.YONTEMLER))
    a = ap.parse_args()

    veri, out = Path(a.data), Path(a.out)
    for alt in ("vis", "masked"):
        (out / alt).mkdir(parents=True, exist_ok=True)
    etiketler = yukle(veri, a.limit)
    dil = "tur+eng" if "tur" in pytesseract.get_languages(config="") else "eng"
    print(f"{len(etiketler)} görüntü, koşullar: {a.conds}, OCR dili: {dil}")

    dedektorler = {} if a.skip_face else yuz_deneyi(veri, etiketler, a.conds, out)
    if not a.skip_text:
        metin_deneyi(veri, etiketler, a.conds, out, dil, a.pre)
    yuz = dedektorler.get("yunet") or dedektorler.get("haar")
    if not a.skip_mask:
        maskeleme_ornekleri(veri, etiketler, out, dil, yuz)
        sizinti_testi(veri, etiketler, out, dil)
    print(f"\nBitti -> {out}")


if __name__ == "__main__":
    main()
