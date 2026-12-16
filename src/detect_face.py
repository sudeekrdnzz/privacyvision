"""Yüz tespiti: OpenCV Haar (klasik) ve YuNet (derin öğrenme, CNN) (Hafta 2).

YuNet modeli: models/face_detection_yunet_2023mar.onnx
"""
from pathlib import Path

import cv2

YUNET_YOL = Path(__file__).resolve().parent.parent / "models" / "face_detection_yunet_2023mar.onnx"


class Haar:
    def __init__(self, olcek=1.0):
        self.olcek = olcek
        self.model = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        if self.model.empty():
            raise RuntimeError("Haar modeli bulunamadı (opencv-python 4.x kurulu olmalı).")

    def __call__(self, bgr):
        img = cv2.resize(bgr, None, fx=self.olcek, fy=self.olcek) if self.olcek != 1 else bgr
        gri = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        kutular = self.model.detectMultiScale(gri, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        s = self.olcek
        return [{"class": "face", "bbox": [int(x / s), int(y / s), int((x + w) / s), int((y + h) / s)]}
                for x, y, w, h in kutular]


class YuNet:
    def __init__(self, olcek=1.0, esik=0.6):
        if not YUNET_YOL.exists():
            raise FileNotFoundError(f"YuNet modeli yok: {YUNET_YOL}")
        self.olcek = olcek
        self.model = cv2.FaceDetectorYN.create(str(YUNET_YOL), "", (320, 320), esik, 0.3, 5000)

    def __call__(self, bgr):
        img = cv2.resize(bgr, None, fx=self.olcek, fy=self.olcek) if self.olcek != 1 else bgr
        h, w = img.shape[:2]
        self.model.setInputSize((w, h))
        _, yuzler = self.model.detect(img)
        s = self.olcek
        sonuc = []
        for f in (yuzler if yuzler is not None else []):
            x, y, bw, bh = f[:4]
            sonuc.append({"class": "face", "score": float(f[-1]),
                          "bbox": [int(max(0, x) / s), int(max(0, y) / s), int((x + bw) / s), int((y + bh) / s)]})
        return sonuc


def olustur(ad):
    return {"haar": lambda: Haar(1.0), "haar_x2": lambda: Haar(2.0),
            "yunet": lambda: YuNet(1.0), "yunet_x2": lambda: YuNet(2.0)}[ad]()
