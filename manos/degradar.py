"""Degradaciones sintéticas para medir robustez con la verdad de DexYCB (poca luz, desenfoque por movimiento,
ruido). Las mismas condiciones que el enunciado pide en los videos propios, pero con puntos anotados."""
import cv2
import numpy as np


class Degradar:
    def __init__(self, tipo, semilla=0):
        self.tipo = tipo
        self.rng = np.random.default_rng(semilla)
        ang = self.rng.uniform(0, 180)
        largo = 15
        k = np.zeros((largo, largo), np.float32)
        k[largo // 2, :] = 1.0
        M = cv2.getRotationMatrix2D((largo / 2 - 0.5, largo / 2 - 0.5), ang, 1.0)
        k = cv2.warpAffine(k, M, (largo, largo))
        self.kernel = k / k.sum()

    def __call__(self, bgr):
        if self.tipo == "oscuro":
            x = bgr.astype(np.float32) / 255.0
            x = 0.35 * x ** 1.8
            x = x + self.rng.normal(0, 0.012, x.shape).astype(np.float32)
            return np.clip(x * 255.0, 0, 255).astype(np.uint8)
        if self.tipo == "desenfoque":
            return cv2.filter2D(bgr, -1, self.kernel)
        if self.tipo == "ruido":
            n = self.rng.normal(0, 12, bgr.shape)
            return np.clip(bgr.astype(np.float32) + n, 0, 255).astype(np.uint8)
        return bgr
