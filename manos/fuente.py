"""Lectura de cuadros desde un video o desde una carpeta de imágenes (por ejemplo una cámara de DexYCB)."""
import glob
import os
import re

import cv2

EXT_IMG = (".jpg", ".jpeg", ".png", ".bmp")


def _orden_natural(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", os.path.basename(s))]


def listar_imagenes(carpeta):
    # DexYCB guarda color_XXXXXX.jpg junto con profundidad y etiquetas: usamos solo las de color.
    color = glob.glob(os.path.join(carpeta, "color_*.jpg"))
    if color:
        return sorted(color, key=_orden_natural)
    archivos = [p for p in glob.glob(os.path.join(carpeta, "*"))
                if p.lower().endswith(EXT_IMG) and "depth" not in os.path.basename(p).lower()]
    return sorted(archivos, key=_orden_natural)


class Fuente:
    """Itera (indice, imagen BGR). Funciona igual para video y para carpeta de imágenes."""

    def __init__(self, ruta, fps_carpeta=30.0):
        self.ruta = ruta
        self.es_carpeta = os.path.isdir(ruta)
        if self.es_carpeta:
            self.archivos = listar_imagenes(ruta)
            if not self.archivos:
                raise FileNotFoundError(f"No hay imágenes en {ruta}")
            self.fps = fps_carpeta
            self.n = len(self.archivos)
            im = cv2.imread(self.archivos[0])
            self.alto, self.ancho = im.shape[:2]
        else:
            if not os.path.isfile(ruta):
                raise FileNotFoundError(ruta)
            cap = cv2.VideoCapture(ruta)
            if not cap.isOpened():
                raise IOError(f"No se pudo abrir el video {ruta}")
            self.fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            if self.fps < 1 or self.fps > 240:
                self.fps = 30.0
            self.n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            ok, im = cap.read()
            cap.release()
            if not ok:
                raise IOError(f"El video {ruta} no tiene cuadros legibles")
            self.alto, self.ancho = im.shape[:2]

    def __iter__(self):
        if self.es_carpeta:
            for i, p in enumerate(self.archivos):
                im = cv2.imread(p)
                if im is None:
                    continue
                yield i, im
        else:
            cap = cv2.VideoCapture(self.ruta)
            i = 0
            while True:
                ok, im = cap.read()
                if not ok:
                    break
                yield i, im
                i += 1
            cap.release()
