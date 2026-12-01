"""Envoltura de MediaPipe Hand Landmarker (API Tasks)."""
import os
import urllib.request

import cv2
import numpy as np

from .config import DIR_MODELOS

URL_MODELO = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
              "hand_landmarker/float16/latest/hand_landmarker.task")


def ruta_modelo():
    ruta = os.environ.get("MANOS_MODELO") or os.path.join(DIR_MODELOS, "hand_landmarker.task")
    if not os.path.isfile(ruta):
        os.makedirs(os.path.dirname(ruta), exist_ok=True)
        print(f"Descargando el modelo de MediaPipe en {ruta} ...")
        # nombre temporal propio de cada proceso, por si varios lo descargan a la vez
        tmp = f"{ruta}.{os.getpid()}.descargando"
        try:
            urllib.request.urlretrieve(URL_MODELO, tmp)
            try:
                os.replace(tmp, ruta)
            except OSError:
                if not os.path.isfile(ruta):  # si otro proceso ya lo dejó listo, se usa ese
                    raise
        except Exception as e:
            try:
                if os.path.exists(tmp):
                    os.remove(tmp)
            except OSError:
                pass
            if os.path.isfile(ruta):
                return ruta
            raise RuntimeError(
                f"No se pudo descargar el modelo ({e}). Descárgalo a mano desde\n  {URL_MODELO}\n"
                f"y guárdalo como {ruta}") from e
        finally:
            try:
                if os.path.exists(tmp):
                    os.remove(tmp)
            except OSError:
                pass
    return ruta


class Mano:
    __slots__ = ("pts", "score", "lado")

    def __init__(self, pts, score, lado):
        self.pts = pts      # (21, 2) en píxeles de la imagen que se pasó
        self.score = score
        self.lado = lado    # "Left"/"Right" según MediaPipe

    def caja(self):
        x0, y0 = self.pts.min(0)
        x1, y1 = self.pts.max(0)
        return np.array([x0, y0, x1, y1], dtype=np.float32)


class DetectorMP:
    """modo="video" usa el seguimiento interno de MediaPipe; modo="imagen" corre la detección de palma en cada llamada."""

    def __init__(self, modo="video", num_manos=1, conf=0.5):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        self._mp = mp
        rm = vision.RunningMode.VIDEO if modo == "video" else vision.RunningMode.IMAGE
        opciones = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=ruta_modelo()),
            running_mode=rm,
            num_hands=num_manos,
            min_hand_detection_confidence=conf,
            min_hand_presence_confidence=conf,
            min_tracking_confidence=conf,
        )
        self._det = vision.HandLandmarker.create_from_options(opciones)
        self.modo = modo
        self._ts = -1

    def detectar(self, bgr, ts_ms=None):
        alto, ancho = bgr.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        im = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        if self.modo == "video":
            ts = int(ts_ms) if ts_ms is not None else self._ts + 33
            if ts <= self._ts:
                ts = self._ts + 1
            self._ts = ts
            r = self._det.detect_for_video(im, ts)
        else:
            r = self._det.detect(im)
        manos = []
        for i, lms in enumerate(r.hand_landmarks):
            pts = np.array([[p.x * ancho, p.y * alto] for p in lms], dtype=np.float32)
            cat = r.handedness[i][0] if r.handedness and i < len(r.handedness) else None
            manos.append(Mano(pts, float(cat.score) if cat else 0.5, cat.category_name if cat else "?"))
        return manos

    def cerrar(self):
        try:
            self._det.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.cerrar()
