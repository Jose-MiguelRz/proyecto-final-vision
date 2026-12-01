"""Segmentación de piel por color (YCrCb) con modelo que se adapta a cada video, y limpieza con morfología."""
import cv2
import numpy as np

# Rango clásico de piel en Cr/Cb (Chai y Ngan). Sirve mientras no hay muestras de la mano del video.
CR_MIN, CR_MAX = 133, 173
CB_MIN, CB_MAX = 77, 127

_K_ABRIR = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_K_CERRAR = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))


def mascara_casco(pts, forma, dilatar=0):
    m = np.zeros(forma[:2], np.uint8)
    if pts is None or not np.isfinite(pts).all():
        return m
    casco = cv2.convexHull(pts.astype(np.int32))
    cv2.fillConvexPoly(m, casco, 255)
    if dilatar > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilatar + 1, 2 * dilatar + 1))
        m = cv2.dilate(m, k)
    return m


class ModeloPiel:
    """Gaussiana en (Cr, Cb) aprendida de los píxeles dentro de las manos que MediaPipe sí encontró."""

    def __init__(self):
        self.suma = np.zeros(2)
        self.suma2 = np.zeros((2, 2))
        self.n = 0
        self.media = None
        self.icov = None

    def actualizar(self, bgr, pts):
        m = mascara_casco(pts, bgr.shape)
        idx = np.flatnonzero(m.ravel())
        if idx.size < 30:
            return
        if idx.size > 400:
            idx = idx[np.linspace(0, idx.size - 1, 400).astype(int)]
        ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb).reshape(-1, 3)[idx, 1:].astype(np.float64)
        # olvido lento para seguir cambios de luz
        if self.n > 20000:
            f = 20000.0 / self.n
            self.suma *= f
            self.suma2 *= f
            self.n = 20000
        self.suma += ycc.sum(0)
        self.suma2 += ycc.T @ ycc
        self.n += len(ycc)
        if self.n > 500:
            mu = self.suma / self.n
            cov = self.suma2 / self.n - np.outer(mu, mu) + np.eye(2) * 4.0
            self.media = mu
            self.icov = np.linalg.inv(cov)

    def mascara(self, bgr, limpiar=True):
        ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
        if self.media is None:
            m = cv2.inRange(ycc, (0, CR_MIN, CB_MIN), (255, CR_MAX, CB_MAX))
        else:
            d = ycc[..., 1:].astype(np.float32) - self.media.astype(np.float32)
            ic = self.icov.astype(np.float32)
            d2 = (d[..., 0] ** 2) * ic[0, 0] + 2 * d[..., 0] * d[..., 1] * ic[0, 1] + (d[..., 1] ** 2) * ic[1, 1]
            m = (d2 < 9.0).astype(np.uint8) * 255  # 3 sigmas
            # pixeles casi negros o saturados no dan información de color
            y = ycc[..., 0]
            m[(y < 25) | (y > 250)] = 0
        if limpiar:
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, _K_ABRIR)
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _K_CERRAR)
        return m


def propuestas(mascara, centro_pred=None, tam_mano=None, k=2):
    """Cajas candidatas (x0,y0,x1,y1) de regiones de piel, ordenadas por cercanía y tamaño esperado."""
    n, et, stats, cent = cv2.connectedComponentsWithStats(mascara, 8)
    alto, ancho = mascara.shape
    area_min = max(40, 0.0005 * alto * ancho)
    cands = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a < area_min:
            continue
        costo = 0.0
        if centro_pred is not None and tam_mano:
            costo += np.linalg.norm(cent[i] - centro_pred) / tam_mano
            costo += abs(np.log((a + 1.0) / (0.5 * tam_mano ** 2 + 1.0)))
        else:
            costo -= np.log(a)
        cands.append((costo, np.array([x, y, x + w, y + h], np.float32)))
    cands.sort(key=lambda c: c[0])
    return [c[1] for c in cands[:k]]


def fraccion_piel(mascara, pts):
    """Qué fracción de los 21 puntos cae sobre piel (se usa para validar puntos rellenados con flujo)."""
    alto, ancho = mascara.shape
    p = np.round(pts).astype(int)
    ok = (p[:, 0] >= 0) & (p[:, 0] < ancho) & (p[:, 1] >= 0) & (p[:, 1] < alto)
    if not ok.any():
        return 0.0
    v = mascara[p[ok, 1], p[ok, 0]] > 0
    return float(v.sum()) / len(pts)
