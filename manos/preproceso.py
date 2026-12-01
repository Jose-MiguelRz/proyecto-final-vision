"""Corrección de iluminación (gamma adaptativa, CLAHE) y filtros contra ruido y desenfoque."""
import cv2
import numpy as np

_CLAHE = {}


def _clahe(clip=2.0, tiles=8):
    k = (clip, tiles)
    if k not in _CLAHE:
        _CLAHE[k] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles))
    return _CLAHE[k]


def estadisticas_luz(bgr):
    """Media y desviación de la luminancia (0-1), medidas sobre una versión chica de la imagen."""
    chico = cv2.resize(bgr, (160, max(1, int(160 * bgr.shape[0] / bgr.shape[1]))), interpolation=cv2.INTER_AREA)
    y = cv2.cvtColor(chico, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    return float(y.mean()), float(y.std())


def nitidez(gray):
    """Varianza del laplaciano: baja cuando hay desenfoque."""
    return float(cv2.Laplacian(gray, cv2.CV_32F).var())


def gamma_lut(gamma):
    x = np.arange(256, dtype=np.float32) / 255.0
    return np.clip((x ** gamma) * 255.0 + 0.5, 0, 255).astype(np.uint8)


def corregir_iluminacion(bgr, filtros=True, objetivo=0.45, forzar=False):
    """Devuelve (imagen corregida, info). Solo toca la imagen si está muy oscura, sobreexpuesta o con poco
    contraste (MediaPipe ya aguanta bien una luz regular y cambiarle la imagen sin necesidad lo empeora).
    Con forzar=True siempre corrige (se usa para los rescates, cuando MediaPipe ya falló)."""
    media, desv = estadisticas_luz(bgr)
    info = {"media": media, "desv": desv, "gamma": 1.0, "clahe": False, "bilateral": False}
    oscura = media < (0.35 if forzar else 0.22)
    clara = media > (0.65 if forzar else 0.80)
    plana = desv < 0.05
    if not (oscura or clara or plana or forzar):
        return bgr, info
    out = bgr
    if oscura and filtros:
        # En poca luz el sensor mete ruido; la gamma y CLAHE lo amplifican. Lo bajamos primero sin borrar bordes.
        out = cv2.bilateralFilter(out, 5, 40, 5)
        info["bilateral"] = True
    if oscura or clara:
        g = np.log(objetivo) / np.log(np.clip(media, 0.02, 0.98))
        g = float(np.clip(g, 0.35, 2.0))
        out = cv2.LUT(out, gamma_lut(g))
        info["gamma"] = g
    lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
    lab[..., 0] = _clahe(2.0 if not oscura else 3.0).apply(lab[..., 0])
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    info["clahe"] = True
    return out, info


def realzar(bgr, cantidad=0.8, sigma=2.0):
    """Máscara de enfoque (unsharp masking) para compensar algo del desenfoque por movimiento."""
    suave = cv2.GaussianBlur(bgr, (0, 0), sigma)
    return cv2.addWeighted(bgr, 1.0 + cantidad, suave, -cantidad, 0)


class Preprocesador:
    """Guarda una referencia de nitidez del video para decidir cuándo un recorte está desenfocado."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.ref_nitidez = None

    def cuadro(self, bgr):
        if not self.cfg.iluminacion:
            return bgr, {}
        return corregir_iluminacion(bgr, filtros=self.cfg.filtros)

    def forzado(self, bgr):
        out, _ = corregir_iluminacion(bgr, filtros=self.cfg.filtros, forzar=True)
        return out

    def recorte(self, crop):
        """Se aplica al recorte de la mano antes de pasarlo a MediaPipe."""
        if not self.cfg.filtros:
            return crop, False
        g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        n = nitidez(g)
        if self.ref_nitidez is None:
            self.ref_nitidez = n
        else:
            self.ref_nitidez = 0.95 * self.ref_nitidez + 0.05 * n
        if n < 0.5 * self.ref_nitidez:
            return realzar(crop), True
        return crop, False
