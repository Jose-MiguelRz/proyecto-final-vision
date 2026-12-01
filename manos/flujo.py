"""Flujo óptico: Lucas-Kanade para rellenar cuadros sin detección y Farneback para medir si algo se mueve junto con
la mano (señal de que la mano carga un objeto)."""
import cv2
import numpy as np

from .piel import mascara_casco, fraccion_piel

_LK = dict(winSize=(21, 21), maxLevel=3,
           criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


def propagar(g0, g1, pts, max_fb=1.5):
    """Mueve los 21 puntos de g0 a g1. Usa verificación ida y vuelta; los puntos que fallan se mueven con la
    mediana de los demás. Devuelve None si se perdió la mayoría."""
    p0 = pts.reshape(-1, 1, 2).astype(np.float32)
    p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, None, **_LK)
    if p1 is None:
        return None
    pb, st2, _ = cv2.calcOpticalFlowPyrLK(g1, g0, p1, None, **_LK)
    fb = np.linalg.norm((pb - p0).reshape(-1, 2), axis=1)
    ok = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < max_fb)
    if ok.sum() < 8:
        return None
    p1 = p1.reshape(-1, 2)
    d = np.median(p1[ok] - pts[ok], axis=0)
    out = pts + d
    out[ok] = p1[ok]
    return out


def _cadena(grises, piel, pts_ini, t_ini, pasos, direccion, esc, min_piel):
    """Propaga desde t_ini, 'pasos' cuadros en 'direccion' (+1/-1). Devuelve dict t -> puntos (px originales)."""
    res = {}
    p = pts_ini * esc
    t = t_ini
    for _ in range(pasos):
        tn = t + direccion
        if tn < 0 or tn >= len(grises) or grises[t] is None or grises[tn] is None:
            break
        p = propagar(grises[t], grises[tn], p)
        if p is None:
            break
        if piel is not None and piel[tn] is not None and min_piel > 0:
            fp = piel[tn].shape[1] / grises[tn].shape[1]
            if fraccion_piel(piel[tn], p * fp) < min_piel:
                break
        res[tn] = p / esc
        t = tn
    return res


def rellenar_huecos(pts, fuente, grises, esc, cfg, piel=None, min_piel=0.25):
    """Rellena huecos cortos entre detecciones. pts: (N,21,2) en px originales; grises: lista de imágenes en
    escala 'esc'. Modifica pts y fuente (2 = rellenado). Devuelve cuántos cuadros se rellenaron."""
    N = len(pts)
    hay = np.isfinite(pts).all((1, 2))
    idx = np.flatnonzero(hay)
    if len(idx) == 0:
        return 0
    n = 0
    # huecos internos
    for a, b in zip(idx[:-1], idx[1:]):
        hueco = b - a - 1
        if hueco < 1 or hueco > cfg.max_hueco:
            continue
        ida = _cadena(grises, piel, pts[a], a, hueco, +1, esc, min_piel)
        vuelta = _cadena(grises, piel, pts[b], b, hueco, -1, esc, min_piel)
        for k in range(a + 1, b):
            w = (k - a) / (b - a)
            f, v = ida.get(k), vuelta.get(k)
            if f is not None and v is not None:
                pts[k] = (1 - w) * f + w * v
            elif f is not None:
                pts[k] = f
            elif v is not None:
                pts[k] = v
            elif hueco <= 4:
                pts[k] = (1 - w) * pts[a] + w * pts[b]
            else:
                continue
            fuente[k] = 2
            n += 1
    # extender en los bordes de cada tramo con detección
    if cfg.max_borde > 0:
        hay = np.isfinite(pts).all((1, 2))
        for t in range(N):
            if not hay[t]:
                continue
            if t + 1 < N and not hay[t + 1]:
                for k, p in _cadena(grises, piel, pts[t], t, cfg.max_borde, +1, esc, min_piel).items():
                    if not np.isfinite(pts[k]).all():
                        pts[k] = p
                        fuente[k] = 2
                        n += 1
            if t - 1 >= 0 and not hay[t - 1]:
                for k, p in _cadena(grises, piel, pts[t], t, cfg.max_borde, -1, esc, min_piel).items():
                    if not np.isfinite(pts[k]).all():
                        pts[k] = p
                        fuente[k] = 2
                        n += 1
    return n


def desplazamiento_fondo(g0, g1, pts=None, esc=1.0):
    """Movimiento de la cámara entre dos cuadros: mediana del flujo Lucas-Kanade de esquinas lejos de la mano.
    Con cámara fija da casi cero; con el celular en la mano compensa el temblor del video."""
    m = np.full(g0.shape, 255, np.uint8)
    if pts is not None and np.isfinite(pts).all():
        p = pts * esc
        c = p.mean(0)
        s = max(np.ptp(p[:, 0]), np.ptp(p[:, 1]), 4.0)
        cv2.circle(m, (int(c[0]), int(c[1])), int(2.2 * s), 0, -1)
    esq = cv2.goodFeaturesToTrack(g0, 150, 0.01, 7, mask=m)
    if esq is None or len(esq) < 10:
        return np.zeros(2)
    p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, esq, None, **_LK)
    ok = st.ravel() == 1
    if ok.sum() < 10:
        return np.zeros(2)
    d = (p1 - esq).reshape(-1, 2)[ok]
    return np.median(d, axis=0)


def comovimiento(g0, g1, pts0, pts1, esc, piel0=None, fondo=None, banda=0.12, radio=1.4, vel_min=1.5, margen=6.0):
    """¿Hay algo junto a la mano que se mueve con ella? Prueba de hipótesis con compensación de movimiento.

    Para cada píxel cerca de las puntas de los dedos y los nudillos (sin contar la mano ni una banda en su borde,
    ni la piel) se comparan dos explicaciones del cambio entre g0 y g1:
      - el píxel se quedó quieto con el fondo:  |g1(x + b) - g0(x)|
      - el píxel se movió con la mano:          |g1(x + u) - g0(x)|
    donde u es el desplazamiento de la mano (de los puntos) y b el de la cámara. Si gana "con la mano" por más
    de 'margen' niveles de gris, el píxel cuenta. C = píxeles que se mueven con la mano / área de la mano.
    Devuelve (C, velocidad de la mano / tamaño). C es NaN si la mano casi no se mueve (no se puede decidir)."""
    alto, ancho = g0.shape
    p0, p1 = pts0 * esc, pts1 * esc
    x0, y0 = p0.min(0)
    x1, y1 = p0.max(0)
    s = max(x1 - x0, y1 - y0, 4.0)
    b = np.zeros(2) if fondo is None else fondo
    u = np.median(p1 - p0, axis=0)
    vel = float(np.linalg.norm(u - b))
    if vel < vel_min:
        return np.nan, vel / s
    c = p0[[0, 5, 9, 13, 17]].mean(0)
    R = radio * s + abs(u).max() + 4
    ax0, ay0 = int(max(0, c[0] - R)), int(max(0, c[1] - R))
    ax1, ay1 = int(min(ancho, c[0] + R + 1)), int(min(alto, c[1] + R + 1))
    if ax1 - ax0 < 16 or ay1 - ay0 < 16:
        return np.nan, vel / s
    a0 = cv2.GaussianBlur(g0, (5, 5), 1.0).astype(np.float32)
    a1 = cv2.GaussianBlur(g1, (5, 5), 1.0).astype(np.float32)

    def mover(img, d):
        M = np.float32([[1, 0, d[0] + ax0], [0, 1, d[1] + ay0]])
        return cv2.warpAffine(img, M, (ax1 - ax0, ay1 - ay0), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_REPLICATE)

    r0 = a0[ay0:ay1, ax0:ax1]
    e_quieto = np.abs(mover(a1, b) - r0)
    e_mano = np.abs(mover(a1, u) - r0)
    q = p0 - np.array([ax0, ay0])
    h, w = r0.shape
    yy, xx = np.mgrid[0:h, 0:w]
    mano = mascara_casco(q, (h, w)) > 0
    excl = mascara_casco(q, (h, w), dilatar=int(3 + banda * s)) > 0
    # zona de agarre: cerca de las puntas de los dedos y de los nudillos, no a los lados de la muñeca
    zona = np.zeros((h, w), bool)
    rad = 0.6 * s
    for j in (4, 8, 12, 16, 20, 5, 9, 13, 17):
        zona |= (xx - q[j, 0]) ** 2 + (yy - q[j, 1]) ** 2 < rad ** 2
    zona &= ~excl
    if piel0 is not None:
        pm = piel0 if piel0.shape == g0.shape else cv2.resize(piel0, (ancho, alto), interpolation=cv2.INTER_NEAREST)
        zona &= pm[ay0:ay1, ax0:ax1] == 0
    # margen relativo al contraste del recorte (en poca luz las diferencias son más chicas)
    margen = max(2.0, min(margen, 0.12 * float(r0.std())))
    co = zona & (e_mano + margen < e_quieto)
    return float(co.sum()) / max(float(mano.sum()), 1.0), vel / s
