"""Video lado a lado: MediaPipe sin cambios (izquierda) contra nuestro sistema (derecha), con los eventos.

    python lado_a_lado.py --entrada video.mp4 --salida lado_a_lado.mp4 [--reales video_eventos.csv]
"""
import argparse
import os
import sys
import warnings

os.environ.setdefault("GLOG_minloglevel", "2")
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from manos.config import Config, config_base_mediapipe  # noqa: E402
from manos.dibujo import esqueleto, texto  # noqa: E402
from manos.ffmpeg import recodificar  # noqa: E402
from manos.fuente import Fuente  # noqa: E402
from manos.salida import leer_eventos  # noqa: E402

ROJO, VERDE, AMARILLO = (60, 60, 230), (60, 200, 60), (0, 210, 255)


def _a_h264(ruta):
    """Recodifica a H.264 para que el video abra en cualquier reproductor y en PowerPoint."""
    tmp = ruta[:-4] + "_tmp.mp4"
    if recodificar(ruta, tmp, alto_max=10000, crf=23) and os.path.isfile(tmp):
        os.replace(tmp, ruta)


def _escribidor(ruta, fps, ancho, alto):
    os.makedirs(os.path.dirname(os.path.abspath(ruta)), exist_ok=True)
    return cv2.VideoWriter(ruta, cv2.VideoWriter_fourcc(*"mp4v"), fps, (ancho, alto))


def _linea_tiempo(img, N, t, eventos, reales, y0):
    alto, ancho = img.shape[:2]
    cv2.rectangle(img, (0, y0), (ancho, alto), (30, 30, 30), -1)
    x = lambda k: int(10 + (ancho - 20) * k / max(N - 1, 1))
    cv2.line(img, (10, y0 + 22), (ancho - 10, y0 + 22), (120, 120, 120), 2)
    for k, e in reales:
        cv2.line(img, (x(k), y0 + 6), (x(k), y0 + 20), (255, 255, 255), 2)
    for k, e in eventos:
        c = VERDE if e == "agarrar" else AMARILLO
        cv2.line(img, (x(k), y0 + 24), (x(k), y0 + 38), c, 3)
    cv2.circle(img, (x(t), y0 + 22), 6, (255, 255, 255), -1)
    cv2.putText(img, "real (blanco) / nuestro: agarrar (verde), soltar (amarillo)", (12, alto - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)


def video_lado_a_lado(entrada, res_mp, res_nos, salida, reales=None, ancho_panel=640):
    src = Fuente(entrada)
    esc = ancho_panel / src.ancho
    alto_panel = int(round(src.alto * esc))
    barra = 60
    w = _escribidor(salida, src.fps, 2 * ancho_panel, alto_panel + barra)
    reales = reales or []
    N = len(res_nos.pts)
    det_mp = det_nos = 0
    for t, im in src:
        if t >= N:
            break
        izq = cv2.resize(im, (ancho_panel, alto_panel))
        der = izq.copy()
        pm = res_mp.pts[t] * esc if t < len(res_mp.pts) else None
        pn = res_nos.pts[t] * esc
        if pm is not None and np.isfinite(pm).all():
            esqueleto(izq, pm, ROJO)
            det_mp += 1
        else:
            texto(izq, "SIN MANO", (ancho_panel // 2 - 60, alto_panel // 2), 0.9, (255, 255, 255), (0, 0, 160))
        if np.isfinite(pn).all():
            esqueleto(der, pn, VERDE)
            det_nos += 1
        texto(izq, f"MediaPipe sin cambios  ({100 * det_mp / (t + 1):.0f}% cuadros con mano)", (10, 28), 0.55)
        texto(der, f"Nuestro sistema  ({100 * det_nos / (t + 1):.0f}% cuadros con mano)", (10, 28), 0.55)
        # estado y eventos
        if res_nos.estado is not None and t < len(res_nos.estado) and np.isfinite(res_nos.estado[t]):
            h = float(res_nos.estado[t])
            cv2.rectangle(der, (10, 45), (10 + int(150 * h), 57), VERDE, -1)
            cv2.rectangle(der, (10, 45), (160, 57), (255, 255, 255), 1)
            cv2.putText(der, "P(sosteniendo)", (166, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        for k, e in res_nos.eventos:
            if 0 <= t - k < 12:
                c = VERDE if e == "agarrar" else AMARILLO
                texto(der, e.upper(), (ancho_panel // 2 - 70, alto_panel - 30), 1.3, (0, 0, 0), c)
        cv2.putText(izq, f"cuadro {t}", (10, alto_panel - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        lienzo = np.zeros((alto_panel + barra, 2 * ancho_panel, 3), np.uint8)
        lienzo[:alto_panel, :ancho_panel] = izq
        lienzo[:alto_panel, ancho_panel:] = der
        _linea_tiempo(lienzo, N, t, res_nos.eventos, reales, alto_panel)
        w.write(lienzo)
    w.release()
    _a_h264(salida)


def video_con_puntos(entrada, res, salida, ancho=960):
    src = Fuente(entrada)
    esc = min(1.0, ancho / src.ancho)
    W, H = int(src.ancho * esc), int(src.alto * esc)
    w = _escribidor(salida, src.fps, W, H)
    for t, im in src:
        if t >= len(res.pts):
            break
        im = cv2.resize(im, (W, H))
        esqueleto(im, res.pts[t] * esc, VERDE)
        for k, e in res.eventos:
            if 0 <= t - k < 12:
                texto(im, e.upper(), (W // 2 - 70, H - 30), 1.2, (0, 0, 0), VERDE if e == "agarrar" else AMARILLO)
        w.write(im)
    w.release()
    _a_h264(salida)


def main():
    from manos.seguimiento import Seguidor
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entrada", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--reales", default=None, help="CSV de eventos anotados a mano (opcional)")
    args = ap.parse_args()
    from manos import silenciar_logs_nativos
    silenciar_logs_nativos()
    print("Corriendo MediaPipe sin cambios ...")
    rm = Seguidor(config_base_mediapipe()).procesar(args.entrada, calcular_agarre=False)
    print("Corriendo nuestro sistema ...")
    rn = Seguidor(Config(params_agarre="defecto")).procesar(args.entrada)
    reales = leer_eventos(args.reales) if args.reales else []
    video_lado_a_lado(args.entrada, rm, rn, args.salida, reales)
    print("Listo:", args.salida)


if __name__ == "__main__":
    main()
