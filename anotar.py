"""Herramienta para anotar a mano los cuadros de agarre y suelta en sus videos (verdad de terreno).

    python anotar.py --video videos/buena_luz.mp4

Teclas:
    espacio  reproducir / pausar
    d / a    avanzar / retroceder 1 cuadro
    D / A    avanzar / retroceder 10 cuadros (con Shift)
    g        marcar AGARRAR en el cuadro actual (el primer cuadro en que el objeto se mueve con la mano)
    s        marcar SOLTAR en el cuadro actual (el cuadro en que los dedos se abren y dejan el objeto)
    x        borrar el evento más cercano (a 3 cuadros o menos)
    w        guardar
    q / Esc  guardar y salir

Guarda <video>_eventos.csv junto al video, con el mismo formato que eventos.csv.
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from manos.salida import escribir_eventos, leer_eventos  # noqa: E402


def cargar(video, ancho=800):
    """Decodifica una sola vez y guarda cada cuadro como JPEG en memoria (así se puede ir atrás sin errores
    de búsqueda en videos de celular)."""
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cuadros = []
    while True:
        ok, im = cap.read()
        if not ok:
            break
        esc = ancho / im.shape[1]
        im = cv2.resize(im, (ancho, int(im.shape[0] * esc)))
        cuadros.append(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 85])[1])
        if len(cuadros) % 200 == 0:
            print(f"  cargados {len(cuadros)} cuadros", flush=True)
    cap.release()
    return cuadros, fps


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--salida", default=None)
    args = ap.parse_args()
    salida = args.salida or os.path.splitext(args.video)[0] + "_eventos.csv"
    print("Cargando video ...")
    cuadros, fps = cargar(args.video)
    N = len(cuadros)
    if N == 0:
        sys.exit("No se pudo leer el video")
    print(f"{N} cuadros a {fps:.2f} fps")
    if abs(fps - 30) > 1:
        print("OJO: el enunciado pide videos a 30 fps")
    eventos = leer_eventos(salida)
    t, play = 0, False
    ventana = "anotar (g=agarrar, s=soltar, x=borrar, q=salir)"
    cv2.namedWindow(ventana, cv2.WINDOW_NORMAL)
    while True:
        im = cv2.imdecode(cuadros[t], cv2.IMREAD_COLOR)
        alto, ancho = im.shape[:2]
        barra = np.zeros((70, ancho, 3), np.uint8)
        x = lambda k: int(10 + (ancho - 20) * k / max(N - 1, 1))
        cv2.line(barra, (10, 35), (ancho - 10, 35), (120, 120, 120), 2)
        for k, e in eventos:
            c = (60, 200, 60) if e == "agarrar" else (0, 210, 255)
            cv2.line(barra, (x(k), 20), (x(k), 50), c, 3)
        cv2.circle(barra, (x(t), 35), 7, (255, 255, 255), -1)
        cerca = [f"{k}:{e}" for k, e in eventos if abs(k - t) <= 15]
        cv2.putText(im, f"cuadro {t}/{N - 1}  t={t / fps:.2f}s  eventos={len(eventos)}", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        for k, e in eventos:
            if k == t:
                cv2.putText(im, e.upper(), (10, 62), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (60, 200, 60), 3, cv2.LINE_AA)
        if cerca:
            cv2.putText(im, "  ".join(cerca), (10, alto - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(ventana, np.vstack([im, barra]))
        k = cv2.waitKey(int(1000 / fps) if play else 0) & 0xFF
        if play and k == 255:
            t = min(N - 1, t + 1)
            if t == N - 1:
                play = False
            continue
        if k in (ord("q"), 27):
            break
        elif k == ord(" "):
            play = not play
        elif k == ord("d"):
            t = min(N - 1, t + 1)
        elif k == ord("a"):
            t = max(0, t - 1)
        elif k == ord("D"):
            t = min(N - 1, t + 10)
        elif k == ord("A"):
            t = max(0, t - 10)
        elif k == ord("g"):
            eventos = sorted(set(eventos) | {(t, "agarrar")})
        elif k == ord("s"):
            eventos = sorted(set(eventos) | {(t, "soltar")})
        elif k == ord("x") and eventos:
            j = int(np.argmin([abs(e[0] - t) for e in eventos]))
            if abs(eventos[j][0] - t) <= 3:
                eventos.pop(j)
        elif k == ord("w"):
            escribir_eventos(salida, eventos)
            print("guardado", salida)
    cv2.destroyAllWindows()
    escribir_eventos(salida, eventos)
    na = sum(1 for e in eventos if e[1] == "agarrar")
    ns = sum(1 for e in eventos if e[1] == "soltar")
    print(f"Guardado {salida}: {na} agarres y {ns} sueltas (se esperan 5 y 5)")


if __name__ == "__main__":
    main()
