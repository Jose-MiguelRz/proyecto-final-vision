"""Lectura y escritura de puntos.csv y eventos.csv con el formato obligatorio."""
import csv
import os

import numpy as np

ENCABEZADO = ["cuadro"] + [f"{e}{j}" for j in range(21) for e in ("x", "y")]


def escribir_puntos(ruta, P):
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(ENCABEZADO)
        for t, p in enumerate(P):
            if np.isfinite(p).all():
                w.writerow([t] + [f"{v:.2f}" for v in p.reshape(-1)])
            else:
                w.writerow([t] + [""] * 42)


def leer_puntos(ruta, n=None):
    filas = {}
    with open(ruta, encoding="utf-8") as f:
        r = csv.reader(f)
        next(r)
        for fila in r:
            if not fila:
                continue
            t = int(fila[0])
            vals = fila[1:43]
            if len(vals) == 42 and all(v.strip() != "" for v in vals):
                filas[t] = np.array([float(v) for v in vals]).reshape(21, 2)
            else:
                filas[t] = None
    N = n if n is not None else (max(filas) + 1 if filas else 0)
    P = np.full((N, 21, 2), np.nan)
    for t, p in filas.items():
        if p is not None and t < N:
            P[t] = p
    return P


def escribir_eventos(ruta, eventos):
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["cuadro", "evento"])
        for t, e in sorted(eventos):
            w.writerow([int(t), e])


def leer_eventos(ruta):
    ev = []
    if not os.path.isfile(ruta):
        return ev
    with open(ruta, encoding="utf-8") as f:
        r = csv.reader(f)
        next(r, None)
        for fila in r:
            if len(fila) >= 2 and fila[0].strip():
                ev.append((int(float(fila[0])), fila[1].strip().lower()))
    return sorted(ev)
