"""Corrección de sesgo por articulación, aprendida en subject-01.

MediaPipe y DexYCB no ponen cada punto exactamente en el mismo lugar anatómico (por ejemplo la muñeca o los
nudillos del pulgar). Ese sesgo es sistemático y depende de la pose. Lo modelamos con una regresión ridge en un
marco de referencia de la mano (origen en la muñeca, eje hacia el nudillo del dedo medio, escala = longitud de
la palma y lado del pulgar siempre positivo), y así la misma corrección vale para mano izquierda o derecha y
para cualquier tamaño en la imagen.
"""
import os

import numpy as np

from .config import DIR_MODELOS

RUTA = os.path.join(DIR_MODELOS, "correccion.npz")


def a_local(P):
    o = P[0]
    v = P[9] - P[0]
    s = float(np.linalg.norm(v))
    if s < 1e-3:
        return None, None
    u = v / s
    n = np.array([-u[1], u[0]])
    L = np.stack([(P - o) @ u, (P - o) @ n], -1) / s
    sg = 1.0 if L[1:5, 1].mean() >= 0 else -1.0
    L[:, 1] *= sg
    return L, (o, u, n, s, sg)


def a_global(L, marco):
    o, u, n, s, sg = marco
    return o + s * (L[:, :1] * u[None, :] + (L[:, 1:] * sg) * n[None, :])


class Correccion:
    def __init__(self, ruta=RUTA):
        self.W = None
        if os.path.isfile(ruta):
            d = np.load(ruta)
            self.W = d["W"]
            self.b = d["b"]
            self.mu = d["mu"]

    @property
    def lista(self):
        return self.W is not None

    def aplicar(self, P):
        if self.W is None or not np.isfinite(P).all():
            return P
        L, m = a_local(P)
        if L is None:
            return P
        x = L.reshape(-1) - self.mu
        delta = x @ self.W + self.b
        return a_global(L + delta.reshape(21, 2), m)

    def aplicar_seq(self, pts):
        out = pts.copy()
        for t in range(len(pts)):
            if np.isfinite(pts[t]).all():
                out[t] = self.aplicar(pts[t])
        return out


def entrenar(pares, alpha=1.0, ruta=RUTA, max_err=0.35):
    """pares: lista de (pred (21,2), gt (21,2)) con gt completo. Ajusta y guarda la regresión."""
    X, Y = [], []
    for P, G in pares:
        if not (np.isfinite(P).all() and np.isfinite(G).all()):
            continue
        L, m = a_local(P)
        if L is None:
            continue
        o, u, n, s, sg = m
        Lg = np.stack([(G - o) @ u, (G - o) @ n], -1) / s
        Lg[:, 1] *= sg
        if np.linalg.norm(Lg - L, axis=1).mean() > max_err:
            continue  # fallas gruesas de MediaPipe: no son sesgo, no se aprenden
        X.append(L.reshape(-1))
        Y.append((Lg - L).reshape(-1))
    X = np.array(X)
    Y = np.array(Y)
    if len(X) < 50:
        raise ValueError(f"Muy pocos pares para entrenar la corrección ({len(X)})")
    mu = X.mean(0)
    Xc = X - mu
    b = Y.mean(0)
    W = np.linalg.solve(Xc.T @ Xc + alpha * len(X) * 1e-3 * np.eye(X.shape[1]), Xc.T @ (Y - b))
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    np.savez(ruta, W=W, b=b, mu=mu)
    return len(X)
