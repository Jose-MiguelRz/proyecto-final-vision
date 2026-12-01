"""Filtro de Kalman de velocidad constante + suavizador RTS (Rauch-Tung-Striebel) para los 21 puntos.

Como el video se procesa completo antes de escribir el CSV, después del pase hacia adelante del Kalman
hacemos un pase hacia atrás (RTS). Así se quita el temblor sin el retraso que tendría un filtro causal.
Todas las coordenadas comparten el mismo modelo y el mismo patrón de cuadros con medición, por lo que la
covarianza P es la misma para las 42 series y se calcula una sola vez por cuadro.
"""
import numpy as np


def suavizar(Z, r, q, compuerta=4.0, max_rechazos=2):
    """Z: (N, D) con NaN donde no hay medición. r: (N,) desviación de la medición en px. q: desviación de la
    aceleración en px/cuadro^2. Devuelve (X suavizado (N, D), rechazados (N,) bool)."""
    Z = np.asarray(Z, np.float64)
    N, D = Z.shape
    valido = np.isfinite(Z).all(1)
    rech = np.zeros(N, bool)
    X = np.full((N, D), np.nan)
    if valido.sum() == 0:
        return X, rech

    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    Q = (q ** 2) * np.array([[0.25, 0.5], [0.5, 1.0]])

    xf = np.zeros((N, D, 2))
    Pf = np.zeros((N, 2, 2))
    xp = np.zeros((N, D, 2))
    Pp = np.zeros((N, 2, 2))

    t0 = int(np.argmax(valido))
    x = np.stack([Z[t0], np.zeros(D)], -1)
    P = np.diag([r[t0] ** 2, (5.0 * q + r[t0]) ** 2])
    xf[t0], Pf[t0], xp[t0], Pp[t0] = x, P, x, P
    seguidos = 0
    for t in range(t0 + 1, N):
        x = x @ F.T
        P = F @ P @ F.T + Q
        xp[t], Pp[t] = x, P
        if valido[t]:
            S = P[0, 0] + r[t] ** 2
            nu = Z[t] - x[:, 0]
            nis = np.median(np.abs(nu)) / np.sqrt(S)
            if nis > compuerta and seguidos < max_rechazos:
                rech[t] = True
                seguidos += 1
            else:
                seguidos = 0
                K = P[:, 0] / S
                x = x + nu[:, None] * K[None, :]
                P = P - np.outer(K, K) * S
        xf[t], Pf[t] = x, P

    # Pase hacia atrás (RTS)
    xs = xf.copy()
    for t in range(N - 2, t0 - 1, -1):
        C = Pf[t] @ F.T @ np.linalg.inv(Pp[t + 1])
        xs[t] = xf[t] + (xs[t + 1] - xp[t + 1]) @ C.T
    X[t0:] = xs[t0:, :, 0]
    return X, rech


def suavizar_puntos(pts, fuente, tam_mano, cfg):
    """pts: (N, 21, 2) con NaN. fuente: (N,) 1 = detección, 2 = relleno con flujo. Suaviza cada tramo continuo.
    Los cuadros sin puntos siguen vacíos en la salida."""
    N = len(pts)
    out = np.full_like(pts, np.nan)
    rech_total = np.zeros(N, bool)
    hay = np.isfinite(pts).all((1, 2))
    if hay.sum() < 3:
        return pts.copy(), rech_total
    s = float(np.nanmedian(tam_mano[hay])) if np.isfinite(tam_mano[hay]).any() else 100.0
    q = cfg.kalman_q * s
    t = 0
    while t < N:
        if not hay[t]:
            t += 1
            continue
        a = t
        while t < N and hay[t]:
            t += 1
        b = t  # tramo [a, b)
        if b - a < 3:
            out[a:b] = pts[a:b]
            continue
        Z = pts[a:b].reshape(b - a, -1)
        r = np.where(fuente[a:b] == 2, cfg.kalman_r_flujo, cfg.kalman_r) * s
        X, rech = suavizar(Z, r, q, cfg.kalman_compuerta)
        out[a:b] = X.reshape(b - a, 21, 2)
        rech_total[a:b] = rech
    return out, rech_total
