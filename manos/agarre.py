"""Objetivo 2: detectar en qué cuadro la mano agarra un objeto y en cuál lo suelta.

Idea central: cuando la mano carga un objeto, hay píxeles que no son mano (el objeto) pegados a los dedos que se
mueven igual que la mano. Eso se mide con flujo óptico denso (señal C). Junto con la apertura de la mano y su
velocidad, un sistema de lógica difusa (o una SVM entrenada en subject-01) estima por cuadro la probabilidad de
"sosteniendo". Los cambios de estado, con histéresis, son los eventos.

Definición que usamos (igual a la de DexYCB):
  agarrar = primer cuadro en que el objeto empieza a moverse con la mano
  soltar  = cuadro en que la mano se abre y deja el objeto (después ya no se mueven juntos)

DexYCB solo trae agarres. La regla para ubicar la suelta (la mano, que estaba quieta mientras dejaba el objeto,
arranca de nuevo) se fijó viendo nuestros propios videos; ver el reporte.
"""
import json
import os
import pickle

import numpy as np

from .config import DIR_MODELOS
from .flujo import comovimiento, desplazamiento_fondo

RUTA_PARAMS = os.path.join(DIR_MODELOS, "agarre_params.json")
RUTA_SVM = os.path.join(DIR_MODELOS, "agarre_svm.pkl")

PARAMS_DEFECTO = {
    "c_bajo": 0.05,      # C por debajo de esto: nada se mueve con la mano
    "c_alto": 0.15,      # C por encima de esto: algo se mueve con la mano
    "a_cerrada": 0.35,   # apertura normalizada (0 = lo más cerrada del video, 1 = lo más abierta)
    "a_abierta": 0.75,
    "suav": 5,           # ventana (cuadros) del promedio ponderado por evidencia
    "h_on": 0.62,        # histéresis: entrar a "sosteniendo"
    "h_off": 0.38,       # histéresis: salir de "sosteniendo"
    "min_dur": 10,       # duración mínima de un estado (un traslado o un regreso duran más de 1/3 s)
    "ventana_ref": 12,   # cuadros hacia atrás para afinar el momento exacto del evento
    "suelta": "velocidad",  # cómo se ubica el cuadro de la suelta: "velocidad" (la mano arranca) o "apertura"
    "v_suelta": 0.03,    # velocidad de la mano (fracción de su tamaño por cuadro) que cuenta como "ya se va"
}

PUNTAS = [4, 8, 12, 16, 20]


def cargar_params(fuente="entrenados"):
    p = dict(PARAMS_DEFECTO)
    if fuente == "entrenados" and os.path.isfile(RUTA_PARAMS):
        with open(RUTA_PARAMS, encoding="utf-8") as f:
            p.update(json.load(f))
    return p


def _rampa(x, a, b):
    return np.clip((x - a) / max(b - a, 1e-6), 0.0, 1.0)


def caracteristicas(P, grises_far, pieles, esc_far, fps):
    """Descriptores por cuadro a partir de los puntos finales (N,21,2)."""
    N = len(P)
    hay = np.isfinite(P).all((1, 2))
    tam = np.full(N, np.nan)
    ap = np.full(N, np.nan)
    pinza = np.full(N, np.nan)
    cen = np.full((N, 2), np.nan)
    for t in np.flatnonzero(hay):
        p = P[t]
        s = np.linalg.norm(p[9] - p[0]) + 1e-6
        c = p[[0, 5, 9, 13, 17]].mean(0)
        tam[t] = s
        cen[t] = c
        ap[t] = np.linalg.norm(p[PUNTAS] - c, axis=1).mean() / s
        pinza[t] = np.linalg.norm(p[4] - p[8]) / s
    vel = np.full(N, np.nan)
    for t in range(1, N):
        if hay[t] and hay[t - 1]:
            vel[t] = np.linalg.norm(cen[t] - cen[t - 1]) / tam[t]
    C = np.full(N, np.nan)
    vflujo = np.full(N, np.nan)
    if grises_far is not None:
        # se compara t con t+2 (más desplazamiento = prueba más clara) y el valor se asigna a t+1
        for t in range(N - 2):
            if hay[t] and hay[t + 2] and grises_far[t] is not None and grises_far[t + 2] is not None:
                pm = pieles[t] if pieles is not None else None
                b = desplazamiento_fondo(grises_far[t], grises_far[t + 2], P[t], esc_far)
                C[t + 1], vflujo[t + 1] = comovimiento(grises_far[t], grises_far[t + 2], P[t], P[t + 2],
                                                       esc_far, pm, fondo=b)
    # apertura normalizada por video (percentiles), para que no dependa de la mano ni de la cámara
    if np.isfinite(ap).sum() > 5:
        lo, hi = np.nanpercentile(ap, 10), np.nanpercentile(ap, 90)
        apn = np.clip((ap - lo) / max(hi - lo, 1e-3), 0, 1)
    else:
        apn = np.full(N, np.nan)
    dap = np.full(N, np.nan)
    dap[1:-1] = (apn[2:] - apn[:-2]) / 2.0
    return {"C": C, "vflujo": vflujo, "vel": vel, "ap": ap, "apn": apn, "dap": dap, "pinza": pinza,
            "tam": tam, "cen": cen, "hay": hay.astype(float), "fps": fps}


# ---------------------------------------------------------------- lógica difusa
def prob_difusa(f, prm):
    """Sistema Sugeno de orden cero. Devuelve (H, evidencia) por cuadro."""
    C, a = f["C"], f["apn"]
    N = len(C)
    H = np.full(N, np.nan)
    w_tot = np.zeros(N)
    for t in range(N):
        if not np.isfinite(a[t]):
            continue
        abierta = _rampa(a[t], prm["a_cerrada"], prm["a_abierta"])
        cerrada = 1.0 - abierta
        reglas = []
        if np.isfinite(C[t]):
            alto = _rampa(C[t], prm["c_bajo"], prm["c_alto"])
            bajo = 1.0 - alto
            reglas += [(alto, 1.0),                    # algo se mueve con la mano -> sosteniendo
                       (min(bajo, abierta), 0.0),      # nada se mueve con ella y está abierta -> libre
                       (min(bajo, cerrada), 0.3)]      # puño moviéndose sin objeto visible -> dudoso
        else:
            # mano casi quieta: el flujo no dice nada; poca evidencia por la forma de la mano
            reglas += [(0.3 * cerrada, 0.6), (0.3 * abierta, 0.2)]
        w = sum(r[0] for r in reglas)
        if w > 1e-6:
            H[t] = sum(r[0] * r[1] for r in reglas) / w
            w_tot[t] = w
    return H, w_tot


def suavizar_evidencia(H, w, k):
    """Promedio móvil ponderado por la evidencia de cada cuadro; los cuadros con más evidencia pesan más."""
    N = len(H)
    out = np.full(N, np.nan)
    Hv = np.nan_to_num(H)
    for t in range(N):
        a, b = max(0, t - k), min(N, t + k + 1)
        ww = w[a:b]
        if ww.sum() > 0.15:
            out[t] = (Hv[a:b] * ww).sum() / ww.sum()
    return out


def estados(Hs, prm):
    """Histéresis con duración mínima. Devuelve arreglo 0/1 (sosteniendo) sin NaN."""
    N = len(Hs)
    est = np.zeros(N, int)
    actual = 0
    cand, cuenta = None, 0
    for t in range(N):
        h = Hs[t]
        if np.isfinite(h):
            quiere = 1 if (actual == 0 and h > prm["h_on"]) else (0 if (actual == 1 and h < prm["h_off"]) else actual)
        else:
            quiere = actual
        if quiere != actual:
            if cand == quiere:
                cuenta += 1
            else:
                cand, cuenta = quiere, 1
            if cuenta >= prm["min_dur"]:
                # el cambio empezó min_dur cuadros atrás
                est[t - cuenta + 1:t + 1] = quiere
                actual = quiere
                cand, cuenta = None, 0
                continue
        else:
            cand, cuenta = None, 0
        est[t] = actual
    return est


def afinar(f, est, prm, cfg=None):
    """Convierte cambios de estado en eventos y afina el cuadro exacto con las señales originales."""
    C, dap = f["C"], f["dap"]
    v = f.get("vel")
    N = len(est)
    W = prm["ventana_ref"]
    adel_a = prm.get("adelanto_agarre", 0) + (getattr(cfg, "adelanto_agarre", 0) if cfg else 0)
    adel_s = prm.get("adelanto_suelta", 0) + (getattr(cfg, "adelanto_suelta", 0) if cfg else 0)
    # si el video arranca en "sosteniendo", el agarre se busca cerca del inicio (así nunca sale un "soltar" sin
    # su "agarrar" antes)
    subidas = [t for t in range(N) if est[t] == 1 and (t == 0 or est[t - 1] == 0)]
    bajadas = [t for t in range(1, N) if est[t] == 0 and est[t - 1] == 1]

    # 1) agarres: cruce hacia arriba de C (a medio camino entre los umbrales) más cercano al cambio de estado;
    #    luego se retrocede mientras C siga sobre el umbral bajo (arranque del movimiento del objeto)
    agarres = []
    m = 0.5 * (prm["c_bajo"] + prm["c_alto"])
    for t in subidas:
        tg = t
        cruces = [k for k in range(max(1, t - W), min(N, t + W))
                  if np.isfinite(C[k]) and C[k] > m and not (np.isfinite(C[k - 1]) and C[k - 1] > m)]
        if cruces:
            k = min(cruces, key=lambda k: abs(k - t))
            k0 = k
            while k - 1 >= 0 and k0 - k < 4 and np.isfinite(C[k - 1]) and C[k - 1] > prm["c_bajo"]:
                k -= 1
            tg = k
        agarres.append(int(np.clip(tg - adel_a, 0, N - 1)))

    # 2) sueltas, siempre entre el agarre anterior y el siguiente
    sueltas = []
    for t in bajadas:
        antes = [g for g in agarres if g < t]
        despues = [g for g in agarres if g > t]
        lo = (antes[-1] + 1) if antes else 0
        hi = (despues[0] - 1) if despues else N - 1
        # por defecto: en la ventana previa, el cuadro donde la mano se abre más rápido
        a = max(lo, t - W)
        seg = dap[a:t + 1]
        ts = a + int(np.nanargmax(seg)) if (np.isfinite(seg).any() and np.nanmax(seg) > 0.02) else t
        if prm.get("suelta", "velocidad") == "velocidad" and v is not None:
            # al dejar el objeto la mano se detiene un momento y luego se va: la suelta es el primer cuadro en
            # que vuelve a moverse después de al menos 3 cuadros quieta, buscado cerca del cambio de estado
            vu = prm.get("v_suelta", 0.03)
            arranques = [k for k in range(max(3, lo, t - 2 * W), min(hi, t + 2 * W) + 1)
                         if np.isfinite(v[k]) and v[k] > vu
                         and all(np.isfinite(v[j]) and v[j] <= vu for j in range(k - 3, k))]
            if arranques:
                ts = min(arranques, key=lambda k: abs(k - t))
        sueltas.append(int(np.clip(min(max(ts - adel_s, lo), hi), 0, N - 1)))

    return sorted([(g, "agarrar") for g in agarres] + [(s_, "soltar") for s_ in sueltas])


def depurar(ev, fps=30.0, min_seg=0.7):
    """Quita pares imposibles en la tarea: sostener un objeto menos de min_seg segundos (agarrar y soltar
    casi juntos) o soltar y volver a agarrar en menos de min_seg (un traslado partido en dos)."""
    m = int(round(min_seg * fps))
    ev = sorted(ev)
    while True:
        # se quita primero el par más corto, que es el menos creíble
        pares = [(ev[i + 1][0] - ev[i][0], i) for i in range(len(ev) - 1)
                 if ev[i][1] != ev[i + 1][1] and ev[i + 1][0] - ev[i][0] < m]
        if not pares:
            return ev
        _, i = min(pares)
        del ev[i:i + 2]


# ---------------------------------------------------------------- SVM
def vector_svm(f):
    """Descriptores de forma y movimiento por cuadro, con contexto de +-3 cuadros."""
    N = len(f["C"])
    C = f["C"]
    base = np.stack([
        np.nan_to_num(C, nan=-1.0), np.isnan(C).astype(float),
        np.nan_to_num(f["apn"], nan=0.5), np.nan_to_num(f["dap"]),
        np.nan_to_num(f["vel"]), np.nan_to_num(f["pinza"], nan=1.0),
    ], 1)
    ctx = []
    for k in (-3, 3):
        idx = np.clip(np.arange(N) + k, 0, N - 1)
        ctx.append(base[idx][:, [0, 2, 4]])
    # media de C en ventana ignorando NaN
    Cm = np.full(N, -1.0)
    for t in range(N):
        v = C[max(0, t - 4):t + 5]
        v = v[np.isfinite(v)]
        if len(v):
            Cm[t] = v.mean()
    return np.concatenate([base] + ctx + [Cm[:, None]], 1)


def prob_svm(f, modelo):
    X = vector_svm(f)
    p = modelo.predict_proba(X)[:, 1]
    p[~(f["hay"] > 0)] = np.nan
    return p, np.where(np.isfinite(p), 1.0, 0.0)


# ---------------------------------------------------------------- detector sencillo (punto de partida)
def eventos_sencillo(P, fps=30.0, objeto_2d=None, umbral=0.02, min_quieto=3, solo_agarre=False):
    """Marca un agarre cuando la mano se detiene (y, si se conoce, junto al objeto). Sin posición del objeto,
    alterna agarrar/soltar en cada parada después de un movimiento."""
    N = len(P)
    hay = np.isfinite(P).all((1, 2))
    v = np.full(N, np.nan)
    for t in range(1, N):
        if hay[t] and hay[t - 1]:
            c1, c0 = P[t][[0, 5, 9, 13, 17]].mean(0), P[t - 1][[0, 5, 9, 13, 17]].mean(0)
            s = np.linalg.norm(P[t][9] - P[t][0]) + 1e-6
            v[t] = np.linalg.norm(c1 - c0) / s
    ev = []
    se_movio = False
    quieto = 0
    siguiente = "agarrar"
    for t in range(N):
        if not np.isfinite(v[t]):
            quieto = 0
            continue
        if v[t] > 2 * umbral:
            se_movio = True
            quieto = 0
        elif v[t] < umbral:
            quieto += 1
            if se_movio and quieto == min_quieto:
                t0 = t - min_quieto + 1
                cerca = True
                if objeto_2d is not None:
                    c = P[t][[0, 5, 9, 13, 17]].mean(0)
                    s = np.linalg.norm(P[t][9] - P[t][0])
                    cerca = np.isfinite(objeto_2d[t]).all() and np.linalg.norm(c - objeto_2d[t]) < 2.0 * s
                if cerca:
                    ev.append((t0, siguiente))
                    if solo_agarre:
                        break
                    siguiente = "soltar" if siguiente == "agarrar" else "agarrar"
                    se_movio = False
    return ev


# ---------------------------------------------------------------- entrada única
def detectar_eventos(f, cfg, P):
    prm = cargar_params(getattr(cfg, "params_agarre", "entrenados"))
    if cfg.agarre == "sencillo":
        return eventos_sencillo(P, f.get("fps", 30.0)), None
    if cfg.agarre == "svm" and os.path.isfile(RUTA_SVM):
        with open(RUTA_SVM, "rb") as fh:
            modelo = pickle.load(fh)
        H, w = prob_svm(f, modelo)
    else:
        H, w = prob_difusa(f, prm)
    Hs = suavizar_evidencia(H, w, prm["suav"])
    est = estados(Hs, prm)
    return depurar(afinar(f, est, prm, cfg), f.get("fps", 30.0), prm.get("min_seg", 0.7)), Hs
