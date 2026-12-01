"""Métricas del enunciado: tasa de detección, PCK@10 px, temblor y F1 de eventos (+-5 cuadros)."""
import numpy as np


def visibles_gt(G):
    """G: (N,21,2) con -1 o NaN donde no hay anotación. Devuelve máscara por cuadro y por punto."""
    G = np.asarray(G, float)
    pv = np.isfinite(G).all(-1) & ~((G[..., 0] == -1) & (G[..., 1] == -1))
    return pv.any(1), pv


def tasa_deteccion(P, G):
    vis, _ = visibles_gt(G)
    hay = np.isfinite(P).all((1, 2))
    n = vis.sum()
    return (hay & vis).sum(), n


def pck(P, G, umbral=10.0):
    """Cuenta puntos a <= umbral px. Devuelve (aciertos, total_visibles, aciertos_en_detectados, total_en_detectados).
    En el total, un cuadro sin mano cuenta como 21 fallas."""
    vis, pv = visibles_gt(G)
    hay = np.isfinite(P).all((1, 2))
    err = np.linalg.norm(np.nan_to_num(P, nan=1e9) - np.nan_to_num(G, nan=-1e9), axis=-1)
    ok = (err <= umbral) & pv
    ok_det = ok & hay[:, None]
    return ok.sum(), pv.sum(), ok_det.sum(), (pv & hay[:, None]).sum()


def error_medio(P, G):
    vis, pv = visibles_gt(G)
    hay = np.isfinite(P).all((1, 2))
    m = pv & hay[:, None]
    if m.sum() == 0:
        return np.nan, 0
    err = np.linalg.norm(P - G, axis=-1)
    return float(err[m].sum()), int(m.sum())


def temblor(P):
    """Aceleración media de los puntos (px/cuadro^2) en tripletas de cuadros consecutivos con mano.
    Devuelve (suma, cuenta) para poder agregar entre secuencias."""
    hay = np.isfinite(P).all((1, 2))
    ok = hay[:-2] & hay[1:-1] & hay[2:]
    if ok.sum() == 0:
        return 0.0, 0
    a = P[2:] - 2 * P[1:-1] + P[:-2]
    m = np.linalg.norm(a, axis=-1).mean(-1)
    return float(m[ok].sum()), int(ok.sum())


def emparejar_eventos(pred, real, tol=5):
    """pred, real: listas de (cuadro, tipo). Emparejamiento uno a uno, mismo tipo, |dt| <= tol, el más cercano
    primero. Devuelve (tp, fp, fn, errores_dt)."""
    tp, dts = 0, []
    usados_p = set()
    usados_r = set()
    pares = []
    for i, (tp_, ep) in enumerate(pred):
        for j, (tr, er) in enumerate(real):
            if ep == er and abs(tp_ - tr) <= tol:
                pares.append((abs(tp_ - tr), i, j, tp_ - tr))
    for d, i, j, dt in sorted(pares):
        if i in usados_p or j in usados_r:
            continue
        usados_p.add(i)
        usados_r.add(j)
        tp += 1
        dts.append(dt)
    return tp, len(pred) - tp, len(real) - tp, dts


def f1(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return (2 * p * r / (p + r) if p + r else 0.0), p, r


class Acumulador:
    """Suma conteos de muchas secuencias y da los porcentajes finales."""

    def __init__(self):
        self.d = {k: 0.0 for k in ["det", "vis", "pck_ok", "pck_tot", "pck_ok_det", "pck_tot_det",
                                   "err_sum", "err_n", "tem_sum", "tem_n", "tp", "fp", "fn"]}

    def agregar_puntos(self, P, G):
        a, n = tasa_deteccion(P, G)
        self.d["det"] += a
        self.d["vis"] += n
        o, t, od, td = pck(P, G)
        self.d["pck_ok"] += o
        self.d["pck_tot"] += t
        self.d["pck_ok_det"] += od
        self.d["pck_tot_det"] += td
        s, n = error_medio(P, G)
        if n:
            self.d["err_sum"] += s
            self.d["err_n"] += n
        s, n = temblor(P)
        self.d["tem_sum"] += s
        self.d["tem_n"] += n

    def agregar_temblor(self, P):
        s, n = temblor(P)
        self.d["tem_sum"] += s
        self.d["tem_n"] += n

    def agregar_eventos(self, pred, real, tol=5):
        tp, fp, fn, _ = emparejar_eventos(pred, real, tol)
        self.d["tp"] += tp
        self.d["fp"] += fp
        self.d["fn"] += fn

    def resumen(self):
        d = self.d
        div = lambda a, b: 100.0 * a / b if b else float("nan")
        F, Pp, R = f1(d["tp"], d["fp"], d["fn"])
        return {
            "deteccion": div(d["det"], d["vis"]),
            "pck10": div(d["pck_ok"], d["pck_tot"]),
            "pck10_detectados": div(d["pck_ok_det"], d["pck_tot_det"]),
            "error_px": d["err_sum"] / d["err_n"] if d["err_n"] else float("nan"),
            "temblor": d["tem_sum"] / d["tem_n"] if d["tem_n"] else float("nan"),
            "f1": 100.0 * F, "precision": 100.0 * Pp, "recall": 100.0 * R,
            "tp": d["tp"], "fp": d["fp"], "fn": d["fn"],
        }
