"""Figuras para el reporte a partir de lo que guardó evaluar_dexycb.py (carpeta resultados/cache).

    python figuras.py --dexycb D:/dexycb --resultados resultados --salida reporte/figuras
"""
import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from manos import agarre as AG  # noqa: E402
from manos import dexycb as DX  # noqa: E402
from manos.dibujo import esqueleto, texto  # noqa: E402

GRIS, ROJO, VERDE = (255, 255, 255), (60, 60, 230), (60, 200, 60)
plt.rcParams.update({"font.size": 8, "figure.dpi": 200, "axes.spines.top": False, "axes.spines.right": False})


def cargar(dir_cache):
    out = []
    for f in sorted(glob.glob(os.path.join(dir_cache, "*.npz"))):
        d = dict(np.load(f))
        base = os.path.basename(f)[:-4]
        d["seq"], d["cam"] = base[:15], base[16:]
        out.append(d)
    return out


def imagen(raiz, sujeto, d, t):
    p = os.path.join(raiz, sujeto, d["seq"], d["cam"], f"color_{t:06d}.jpg")
    return cv2.imread(p)


def err(P, J):
    return np.linalg.norm(P - J, axis=-1).mean(-1)


def fig_ejemplos(datos, raiz, sujeto, salida):
    """Tres casos: MediaPipe pierde la mano y nosotros no; peor error nuestro; mejora más grande de precisión."""
    casos = []
    # (a) MediaPipe sin mano, nosotros sí, con verdad visible
    mejor = None
    for d in datos:
        vis = np.isfinite(d["J"]).all((1, 2))
        a = vis & ~np.isfinite(d["Pb"]).all((1, 2)) & np.isfinite(d["P"]).all((1, 2))
        for t in np.flatnonzero(a):
            e = err(d["P"][t], d["J"][t])
            if mejor is None or e < mejor[0]:
                mejor = (e, d, t)
    if mejor:
        casos.append(("(a) MediaPipe no encuentra la mano", mejor[1], mejor[2]))
    # (b) mayor mejora de precisión
    mejor = None
    for d in datos:
        ok = np.isfinite(d["J"]).all((1, 2)) & np.isfinite(d["Pb"]).all((1, 2)) & np.isfinite(d["P"]).all((1, 2))
        for t in np.flatnonzero(ok):
            g = err(d["Pb"][t], d["J"][t]) - err(d["P"][t], d["J"][t])
            if mejor is None or g > mejor[0]:
                mejor = (g, d, t)
    if mejor:
        casos.append(("(b) Mayor mejora de precisión", mejor[1], mejor[2]))
    # (c) nuestra peor falla
    peor = None
    for d in datos:
        ok = np.isfinite(d["J"]).all((1, 2)) & np.isfinite(d["P"]).all((1, 2))
        for t in np.flatnonzero(ok):
            e = err(d["P"][t], d["J"][t])
            if peor is None or e > peor[0]:
                peor = (e, d, t)
    if peor:
        casos.append(("(c) Nuestra peor falla", peor[1], peor[2]))
    paneles = []
    for titulo, d, t in casos:
        im = imagen(raiz, sujeto, d, t)
        if im is None:
            continue
        J, Pb, P = d["J"][t], d["Pb"][t], d["P"][t]
        pts = np.vstack([p for p in (J, Pb, P) if np.isfinite(p).all()])
        c = pts.mean(0)
        s = max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1]), 60) * 1.4
        x0, y0 = int(max(0, c[0] - s / 2)), int(max(0, c[1] - s / 2))
        x1, y1 = int(min(im.shape[1], x0 + s)), int(min(im.shape[0], y0 + s))
        esqueleto(im, J, GRIS, 1, 2)
        esqueleto(im, Pb, ROJO, 1, 2)
        esqueleto(im, P, VERDE, 1, 2)
        crop = cv2.resize(im[y0:y1, x0:x1], (360, 360))
        eb = err(Pb, J) if np.isfinite(Pb).all() else float("nan")
        texto(crop, f"MP {eb:.1f}px  nuestro {err(P, J):.1f}px", (8, 350), 0.5)
        paneles.append((titulo, crop, f"{d['seq']}/{d['cam']} cuadro {t}"))
    if not paneles:
        return
    fig, ax = plt.subplots(1, len(paneles), figsize=(7.2, 2.7))
    ax = np.atleast_1d(ax)
    for a, (titulo, crop, sub) in zip(ax, paneles):
        a.imshow(crop[..., ::-1])
        a.set_title(titulo, fontsize=7)
        a.set_xlabel(sub, fontsize=5)
        a.set_xticks([])
        a.set_yticks([])
    fig.suptitle("Blanco: verdad DexYCB, rojo: MediaPipe, verde: nuestro", fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(salida, "ejemplos.png"))
    plt.close(fig)


def fig_trayectoria(datos, salida):
    """Coordenada y de la punta del índice en la secuencia con más temblor de MediaPipe."""
    def acel(P):
        a = P[2:] - 2 * P[1:-1] + P[:-2]
        return np.nanmean(np.linalg.norm(a, axis=-1))
    d = max(datos, key=lambda d: acel(d["Pb"]) if np.isfinite(d["Pb"]).any() else -1)
    t = np.arange(len(d["J"]))
    fig, ax = plt.subplots(figsize=(3.5, 2.0))
    ax.plot(t, d["J"][:, 8, 1], color="0.2", lw=1.6, label="Verdad")
    ax.plot(t, d["Pb"][:, 8, 1], color="#d62728", lw=0.9, label="MediaPipe")
    ax.plot(t, d["P"][:, 8, 1], color="#2ca02c", lw=1.1, label="Nuestro")
    ax.set_xlabel("cuadro")
    ax.set_ylabel("y punta del índice (px)")
    ax.invert_yaxis()
    ax.legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(salida, "trayectoria.png"))
    plt.close(fig)


def fig_agarre(datos, salida):
    """Señal C, probabilidad de sosteniendo y eventos en una secuencia típica."""
    prm = AG.cargar_params()
    cand = [d for d in datos if d["t_agarre"] >= 0 and "f_C" in d]
    if not cand:
        return
    d = cand[len(cand) // 2]
    f = {k[2:]: d[k] for k in d if k.startswith("f_")}
    H, w = AG.prob_difusa(f, prm)
    Hs = AG.suavizar_evidencia(H, w, prm["suav"])
    est = AG.estados(Hs, prm)
    ev = AG.depurar(AG.afinar(f, est, prm))
    t = np.arange(len(Hs))
    fig, ax = plt.subplots(figsize=(3.5, 2.0))
    ax.plot(t, f["C"], ".", ms=3, color="#1f77b4", label="C (se mueve con la mano)")
    ax.plot(t, Hs, color="#2ca02c", lw=1.2, label="P(sosteniendo)")
    ax.plot(t, f["apn"], color="0.6", lw=0.8, label="apertura")
    ax.axvline(int(d["t_agarre"]), color="k", ls="--", lw=1, label="agarre real")
    for k, e in ev:
        if e == "agarrar":
            ax.axvline(k, color="#2ca02c", lw=1.5)
    ax.set_xlabel("cuadro")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(frameon=False, fontsize=5, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(salida, "agarre.png"))
    plt.close(fig)


def fig_dt(datos, salida):
    prm = AG.cargar_params()
    dts = []
    for d in datos:
        if d["t_agarre"] < 0 or "f_C" not in d:
            continue
        f = {k[2:]: d[k] for k in d if k.startswith("f_")}
        H, w = AG.prob_difusa(f, prm)
        est = AG.estados(AG.suavizar_evidencia(H, w, prm["suav"]), prm)
        ev = [k for k, e in AG.depurar(AG.afinar(f, est, prm)) if e == "agarrar"]
        if ev:
            k = min(ev, key=lambda k: abs(k - d["t_agarre"]))
            dts.append(k - int(d["t_agarre"]))
    if not dts:
        return
    fig, ax = plt.subplots(figsize=(3.5, 1.8))
    ax.hist(np.clip(dts, -20, 20), bins=np.arange(-20.5, 21.5, 1), color="#2ca02c")
    ax.axvspan(-5.5, 5.5, color="0.9", zorder=0)
    ax.set_xlabel("cuadro detectado - cuadro real (agarre)")
    ax.set_ylabel("videos")
    fig.tight_layout()
    fig.savefig(os.path.join(salida, "error_tiempo.png"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dexycb", required=True)
    ap.add_argument("--resultados", default="resultados")
    ap.add_argument("--salida", default=os.path.join("reporte", "figuras"))
    args = ap.parse_args()
    os.makedirs(args.salida, exist_ok=True)
    raiz, sujetos = DX.encontrar_sujetos(args.dexycb)
    datos = cargar(os.path.join(args.resultados, "cache"))
    if not datos:
        sys.exit("No hay cache; corre primero evaluar_dexycb.py")
    fig_ejemplos(datos, raiz, sujetos[0], args.salida)
    fig_trayectoria(datos, args.salida)
    fig_agarre(datos, args.salida)
    fig_dt(datos, args.salida)
    print("Figuras en", args.salida)


if __name__ == "__main__":
    main()
