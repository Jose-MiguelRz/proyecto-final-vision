"""Ajusta las partes aprendidas del sistema usando SOLO las secuencias de entrenamiento de subject-01 (las pares).
Las secuencias impares quedan para evaluar (evaluar_dexycb.py --particion prueba), y las de otras personas
las usa el profesor. Así no se entrena con datos de prueba.

    python entrenar.py --dexycb D:/dexycb

Genera en modelos/:
    correccion.npz        regresión ridge del sesgo por articulación (objetivo 1)
    agarre_params.json    umbrales del sistema difuso elegidos por búsqueda en malla (objetivo 2)
    agarre_svm.pkl        SVM de "sosteniendo / no sosteniendo" con descriptores de forma y movimiento
"""
import argparse
import itertools
import json
import multiprocessing as mp
import os
import pickle
import sys
import time
import warnings

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

from evaluar_dexycb import listar_unidades  # noqa: E402
from manos import agarre as AG  # noqa: E402
from manos import correccion as CO  # noqa: E402
from manos import dexycb as DX  # noqa: E402
from manos.config import DIR_MODELOS, Config  # noqa: E402
from manos.metricas import emparejar_eventos, f1  # noqa: E402
from manos.seguimiento import Seguidor  # noqa: E402


def recolectar(tarea):
    raiz, suj, seq, cam = tarea
    dir_seq = os.path.join(raiz, suj, seq)
    dir_cam = os.path.join(dir_seq, cam)
    meta = DX.leer_meta(dir_seq)
    J, Y = DX.etiquetas(dir_cam)
    n = len(J)
    t_ag = DX.cuadro_agarre(Y, int(meta["ycb_grasp_ind"]))
    cfg = Config(correccion=False)
    r = Seguidor(cfg).procesar(dir_cam)
    feats = {k: v[:n] for k, v in r.feats.items() if isinstance(v, np.ndarray)}
    feats["fps"] = r.fps
    return {"id": f"{seq}/{cam}", "J": J, "det": r.pts_det[:n], "P": r.pts[:n], "feats": feats, "t_agarre": t_ag}


def evaluar_eventos(datos, prm, cfg, modo="difuso", modelo=None):
    tp = fp = fn = 0
    for d in datos:
        real = [(d["t_agarre"], "agarrar")] if d["t_agarre"] is not None else []
        if modo == "svm":
            H, w = AG.prob_svm(d["feats"], modelo)
        else:
            H, w = AG.prob_difusa(d["feats"], prm)
        Hs = AG.suavizar_evidencia(H, w, prm["suav"])
        est = AG.estados(Hs, prm)
        ev = AG.depurar(AG.afinar(d["feats"], est, prm, cfg), d["feats"].get("fps", 30.0), prm.get("min_seg", 0.7))
        ev = [e for e in ev if e[1] == "agarrar"]
        a, b, c, _ = emparejar_eventos(ev, real)
        tp, fp, fn = tp + a, fp + b, fn + c
    return 100 * f1(tp, fp, fn)[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dexycb", required=True)
    ap.add_argument("--camaras", default="", help="'4' = primeras 4 cámaras (más rápido)")
    ap.add_argument("--max-secuencias", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    from manos import silenciar_logs_nativos
    silenciar_logs_nativos()

    raiz, sujetos = DX.encontrar_sujetos(args.dexycb)
    camaras = [c.strip() for c in args.camaras.split(",") if c.strip()]
    unidades = listar_unidades(raiz, sujetos, "entrenamiento", camaras, args.max_secuencias)
    tareas = [(raiz, s, q, c) for s, q, c in unidades]
    print(f"Entrenamiento con {len(tareas)} videos de las secuencias pares")
    t0 = time.time()
    datos = []
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for i, d in enumerate(pool.imap_unordered(recolectar, tareas), 1):
            datos.append(d)
            if i % 10 == 0 or i == len(tareas):
                print(f"  {i}/{len(tareas)} ({time.time() - t0:.0f} s)", flush=True)
    os.makedirs(DIR_MODELOS, exist_ok=True)
    resumen = {"videos": len(datos)}

    # ---------------- 1) Corrección por articulación
    pares = []
    for d in datos:
        for t in range(len(d["J"])):
            if np.isfinite(d["det"][t]).all() and np.isfinite(d["J"][t]).all():
                pares.append((d["det"][t], d["J"][t]))
    antes = np.mean([np.linalg.norm(p - g, axis=1).mean() for p, g in pares]) if pares else float("nan")
    try:
        n = CO.entrenar(pares)
        corr = CO.Correccion()
        despues = np.mean([np.linalg.norm(corr.aplicar(p) - g, axis=1).mean() for p, g in pares])
        print(f"Corrección: {n} cuadros. Error medio en entrenamiento {antes:.2f} px -> {despues:.2f} px")
        resumen["correccion"] = {"cuadros": n, "error_antes": float(antes), "error_despues": float(despues)}
    except ValueError as e:
        print("Corrección no entrenada:", e)

    # ---------------- 2) Umbrales del sistema difuso (búsqueda en malla)
    datos_ev = [d for d in datos if d["t_agarre"] is not None]
    cfg = Config()
    base = dict(AG.PARAMS_DEFECTO)
    malla = {
        "c_bajo": [0.02, 0.04, 0.06, 0.09],
        "c_alto": [0.08, 0.12, 0.18, 0.25, 0.35],
        "h_on": [0.55, 0.62, 0.7],
        "min_dur": [6, 10, 14],
        "suav": [2, 4, 6],
    }
    mejor, mejor_f1 = dict(base), -1
    for vals in itertools.product(*malla.values()):
        prm = dict(base)
        prm.update(dict(zip(malla.keys(), vals)))
        if prm["c_alto"] <= prm["c_bajo"]:
            continue
        prm["h_off"] = 1.0 - prm["h_on"]
        f = evaluar_eventos(datos_ev, prm, cfg)
        if f > mejor_f1:
            mejor, mejor_f1 = prm, f
    # desplazamiento fijo del evento (sesgo sistemático de cuándo empieza a moverse el objeto)
    mejor_adel = 0
    for adel in range(-4, 5):
        cfg.adelanto_agarre = adel
        f = evaluar_eventos(datos_ev, mejor, cfg)
        if f > mejor_f1 + 0.5:
            mejor_f1, mejor_adel = f, adel
    mejor["adelanto_agarre"] = mejor_adel
    with open(AG.RUTA_PARAMS, "w", encoding="utf-8") as f:
        json.dump(mejor, f, indent=2)
    print(f"Difuso: F1 en entrenamiento {mejor_f1:.1f} % con {mejor}")
    resumen["difuso"] = {"f1_entrenamiento": mejor_f1, "params": mejor}

    # ---------------- 3) SVM de "sosteniendo"
    try:
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC
        X, y = [], []
        for d in datos_ev:
            f = d["feats"]
            v = AG.vector_svm(f)
            hay = f["hay"] > 0
            lab = (np.arange(len(v)) >= d["t_agarre"]).astype(int)
            X.append(v[hay])
            y.append(lab[hay])
        X, y = np.concatenate(X), np.concatenate(y)
        rng = np.random.default_rng(0)
        if len(X) > 8000:
            idx = rng.choice(len(X), 8000, replace=False)
            X, y = X[idx], y[idx]
        modelo = make_pipeline(StandardScaler(), SVC(C=2.0, gamma="scale", class_weight="balanced",
                                                       probability=True, random_state=0))
        modelo.fit(X, y)
        with open(AG.RUTA_SVM, "wb") as fh:
            pickle.dump(modelo, fh)
        cfg.adelanto_agarre = 0
        f_svm = evaluar_eventos(datos_ev, mejor, cfg, "svm", modelo)
        print(f"SVM: {len(X)} cuadros, F1 en entrenamiento {f_svm:.1f} %")
        resumen["svm"] = {"cuadros": int(len(X)), "f1_entrenamiento": f_svm}
    except ImportError:
        print("scikit-learn no está instalado: se omite la SVM")

    with open(os.path.join(DIR_MODELOS, "entrenamiento.json"), "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False, default=float)
    print(f"Listo en {time.time() - t0:.0f} s. Modelos en {DIR_MODELOS}")


if __name__ == "__main__":
    main()
