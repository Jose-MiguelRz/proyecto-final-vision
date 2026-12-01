"""Evaluación en DexYCB: MediaPipe sin cambios contra nuestro sistema, ablación y degradaciones.

Ejemplos:
    # evaluación principal en las secuencias de prueba de subject-01 (las impares; las pares son de entrenamiento)
    python evaluar_dexycb.py --dexycb D:/dexycb --salida resultados

    # tabla de ablación (más lenta; conviene usar menos cámaras)
    python evaluar_dexycb.py --dexycb D:/dexycb --ablacion --camaras 2 --salida resultados

    # robustez con poca luz y desenfoque sintéticos
    python evaluar_dexycb.py --dexycb D:/dexycb --degradacion oscuro --camaras 2 --salida resultados

Métricas como en el enunciado: tasa de detección, PCK@10 px, temblor (aceleración media) y F1 de agarres a
+-5 cuadros. El agarre real es el primer cuadro en que el objeto agarrado se mueve (pose_y).
"""
import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time
import warnings
import zlib

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

from manos import agarre as AG  # noqa: E402
from manos import dexycb as DX  # noqa: E402
from manos import tablas  # noqa: E402
from manos.config import Config, config_base_mediapipe, configs_ablacion  # noqa: E402
from manos.degradar import Degradar  # noqa: E402
from manos.metricas import Acumulador, emparejar_eventos  # noqa: E402
from manos.seguimiento import Seguidor  # noqa: E402

CLAVE_DET = ("iluminacion", "filtros", "roi", "piel", "num_manos", "lado_max", "margen_roi", "lado_roi")


def listar_unidades(raiz, sujetos, particion, camaras, max_seq):
    out = []
    for suj in sujetos:
        seqs = DX.secuencias(raiz, suj)
        for i, s in enumerate(seqs):
            if particion == "prueba" and i % 2 == 0:
                continue
            if particion == "entrenamiento" and i % 2 == 1:
                continue
            d = os.path.join(raiz, suj, s)
            cams = sorted(c for c in os.listdir(d) if os.path.isfile(os.path.join(d, c, "color_000000.jpg")))
            if camaras:
                if camaras[0].isdigit() and len(camaras[0]) < 4:
                    cams = cams[:int(camaras[0])]
                else:
                    cams = [c for c in cams if c in camaras]
            for c in cams:
                out.append((suj, s, c))
        if max_seq:
            # recorta por número de secuencias distintas
            vistos = []
            filtrado = []
            for u in out:
                if (u[0], u[1]) not in vistos:
                    vistos.append((u[0], u[1]))
                if len(vistos) <= max_seq:
                    filtrado.append(u)
            out = filtrado
    return out


def _clave(cfg):
    return tuple(getattr(cfg, k) for k in CLAVE_DET)


def evaluar_unidad(tarea):
    raiz, suj, seq, cam, configs, agarres, degr, dir_cache = tarea
    dir_seq = os.path.join(raiz, suj, seq)
    dir_cam = os.path.join(dir_seq, cam)
    meta = DX.leer_meta(dir_seq)
    g = int(meta["ycb_grasp_ind"])
    J, Y = DX.etiquetas(dir_cam)
    n = len(J)
    t_ag = DX.cuadro_agarre(Y, g)
    obj2d = DX.proyectar_objeto(Y, g, DX.intrinsecos(raiz, cam))
    real = [(t_ag, "agarrar")] if t_ag is not None else []
    semilla = zlib.crc32(f"{seq}/{cam}".encode())
    deg = (lambda: Degradar(degr, semilla)) if degr and degr != "ninguna" else (lambda: None)

    salida = {"id": f"{seq}/{cam}", "n": n, "t_agarre": t_ag, "acc": {}, "dts": {}, "eventos": {}}

    # Punto de partida: MediaPipe sin cambios + detector sencillo
    rb = Seguidor(config_base_mediapipe()).procesar(dir_cam, degradar=deg(), calcular_agarre=False)
    Pb = rb.pts[:n]
    ev_b = AG.eventos_sencillo(Pb, 30.0, obj2d, solo_agarre=True)
    acc = Acumulador()
    acc.agregar_puntos(Pb, J)
    acc.agregar_eventos(ev_b, real)
    salida["acc"]["mediapipe"] = acc.d
    salida["eventos"]["mediapipe"] = ev_b
    salida["dts"]["sencillo"] = emparejar_eventos(ev_b, real)[3]

    # Nuestro sistema (y sus variantes): se agrupan por la parte que requiere volver a correr MediaPipe
    grupos = {}
    for nombre, d in configs.items():
        cfg = Config.desde_dict(d)
        grupos.setdefault(_clave(cfg), []).append((nombre, cfg))
    cache = {}
    for _, lista in grupos.items():
        seg = Seguidor(lista[0][1])
        est = seg.detectar(dir_cam, degradar=deg())
        for nombre, cfg in lista:
            r = seg.postprocesar(est, cfg)
            P = r.pts[:n]
            acc = Acumulador()
            acc.agregar_puntos(P, J)
            ev = [e for e in r.eventos if e[1] == "agarrar"]  # en DexYCB solo se mide agarrar
            acc.agregar_eventos(ev, real)
            salida["acc"][nombre] = acc.d
            salida["eventos"][nombre] = ev
            if nombre == "completo":
                cache["P"] = P
                cache["pts_det"] = r.pts_det[:n]
                for k, v in r.feats.items():
                    if isinstance(v, np.ndarray):
                        cache["f_" + k] = v[:n]
                for var in agarres:
                    c2 = Config.desde_dict(d)
                    c2.agarre = var
                    if var == "sencillo":
                        ev2 = AG.eventos_sencillo(P, 30.0, obj2d, solo_agarre=True)
                    else:
                        ev2, _ = AG.detectar_eventos(r.feats, c2, P)
                        ev2 = [e for e in ev2 if e[1] == "agarrar"]
                    a2 = Acumulador()
                    a2.agregar_eventos(ev2, real)
                    salida["acc"]["agarre_" + var] = a2.d
                    salida["dts"][var] = emparejar_eventos(ev2, real)[3]
    if dir_cache:
        os.makedirs(dir_cache, exist_ok=True)
        np.savez_compressed(os.path.join(dir_cache, f"{seq}_{cam}.npz"), J=J, Pb=Pb, obj2d=obj2d,
                            t_agarre=-1 if t_ag is None else t_ag, **cache)
    return salida


def resumir(resultados, nombre):
    acc = Acumulador()
    for r in resultados:
        if nombre in r["acc"]:
            for k, v in r["acc"][nombre].items():
                acc.d[k] += v
    return acc.resumen()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dexycb", required=True, help="carpeta de DexYCB (con 20200709-subject-01 y calibration)")
    ap.add_argument("--particion", default="prueba", choices=["prueba", "entrenamiento", "todo"])
    ap.add_argument("--camaras", default="", help="'2' = primeras 2 cámaras, o lista de seriales separada por comas")
    ap.add_argument("--max-secuencias", type=int, default=0)
    ap.add_argument("--ablacion", action="store_true", help="evalúa también el sistema sin cada etapa")
    ap.add_argument("--degradacion", default="ninguna", choices=["ninguna", "oscuro", "desenfoque", "ruido"])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--salida", default="resultados")
    args = ap.parse_args()
    from manos import silenciar_logs_nativos
    silenciar_logs_nativos()

    raiz, sujetos = DX.encontrar_sujetos(args.dexycb)
    if not sujetos:
        sys.exit(f"No encontré carpetas *subject* en {args.dexycb}")
    camaras = [c.strip() for c in args.camaras.split(",") if c.strip()]
    unidades = listar_unidades(raiz, sujetos, args.particion, camaras, args.max_secuencias)
    if not unidades:
        sys.exit("No hay secuencias para evaluar con esos filtros")

    configs = {k: v.__dict__ for k, v in (configs_ablacion().items() if args.ablacion else [("completo", Config())])}
    agarres = ["sencillo", "difuso", "svm"] if os.path.isfile(AG.RUTA_SVM) else ["sencillo", "difuso"]
    sufijo = "" if args.degradacion == "ninguna" else "_" + args.degradacion
    dir_sal = args.salida
    dir_cache = os.path.join(dir_sal, "cache" + sufijo)
    os.makedirs(dir_sal, exist_ok=True)

    tareas = [(raiz, s, q, c, configs, agarres, args.degradacion, dir_cache) for s, q, c in unidades]
    print(f"{len(tareas)} videos (secuencia x cámara), {len(configs)} configuraciones, {args.workers} procesos")
    t0 = time.time()
    resultados = []
    if args.workers > 1:
        with mp.get_context("spawn").Pool(args.workers) as pool:
            for i, r in enumerate(pool.imap_unordered(evaluar_unidad, tareas), 1):
                resultados.append(r)
                if i % 10 == 0 or i == len(tareas):
                    print(f"  {i}/{len(tareas)}  ({time.time() - t0:.0f} s)", flush=True)
    else:
        for i, t in enumerate(tareas, 1):
            resultados.append(evaluar_unidad(t))
            print(f"  {i}/{len(tareas)}  ({time.time() - t0:.0f} s)", flush=True)

    nombres = ["mediapipe"] + list(configs)
    m = {k: resumir(resultados, k) for k in nombres}
    ev = {}
    for var in agarres:
        ev[var] = resumir(resultados, "agarre_" + var)
        dts = [abs(d) for r in resultados for d in r["dts"].get(var, [])]
        ev[var]["dt_medio"] = float(np.mean(dts)) if dts else float("nan")
    sin_gt = sum(1 for r in resultados if r["t_agarre"] is None)

    info = {"videos": len(resultados), "sin_agarre_en_gt": sin_gt, "degradacion": args.degradacion,
            "particion": args.particion, "segundos": round(time.time() - t0, 1)}
    with open(os.path.join(dir_sal, f"metricas{sufijo}.json"), "w", encoding="utf-8") as f:
        json.dump({"info": info, "seguimiento": m, "agarre": ev}, f, indent=2, ensure_ascii=False)

    dir_tab = os.path.join(dir_sal, "tablas")
    os.makedirs(dir_tab, exist_ok=True)
    if args.degradacion == "ninguna":
        with open(os.path.join(dir_tab, "objetivo1.tex"), "w", encoding="utf-8") as f:
            f.write(tablas.tabla_objetivo1(m))
        with open(os.path.join(dir_tab, "agarre_dexycb.tex"), "w", encoding="utf-8") as f:
            f.write(tablas.tabla_agarre(ev))
        if args.ablacion:
            m_ab = dict(m)
            m_ab["completo"] = dict(m["completo"])
            with open(os.path.join(dir_tab, "ablacion.tex"), "w", encoding="utf-8") as f:
                f.write(tablas.tabla_ablacion(m_ab))
    # tabla de degradaciones: junta todos los metricas_*.json que existan
    md = {}
    for c in ["ninguna", "oscuro", "desenfoque", "ruido"]:
        ruta = os.path.join(dir_sal, "metricas.json" if c == "ninguna" else f"metricas_{c}.json")
        if os.path.isfile(ruta):
            with open(ruta, encoding="utf-8") as f:
                md[c] = json.load(f)["seguimiento"]
    if len(md) > 1:
        with open(os.path.join(dir_tab, "degradaciones.tex"), "w", encoding="utf-8") as f:
            f.write(tablas.tabla_degradaciones(md))

    with open(os.path.join(dir_sal, f"por_video{sufijo}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["video", "cuadros", "agarre_real", "det_mp", "det_nuestro", "pck_mp", "pck_nuestro",
                    "eventos_mp", "eventos_nuestro"])
        for r in sorted(resultados, key=lambda r: r["id"]):
            a, b = r["acc"]["mediapipe"], r["acc"].get("completo", r["acc"]["mediapipe"])
            dv = lambda x, y: round(100 * x / y, 1) if y else ""
            w.writerow([r["id"], r["n"], r["t_agarre"], dv(a["det"], a["vis"]), dv(b["det"], b["vis"]),
                        dv(a["pck_ok"], a["pck_tot"]), dv(b["pck_ok"], b["pck_tot"]),
                        r["eventos"].get("mediapipe"), r["eventos"].get("completo")])

    print("\n" + tablas.markdown(m))
    print("\nAgarre:\n" + tablas.markdown(ev))
    print(f"\nListo en {time.time() - t0:.0f} s. Resultados en {dir_sal}/")


if __name__ == "__main__":
    main()
