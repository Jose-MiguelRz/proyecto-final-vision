"""Evalúa los 3 videos propios (buena luz, poca luz, movimiento rápido) contra MediaPipe sin cambios.

    python evaluar_videos.py --carpeta videos --salida resultados_videos

Busca en la carpeta los videos y sus anotaciones <video>_eventos.csv (hechas con anotar.py). Para cada video
escribe puntos.csv y eventos.csv de nuestro sistema (y de MediaPipe solo), el video lado a lado y una tabla con
tasa de detección, temblor y F1 de eventos (agarrar y soltar, +-5 cuadros).
"""
import argparse
import glob
import json
import os
import sys
import warnings

os.environ.setdefault("GLOG_minloglevel", "2")
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

from lado_a_lado import video_lado_a_lado  # noqa: E402
from manos import agarre as AG  # noqa: E402
from manos.config import Config, config_base_mediapipe  # noqa: E402
from manos.metricas import emparejar_eventos, f1, temblor  # noqa: E402
from manos.salida import escribir_eventos, escribir_puntos, leer_eventos  # noqa: E402
from manos.seguimiento import Seguidor  # noqa: E402

EXT = (".mp4", ".mov", ".avi", ".mkv", ".m4v", ".MP4", ".MOV")


def metricas_video(P, eventos, reales):
    hay = np.isfinite(P).all((1, 2))
    s, n = temblor(P)
    tp, fp, fn, dts = emparejar_eventos(eventos, reales)
    F, Pr, R = f1(tp, fp, fn)
    return {"deteccion": 100.0 * hay.mean(), "temblor": s / n if n else float("nan"), "f1": 100 * F,
            "precision": 100 * Pr, "recall": 100 * R, "tp": tp, "fp": fp, "fn": fn,
            "dt_medio": float(np.mean(np.abs(dts))) if dts else float("nan")}


def tabla_tex(filas):
    f = lambda x, d=1: "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"
    s = ["\\begin{table}[t]", "\\centering",
         "\\caption{Videos propios: MediaPipe / nuestro sistema. F1 de agarres y sueltas a $\\pm$5 cuadros; "
         "el de MediaPipe usa el detector sencillo. La última columna es nuestro detector con los umbrales "
         "ajustados en DexYCB.}", "\\label{tab:videos}", "\\resizebox{\\columnwidth}{!}{",
         "\\begin{tabular}{lcccc}", "\\toprule",
         "Video & Detección (\\%) & Temblor (px/c$^2$) & F1 (\\%) & F1 DexYCB (\\%) \\\\",
         "\\midrule"]
    for nombre, mp_, nos, ent in filas:
        s.append(f"{nombre} & {f(mp_['deteccion'])} / {f(nos['deteccion'])} & {f(mp_['temblor'], 2)} / "
                 f"{f(nos['temblor'], 2)} & {f(mp_['f1'])} / {f(nos['f1'])} & {f(ent['f1']) if ent else '--'} \\\\")
    s += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    return "\n".join(s)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--carpeta", default="videos", help="carpeta con los videos y sus *_eventos.csv")
    ap.add_argument("--videos", nargs="*", default=None, help="o la lista explícita de videos")
    ap.add_argument("--salida", default="resultados_videos")
    ap.add_argument("--sin-video", action="store_true", help="no generar los videos lado a lado")
    args = ap.parse_args()
    from manos import silenciar_logs_nativos
    silenciar_logs_nativos()

    videos = args.videos or sorted(p for p in glob.glob(os.path.join(args.carpeta, "*")) if p.endswith(EXT))
    if not videos:
        sys.exit(f"No encontré videos en {args.carpeta}")
    os.makedirs(args.salida, exist_ok=True)
    filas, todo = [], {}
    for v in videos:
        nombre = os.path.splitext(os.path.basename(v))[0]
        anot = os.path.splitext(v)[0] + "_eventos.csv"
        reales = leer_eventos(anot)
        if not reales:
            print(f"OJO: {nombre} no tiene anotaciones ({anot}); el F1 saldrá en cero")
        print(f"== {nombre}: MediaPipe sin cambios ...")
        rm = Seguidor(config_base_mediapipe()).procesar(v, calcular_agarre=False)
        ev_mp = AG.eventos_sencillo(rm.pts, rm.fps)
        print(f"== {nombre}: nuestro sistema ...")
        cfg = Config(params_agarre="defecto")
        seg = Seguidor(cfg)
        est = seg.detectar(v)
        rn = seg.postprocesar(est, cfg)
        d = os.path.join(args.salida, nombre)
        os.makedirs(d, exist_ok=True)
        escribir_puntos(os.path.join(d, "puntos.csv"), rn.pts)
        escribir_eventos(os.path.join(d, "eventos.csv"), rn.eventos)
        escribir_puntos(os.path.join(d, "puntos_mediapipe.csv"), rm.pts)
        escribir_eventos(os.path.join(d, "eventos_detector_sencillo.csv"), ev_mp)
        m_mp = metricas_video(rm.pts, ev_mp, reales)
        m_nos = metricas_video(rn.pts, rn.eventos, reales)
        extra = {}
        if os.path.isfile(AG.RUTA_PARAMS):
            ev_ent, _ = AG.detectar_eventos(rn.feats, Config(params_agarre="entrenados"), rn.pts)
            extra["entrenados"] = metricas_video(rn.pts, ev_ent, reales)
            escribir_eventos(os.path.join(d, "eventos_param_dexycb.csv"), ev_ent)
        if os.path.isfile(AG.RUTA_SVM):
            c2 = Config(agarre="svm")
            ev_svm, _ = AG.detectar_eventos(rn.feats, c2, rn.pts)
            extra["svm"] = metricas_video(rn.pts, ev_svm, reales)
            escribir_eventos(os.path.join(d, "eventos_svm.csv"), ev_svm)
        n = max(len(rn.pts), 1)
        todo[nombre] = {"mediapipe": m_mp, "nuestro": m_nos, **extra, "cuadros": len(rn.pts),
                        "segundos": rn.tiempos.get("total_s"),
                        "ms_mediapipe": round(1000 * rm.tiempos.get("total_s", 0) / n, 1),
                        "ms_nuestro": round(1000 * rn.tiempos.get("total_s", 0) / n, 1)}
        filas.append((nombre.replace("_", " "), m_mp, m_nos, extra.get("entrenados")))
        print(f"   detección {m_mp['deteccion']:.1f}% -> {m_nos['deteccion']:.1f}%, temblor "
              f"{m_mp['temblor']:.2f} -> {m_nos['temblor']:.2f}, F1 {m_mp['f1']:.1f}% -> {m_nos['f1']:.1f}%")
        if not args.sin_video:
            video_lado_a_lado(v, rm, rn, os.path.join(d, "lado_a_lado.mp4"), reales)
    with open(os.path.join(args.salida, "metricas_videos.json"), "w", encoding="utf-8") as f:
        json.dump(todo, f, indent=2, ensure_ascii=False)
    from manos import nombre_cpu
    with open(os.path.join(args.salida, "info.json"), "w", encoding="utf-8") as f:
        json.dump({"procesador": nombre_cpu(), "nucleos": os.cpu_count(),
                   "ms_mediapipe": round(float(np.mean([v["ms_mediapipe"] for v in todo.values()])), 1),
                   "ms_nuestro": round(float(np.mean([v["ms_nuestro"] for v in todo.values()])), 1)},
                  f, indent=2, ensure_ascii=False)
    os.makedirs(os.path.join(args.salida, "tablas"), exist_ok=True)
    with open(os.path.join(args.salida, "tablas", "videos.tex"), "w", encoding="utf-8") as f:
        f.write(tabla_tex(filas))
    print("Listo:", args.salida)


if __name__ == "__main__":
    main()
