"""Del video de celular a la demostración para robot.

Uso:
    python correr.py --entrada <video o carpeta de imágenes> --salida <carpeta>

Escribe <salida>/puntos.csv (21 puntos por cuadro, orden de MediaPipe) y <salida>/eventos.csv (agarrar/soltar).
Las opciones --sin-* apagan etapas (sirven para la tabla de ablación).
"""
import argparse
import json
import os
import sys
import warnings

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from manos import nombre_cpu  # noqa: E402
from manos.config import Config, config_base_mediapipe  # noqa: E402
from manos.salida import escribir_eventos, escribir_puntos  # noqa: E402
from manos.seguimiento import Seguidor  # noqa: E402

ETAPAS = ["iluminacion", "filtros", "roi", "piel", "flujo", "kalman", "correccion"]


def armar_config(args):
    if args.solo_mediapipe:
        return config_base_mediapipe()
    cfg = Config()
    for e in ETAPAS:
        if getattr(args, "sin_" + e):
            setattr(cfg, e, False)
    # "auto" se resuelve cuando ya se sabe cuántos cuadros tiene la entrada (ver elegir_detector)
    cfg.agarre = "difuso" if args.agarre == "auto" else args.agarre
    cfg.params_agarre = "defecto" if args.params_agarre == "auto" else args.params_agarre
    cfg.adelanto_agarre = args.adelanto_agarre
    cfg.adelanto_suelta = args.adelanto_suelta
    return cfg


CLIP_CORTO = 150  # cuadros (5 s a 30 fps); los clips de DexYCB tienen unos 72


def elegir_detector(args, n):
    """Detector de eventos para --agarre auto.

    En clips cortos de un solo agarre, como los de DexYCB, se usa la SVM con los umbrales entrenados en DexYCB, que
    es lo que mejor funcionó ahí. En videos largos con varios agarres y sueltas esos modelos no transfieren, así que
    se usa el detector difuso con los umbrales por defecto.
    """
    from manos import agarre as AG
    if args.agarre != "auto":
        return None
    corto = n <= CLIP_CORTO
    agarre = "svm" if (corto and os.path.isfile(AG.RUTA_SVM)) else "difuso"
    params = args.params_agarre if args.params_agarre != "auto" else ("entrenados" if corto else "defecto")
    return agarre, params


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entrada", required=True, help="video (.mp4, .mov, ...) o carpeta con imágenes")
    ap.add_argument("--salida", required=True, help="carpeta donde se escriben puntos.csv y eventos.csv")
    ap.add_argument("--agarre", default="auto", choices=["auto", "difuso", "svm", "sencillo"],
                    help="auto (por defecto): SVM en clips de 150 cuadros o menos, como los de DexYCB; lógica "
                         "difusa en videos más largos")
    ap.add_argument("--params-agarre", default="auto", choices=["auto", "defecto", "entrenados"],
                    help="umbrales del detector: entrenados (DexYCB, clips cortos) o defecto (videos largos)")
    ap.add_argument("--solo-mediapipe", action="store_true", help="MediaPipe sin cambios (punto de partida)")
    for e in ETAPAS:
        ap.add_argument("--sin-" + e, action="store_true", help=f"apaga la etapa '{e}'")
    ap.add_argument("--adelanto-agarre", type=int, default=0)
    ap.add_argument("--adelanto-suelta", type=int, default=0)
    ap.add_argument("--video", action="store_true", help="además guarda un video con los puntos dibujados")
    ap.add_argument("-v", "--verboso", action="store_true")
    args = ap.parse_args(argv)
    if not args.verboso:
        from manos import silenciar_logs_nativos
        silenciar_logs_nativos()

    cfg = armar_config(args)
    os.makedirs(args.salida, exist_ok=True)
    res = Seguidor(cfg).procesar(args.entrada, progreso=args.verboso)
    eleccion = None if args.solo_mediapipe else elegir_detector(args, len(res.pts))
    if eleccion and eleccion != (cfg.agarre, cfg.params_agarre):
        from manos import agarre as AG
        cfg.agarre, cfg.params_agarre = eleccion
        res.eventos, _ = AG.detectar_eventos(res.feats, cfg, res.pts)
    escribir_puntos(os.path.join(args.salida, "puntos.csv"), res.pts)
    escribir_eventos(os.path.join(args.salida, "eventos.csv"), res.eventos)

    n = len(res.pts)
    con_mano = int(sum(1 for p in res.pts if p is not None and (p == p).all()))
    info = {"cuadros": n, "cuadros_con_mano": con_mano, "eventos": len(res.eventos),
            "detector_eventos": f"{cfg.agarre} ({cfg.params_agarre})" if not args.solo_mediapipe else "sencillo",
            "segundos": round(res.tiempos.get("total_s", 0), 2), "fps_video": res.fps,
            "ms_por_cuadro": round(1000 * res.tiempos.get("total_s", 0) / max(n, 1), 1),
            "procesador": nombre_cpu(), "nucleos": os.cpu_count()}
    with open(os.path.join(args.salida, "info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    print(f"{n} cuadros, mano en {con_mano}, {len(res.eventos)} eventos, {info['segundos']} s -> {args.salida}")

    if args.video:
        from lado_a_lado import video_con_puntos
        video_con_puntos(args.entrada, res, os.path.join(args.salida, "puntos.mp4"))


if __name__ == "__main__":
    main()
