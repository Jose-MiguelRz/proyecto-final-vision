"""Arma el .zip de la entrega final con lo que pide el enunciado y revisa que quepa en Blackboard (40 MB).

    python empaquetar.py --presentacion presentacion.pdf --salida entrega_final.zip

Contenido:
    codigo/        correr.py, requirements.txt, LEEME.md, paquete manos/, scripts y modelos entrenados
    reporte/       reporte.pdf (y sus fuentes .tex)
    videos/        los 3 videos propios (recomprimidos a 720p) y sus anotaciones *_eventos.csv
    salidas/       puntos.csv y eventos.csv de cada video propio
    lado_a_lado/   video(s) MediaPipe solo contra nuestro sistema
    resultados/    métricas (json) y tablas de DexYCB
    presentacion/  la presentación
"""
import argparse
import glob
import os
import shutil
import sys
import tempfile
import zipfile

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
from manos.ffmpeg import recodificar  # noqa: E402

CODIGO = ["correr.py", "requirements.txt", "README.md", "LEEME.md", "entrenar.py", "evaluar_dexycb.py", "evaluar_videos.py",
          "anotar.py", "lado_a_lado.py", "figuras.py", "ejecutar_todo.py", "preparar_videos.py", "empaquetar.py"]
LIMITE_MB = 40


def copiar_codigo(dst, con_modelo_mp):
    os.makedirs(dst, exist_ok=True)
    for f in CODIGO:
        if os.path.isfile(os.path.join(AQUI, f)):
            shutil.copy(os.path.join(AQUI, f), dst)
    shutil.copytree(os.path.join(AQUI, "manos"), os.path.join(dst, "manos"),
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    os.makedirs(os.path.join(dst, "modelos"), exist_ok=True)
    for f in glob.glob(os.path.join(AQUI, "modelos", "*")):
        if f.endswith(".task") and not con_modelo_mp:
            continue
        if os.path.isfile(f):
            shutil.copy(f, os.path.join(dst, "modelos"))


def tam_mb(carpeta):
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(carpeta) for f in fs) / 2 ** 20


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--presentacion", default=None, help="archivo de la presentación (.pdf o .pptx)")
    ap.add_argument("--videos", default="videos")
    ap.add_argument("--salida", default="entrega_final.zip")
    args = ap.parse_args()

    tmp = tempfile.mkdtemp()
    raiz = os.path.join(tmp, "entrega")
    avisos = []
    copiar_codigo(os.path.join(raiz, "codigo"), con_modelo_mp=True)

    # reporte
    rep = os.path.join(raiz, "reporte")
    os.makedirs(rep, exist_ok=True)
    pdf = os.path.join(AQUI, "reporte", "reporte.pdf")
    if os.path.isfile(pdf):
        shutil.copy(pdf, rep)
    else:
        avisos.append("No hay reporte/reporte.pdf (compílenlo en Overleaf y pónganlo ahí)")
    shutil.copytree(os.path.join(AQUI, "reporte"), os.path.join(rep, "fuente"),
                    ignore=shutil.ignore_patterns("*.aux", "*.log", "*.out", "*.pdf"))

    # videos propios recomprimidos + anotaciones
    dv = os.path.join(raiz, "videos")
    os.makedirs(dv, exist_ok=True)
    carpeta_v = args.videos if os.path.isabs(args.videos) else os.path.join(AQUI, args.videos)
    vids = sorted(p for p in glob.glob(os.path.join(carpeta_v, "*.mp4")))
    if len(vids) < 3:
        avisos.append(f"Encontré {len(vids)} videos en {carpeta_v}; el enunciado pide 3")
    for v in vids:
        out = os.path.join(dv, os.path.basename(v))
        # si ya es liviano se copia tal cual, para que sea exactamente el video con el que se evaluó
        if os.path.getsize(v) <= 8 * 2 ** 20 or not recodificar(v, out, alto_max=720, crf=28):
            shutil.copy(v, out)
        an = os.path.splitext(v)[0] + "_eventos.csv"
        if os.path.isfile(an):
            shutil.copy(an, dv)
        else:
            avisos.append(f"Falta la anotación {os.path.basename(an)}")

    # salidas y lado a lado
    rv = os.path.join(AQUI, "resultados_videos")
    ds, dl = os.path.join(raiz, "salidas"), os.path.join(raiz, "lado_a_lado")
    os.makedirs(ds, exist_ok=True)
    os.makedirs(dl, exist_ok=True)
    for d in sorted(glob.glob(os.path.join(rv, "*"))):
        if not os.path.isdir(d) or os.path.basename(d) == "tablas":
            continue
        nombre = os.path.basename(d)
        os.makedirs(os.path.join(ds, nombre), exist_ok=True)
        for f in glob.glob(os.path.join(d, "*.csv")):
            shutil.copy(f, os.path.join(ds, nombre))
        lal = os.path.join(d, "lado_a_lado.mp4")
        if os.path.isfile(lal):
            out = os.path.join(dl, f"{nombre}_lado_a_lado.mp4")
            if not recodificar(lal, out, alto_max=720, crf=24):
                shutil.copy(lal, out)
    if not os.listdir(dl):
        avisos.append("No hay videos lado a lado (corran evaluar_videos.py)")
    if os.path.isfile(os.path.join(rv, "metricas_videos.json")):
        shutil.copy(os.path.join(rv, "metricas_videos.json"), ds)

    # resultados de DexYCB (sin la cache, que pesa)
    dr = os.path.join(raiz, "resultados")
    for carpeta in ["resultados", "resultados_ablacion"]:
        src = os.path.join(AQUI, carpeta)
        if os.path.isdir(src):
            shutil.copytree(src, os.path.join(dr, carpeta), ignore=shutil.ignore_patterns("cache*"))
    if not os.path.isdir(dr):
        avisos.append("No hay resultados de DexYCB (corran ejecutar_todo.py)")

    # presentación
    if args.presentacion and os.path.isfile(args.presentacion):
        os.makedirs(os.path.join(raiz, "presentacion"), exist_ok=True)
        shutil.copy(args.presentacion, os.path.join(raiz, "presentacion"))
    else:
        avisos.append("Falta la presentación (--presentacion archivo.pdf)")

    # tamaño: si no cabe, quitar el modelo de MediaPipe (correr.py lo descarga solo)
    if tam_mb(raiz) > LIMITE_MB:
        for f in glob.glob(os.path.join(raiz, "codigo", "modelos", "*.task")):
            os.remove(f)
        avisos.append("Quité modelos/hand_landmarker.task para que quepa; correr.py lo descarga la primera vez")
    if tam_mb(raiz) > LIMITE_MB:
        for f in glob.glob(os.path.join(dl, "*.mp4")) + glob.glob(os.path.join(dv, "*.mp4")):
            tmpf = f[:-4] + "_c.mp4"
            if recodificar(f, tmpf, alto_max=480, crf=32):
                os.replace(tmpf, f)
        avisos.append("Recomprimí los videos a 480p para que quepa en 40 MB")

    salida = os.path.abspath(args.salida)
    with zipfile.ZipFile(salida, "w", zipfile.ZIP_DEFLATED) as z:
        for r, _, fs in os.walk(raiz):
            for f in fs:
                p = os.path.join(r, f)
                z.write(p, os.path.relpath(p, raiz))
    shutil.rmtree(tmp, ignore_errors=True)
    mb = os.path.getsize(salida) / 2 ** 20
    print(f"\n{salida}: {mb:.1f} MB" + ("" if mb <= LIMITE_MB else f"  (PASA de {LIMITE_MB} MB, Blackboard no lo acepta)"))
    for a in avisos:
        print("  -", a)


if __name__ == "__main__":
    main()
