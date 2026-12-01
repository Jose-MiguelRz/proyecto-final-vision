"""Corre todo el experimento en orden y deja las tablas y figuras listas para el reporte.

    python ejecutar_todo.py --dexycb D:/dexycb --videos videos

Pasos:
  1. entrenar.py              (secuencias pares de subject-01)
  2. evaluar_dexycb.py        (secuencias impares, todas las cámaras)  -> tabla objetivo 1 y agarre
  3. evaluar_dexycb.py --ablacion --camaras 2                         -> tabla de ablación
  4. evaluar_dexycb.py --degradacion oscuro / desenfoque --camaras 2  -> tabla de robustez
  5. evaluar_videos.py        (sus 3 videos con anotaciones)          -> tabla de videos + lado a lado
  6. figuras.py               -> figuras del reporte
  7. copia tablas y figuras a reporte/ y compila el PDF si hay pdflatex

Con --rapido usa pocas secuencias (para probar que todo corre antes de lanzar lo completo).
Con --continuar se salta los pasos que ya dejaron sus resultados (sirve si algo se cortó a medias).
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
import time

AQUI = os.path.dirname(os.path.abspath(__file__))


def correr(args, paso, obligatorio=True, listo=None, continuar=False):
    """Corre un paso. listo: archivo que deja el paso; con --continuar, si ya existe, el paso se salta."""
    if continuar and listo and os.path.isfile(os.path.join(AQUI, listo)):
        print(f"\n=== {paso}: ya estaba ({listo}), me lo salto", flush=True)
        return True
    print(f"\n=== {paso}: {' '.join(args)}", flush=True)
    t0 = time.time()
    r = subprocess.run([sys.executable] + args, cwd=AQUI)
    if r.returncode != 0:
        if obligatorio:
            sys.exit(f"Falló el paso '{paso}' (código {r.returncode})")
        print(f"=== OJO: falló el paso '{paso}' (código {r.returncode}); sigo con lo demás", flush=True)
        return False
    print(f"=== {paso} listo en {time.time() - t0:.0f} s", flush=True)
    return True


def hay_videos(carpeta):
    if not os.path.isdir(carpeta):
        carpeta = os.path.join(AQUI, carpeta)
    ext = (".mp4", ".mov", ".avi", ".mkv", ".m4v")
    return os.path.isdir(carpeta) and any(f.lower().endswith(ext) for f in os.listdir(carpeta))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dexycb", default=None)
    ap.add_argument("--videos", default="videos")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--rapido", action="store_true")
    ap.add_argument("--sin-entrenar", action="store_true", help="usa los modelos que ya están en modelos/")
    ap.add_argument("--solo-reporte", action="store_true", help="solo copia tablas/números y compila el reporte")
    ap.add_argument("--exportar", action="store_true",
                    help="al final arma resultados_para_claude.zip con resultados, modelos, tablas y figuras")
    ap.add_argument("--continuar", action="store_true", help="se salta los pasos que ya tienen resultados")
    args = ap.parse_args()
    if args.solo_reporte:
        actualizar_reporte()
        if args.exportar:
            exportar()
        return
    if not args.dexycb:
        sys.exit("Falta --dexycb (carpeta donde descomprimieron DexYCB)")
    w = ["--workers", str(args.workers)]
    lim = ["--max-secuencias", "6"] if args.rapido else []
    lim_ab = ["--max-secuencias", "6"] if args.rapido else ["--max-secuencias", "30"]

    c = args.continuar
    # el modelo se baja una sola vez aquí, antes de lanzar procesos en paralelo
    sys.path.insert(0, AQUI)
    from manos.detector import ruta_modelo
    ruta_modelo()
    if not args.sin_entrenar:
        correr(["entrenar.py", "--dexycb", args.dexycb] + w + lim + (["--camaras", "2"] if args.rapido else []),
               "entrenar", listo=os.path.join("modelos", "entrenamiento.json"), continuar=c)
    correr(["evaluar_dexycb.py", "--dexycb", args.dexycb, "--salida", "resultados"] + w + lim
           + (["--camaras", "2"] if args.rapido else []), "evaluación principal",
           listo=os.path.join("resultados", "metricas.json"), continuar=c)
    correr(["evaluar_dexycb.py", "--dexycb", args.dexycb, "--ablacion", "--camaras", "2",
            "--salida", "resultados_ablacion"] + w + lim_ab, "ablación",
           listo=os.path.join("resultados_ablacion", "metricas.json"), continuar=c)
    for deg in ["oscuro", "desenfoque"]:
        correr(["evaluar_dexycb.py", "--dexycb", args.dexycb, "--degradacion", deg, "--camaras", "2",
                "--salida", "resultados_ablacion"] + w + lim_ab, f"degradación {deg}",
               listo=os.path.join("resultados_ablacion", f"metricas_{deg}.json"), continuar=c)
    if hay_videos(args.videos):
        correr(["evaluar_videos.py", "--carpeta", args.videos, "--salida", "resultados_videos"], "videos propios",
               obligatorio=False)
    else:
        print(f"\n(No hay videos en '{args.videos}', me salto ese paso)")
    correr(["figuras.py", "--dexycb", args.dexycb, "--resultados", "resultados",
            "--salida", os.path.join("reporte", "figuras")], "figuras", obligatorio=False)

    actualizar_reporte()
    if args.exportar:
        exportar()
    print("\nTodo listo.")


def exportar():
    """Junta en un zip lo que salió de DexYCB (sin las cachés pesadas) para terminar el reporte en otra compu."""
    import zipfile
    destino = os.path.join(AQUI, "resultados_para_claude.zip")
    carpetas = ["resultados", "resultados_ablacion", "resultados_videos", "modelos",
                os.path.join("reporte", "tablas"), os.path.join("reporte", "figuras")]
    with zipfile.ZipFile(destino, "w", zipfile.ZIP_DEFLATED) as z:
        for c in carpetas:
            base = os.path.join(AQUI, c)
            if not os.path.isdir(base):
                continue
            for r, dirs, fs in os.walk(base):
                dirs[:] = [d for d in dirs if not d.startswith("cache")]
                for f in fs:
                    if f.endswith((".task", ".mp4")):
                        continue
                    p = os.path.join(r, f)
                    z.write(p, os.path.relpath(p, AQUI))
        num = os.path.join(AQUI, "reporte", "numeros.tex")
        if os.path.isfile(num):
            z.write(num, os.path.join("reporte", "numeros.tex"))
    print(f"\nListo para mandar: {destino} ({os.path.getsize(destino) / 2 ** 20:.1f} MB)")


def actualizar_reporte():
    """Copia tablas, escribe numeros.tex y compila el reporte."""
    import json
    sys.path.insert(0, AQUI)
    from manos import tablas
    dst = os.path.join(AQUI, "reporte", "tablas")
    os.makedirs(dst, exist_ok=True)
    fuentes = {
        "objetivo1.tex": "resultados", "agarre_dexycb.tex": "resultados",
        "ablacion.tex": "resultados_ablacion", "degradaciones.tex": "resultados_ablacion",
        "videos.tex": "resultados_videos",
    }
    for nombre, carpeta in fuentes.items():
        src = os.path.join(AQUI, carpeta, "tablas", nombre)
        if os.path.isfile(src):
            shutil.copy(src, os.path.join(dst, nombre))
            print("tabla ->", os.path.join("reporte", "tablas", nombre))
    # números para el texto
    leer = lambda r: json.load(open(r, encoding="utf-8")) if os.path.isfile(r) else None
    princ = leer(os.path.join(AQUI, "resultados", "metricas.json")) or {}
    vids = leer(os.path.join(AQUI, "resultados_videos", "metricas_videos.json"))
    ab = (leer(os.path.join(AQUI, "resultados_ablacion", "metricas.json")) or {}).get("seguimiento")
    degr = {}
    for c in ["ninguna", "oscuro", "desenfoque"]:
        r = leer(os.path.join(AQUI, "resultados_ablacion", "metricas.json" if c == "ninguna" else f"metricas_{c}.json"))
        if r:
            degr[c] = r["seguimiento"]
    info_v = leer(os.path.join(AQUI, "resultados_videos", "info.json"))
    with open(os.path.join(AQUI, "reporte", "numeros.tex"), "w", encoding="utf-8") as fh:
        fh.write(tablas.numeros_tex(princ.get("seguimiento"), princ.get("agarre"), vids, princ.get("info"),
                                    ablacion=ab, degr=degr or None, info_videos=info_v))
    # compilar
    if shutil.which("pdflatex"):
        for _ in range(2):
            subprocess.run(["pdflatex", "-interaction=nonstopmode", "reporte.tex"], cwd=os.path.join(AQUI, "reporte"),
                           stdout=subprocess.DEVNULL)
        pdf = os.path.join(AQUI, "reporte", "reporte.pdf")
        if os.path.isfile(pdf):
            print("\nPDF: reporte/reporte.pdf")
        else:
            print("\npdflatex no pudo compilar (¿falta IEEEtran?). Suban la carpeta reporte/ a Overleaf.")
    else:
        print("\nNo hay pdflatex: suban la carpeta reporte/ a Overleaf y compilen reporte.tex")


if __name__ == "__main__":
    main()
