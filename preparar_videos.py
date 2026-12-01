"""Convierte los videos del celular a MP4 H.264 a 30 fps constantes (máx. 1080p) antes de anotarlos.

Los celulares graban a veces con cuadros por segundo variables o en HEVC. Si se anota un archivo y se evalúa otro,
los números de cuadro no coinciden. Conviene convertir una vez y usar el archivo convertido para todo.

    python preparar_videos.py --entrada crudos --salida videos
"""
import argparse
import glob
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from manos.ffmpeg import ruta_ffmpeg  # noqa: E402

EXT = (".mp4", ".mov", ".avi", ".mkv", ".m4v", ".3gp")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entrada", required=True, help="carpeta con los videos tal como salieron del celular")
    ap.add_argument("--salida", default="videos")
    ap.add_argument("--alto-max", type=int, default=1080)
    args = ap.parse_args()
    ff = ruta_ffmpeg()
    if not ff:
        sys.exit("No encontré ffmpeg. Instala requirements.txt (trae imageio-ffmpeg).")
    os.makedirs(args.salida, exist_ok=True)
    videos = sorted(p for p in glob.glob(os.path.join(args.entrada, "*")) if p.lower().endswith(EXT))
    if not videos:
        sys.exit(f"No hay videos en {args.entrada}")
    for v in videos:
        nombre = os.path.splitext(os.path.basename(v))[0] + ".mp4"
        out = os.path.join(args.salida, nombre)
        vf = f"fps=30,scale=-2:'min({args.alto_max},ih)'"
        cmd = [ff, "-y", "-v", "error", "-i", v, "-vf", vf, "-c:v", "libx264", "-preset", "medium", "-crf", "20",
               "-pix_fmt", "yuv420p", "-an", out]
        print("->", out)
        if subprocess.run(cmd).returncode != 0:
            print("   falló la conversión de", v)
    print("Listo. Ahora anoten cada video con: python anotar.py --video", os.path.join(args.salida, "<video>.mp4"))


if __name__ == "__main__":
    main()
