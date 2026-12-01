"""Ubica ffmpeg: el del sistema o el que trae el paquete imageio-ffmpeg (sirve en Windows sin instalar nada)."""
import shutil
import subprocess


def ruta_ffmpeg():
    r = shutil.which("ffmpeg")
    if r:
        return r
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def recodificar(entrada, salida, alto_max=720, crf=26, audio=False):
    """H.264 + yuv420p (abre en cualquier reproductor y en PowerPoint). Devuelve True si funcionó."""
    ff = ruta_ffmpeg()
    if not ff:
        return False
    vf = f"scale=-2:'min({alto_max},ih)'"
    cmd = [ff, "-y", "-v", "error", "-i", entrada, "-vf", vf, "-c:v", "libx264", "-preset", "veryfast",
           "-crf", str(crf), "-pix_fmt", "yuv420p"]
    cmd += ["-c:a", "aac", "-b:a", "64k"] if audio else ["-an"]
    cmd.append(salida)
    return subprocess.run(cmd).returncode == 0
