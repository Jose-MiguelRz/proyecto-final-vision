"""Seguimiento robusto de la mano y detección de agarre/suelta (proyecto final de Visión Artificial)."""
import os
import sys


def silenciar_logs_nativos():
    """MediaPipe y LiteRT escriben muchos mensajes desde C++ directo a stderr. Los mandamos a nulo, pero
    los errores de Python se siguen viendo. Con MANOS_VERBOSO=1 no se silencia nada."""
    if os.environ.get("MANOS_VERBOSO") or getattr(sys, "_manos_silenciado", False):
        return
    try:
        sys.stderr.flush()
        copia = os.dup(2)
        nulo = os.open(os.devnull, os.O_WRONLY)
        os.dup2(nulo, 2)
        os.close(nulo)
        sys.stderr = os.fdopen(copia, "w", buffering=1, encoding="utf-8", errors="replace")
        sys._manos_silenciado = True
    except Exception:
        pass


def nombre_cpu():
    """Nombre legible del procesador (para reportar tiempos)."""
    import platform
    import subprocess
    try:
        if sys.platform == "darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                  text=True).stdout.strip() or platform.machine()
        if sys.platform.startswith("win"):
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for linea in f:
                if linea.lower().startswith("model name"):
                    return linea.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()
