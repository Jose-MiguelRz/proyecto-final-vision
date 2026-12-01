"""Lectura de DexYCB (formato del toolkit oficial de NVIDIA) para evaluar y entrenar."""
import glob
import os

import numpy as np
import yaml


def encontrar_sujetos(raiz):
    """Acepta la carpeta raíz de DexYCB (con 20200709-subject-01/ adentro) o directamente la del sujeto."""
    raiz = os.path.abspath(raiz)
    if os.path.basename(raiz).find("subject") >= 0 and os.path.isdir(raiz):
        return os.path.dirname(raiz), [os.path.basename(raiz)]
    sujetos = sorted(d for d in os.listdir(raiz) if "subject" in d and os.path.isdir(os.path.join(raiz, d)))
    return raiz, sujetos


def secuencias(raiz, sujeto):
    d = os.path.join(raiz, sujeto)
    return sorted(s for s in os.listdir(d) if os.path.isfile(os.path.join(d, s, "meta.yml")))


def leer_meta(dir_seq):
    with open(os.path.join(dir_seq, "meta.yml"), encoding="utf-8") as f:
        return yaml.load(f, Loader=yaml.FullLoader)


def intrinsecos(raiz, serial):
    ruta = os.path.join(raiz, "calibration", "intrinsics", f"{serial}_640x480.yml")
    if not os.path.isfile(ruta):
        return None
    with open(ruta, encoding="utf-8") as f:
        d = yaml.load(f, Loader=yaml.FullLoader)
    return d["color"]


def etiquetas(dir_cam, n=None):
    """Devuelve joint_2d (N,21,2) con NaN donde no hay mano y pose_y (N, num_obj, 3, 4) con NaN si falta."""
    archivos = sorted(glob.glob(os.path.join(dir_cam, "labels_*.npz")))
    if n is not None:
        archivos = archivos[:n]
    J, Y = [], []
    for a in archivos:
        lab = np.load(a)
        j = lab["joint_2d"].reshape(21, 2).astype(np.float64)
        if np.all(j == -1):
            j[:] = np.nan
        else:
            j[(j[:, 0] == -1) & (j[:, 1] == -1)] = np.nan
        J.append(j)
        y = lab["pose_y"].astype(np.float64)
        y[np.all(y.reshape(len(y), -1) == 0, axis=1)] = np.nan
        Y.append(y)
    return np.array(J), np.array(Y)


def cuadro_agarre(pose_y, idx_obj, umbral_m=0.005, umbral_rot_deg=3.0, seguidos=3):
    """Primer cuadro en que el objeto agarrado empieza a moverse (enunciado: se obtiene de pose_y)."""
    P = pose_y[:, idx_obj]  # (N, 3, 4)
    validos = np.flatnonzero(np.isfinite(P).all((1, 2)))
    if len(validos) == 0:
        return None
    t0 = validos[0]
    R0, T0 = P[t0, :, :3], P[t0, :, 3]
    mov = np.zeros(len(P), bool)
    for t in validos:
        dT = np.linalg.norm(P[t, :, 3] - T0)
        Rr = P[t, :, :3] @ R0.T
        ang = np.degrees(np.arccos(np.clip((np.trace(Rr) - 1) / 2, -1, 1)))
        mov[t] = dT > umbral_m or ang > umbral_rot_deg
    for t in range(len(mov) - seguidos + 1):
        if mov[t:t + seguidos].all():
            return int(t)
    return None


def proyectar_objeto(pose_y, idx_obj, intr):
    """Centro del objeto agarrado proyectado a la imagen, por cuadro (para el detector sencillo)."""
    N = len(pose_y)
    out = np.full((N, 2), np.nan)
    if intr is None:
        return out
    for t in range(N):
        T = pose_y[t, idx_obj, :, 3]
        if np.isfinite(T).all() and T[2] > 1e-3:
            out[t] = [intr["fx"] * T[0] / T[2] + intr["ppx"], intr["fy"] * T[1] / T[2] + intr["ppy"]]
    return out
