"""Objetivo 1: seguimiento de la mano. Junta todas las etapas y produce los 21 puntos por cuadro."""
import time

import cv2
import numpy as np

from .config import Config
from .correccion import Correccion
from .detector import DetectorMP
from .flujo import rellenar_huecos
from .fuente import Fuente
from .kalman import suavizar_puntos
from .piel import ModeloPiel, propuestas
from .preproceso import Preprocesador


def caja(p):
    return np.array([p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()], np.float32)


def tam(p):
    b = caja(p)
    return float(max(b[2] - b[0], b[3] - b[1]))


def centro(p):
    return p[[0, 5, 9, 13, 17]].mean(0)


def recortar(img, cx, cy, lado):
    """Recorte cuadrado centrado en (cx, cy); se rellena con el borde si se sale de la imagen."""
    lado = int(max(lado, 48))
    x0, y0 = int(round(cx - lado / 2)), int(round(cy - lado / 2))
    alto, ancho = img.shape[:2]
    pad = max(0, -x0, -y0, x0 + lado - ancho, y0 + lado - alto)
    if pad > 0:
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        x0 += pad
        y0 += pad
    return img[y0:y0 + lado, x0:x0 + lado], (x0 - pad, y0 - pad)


class Resultado:
    def __init__(self):
        self.pts = None          # (N,21,2) final, píxeles de la imagen original
        self.pts_det = None      # detecciones elegidas antes de relleno/suavizado
        self.fuente = None       # 0 nada, 1 detección, 2 relleno con flujo
        self.score = None
        self.eventos = []        # [(cuadro, "agarrar"/"soltar")]
        self.feats = {}
        self.fps = 30.0
        self.tam_img = (0, 0)
        self.tiempos = {}
        self.estado = None       # probabilidad de "sosteniendo" por cuadro


class Seguidor:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.corr = Correccion() if cfg.correccion else None

    def procesar(self, entrada, degradar=None, calcular_agarre=True, progreso=False):
        est = self.detectar(entrada, degradar=degradar, progreso=progreso,
                            guardar_grises=calcular_agarre and self.cfg.agarre != "sencillo")
        return self.postprocesar(est, calcular_agarre=calcular_agarre)

    def detectar(self, entrada, degradar=None, progreso=False, guardar_grises=True):
        """Primera fase: corre MediaPipe (con preproceso, ROI y piel) cuadro por cuadro."""
        cfg = self.cfg
        src = entrada if isinstance(entrada, Fuente) else Fuente(entrada)
        W, H = src.ancho, src.alto
        esc = min(1.0, cfg.lado_max / max(W, H))
        esc_lk = min(1.0, 640.0 / max(W, H))
        esc_far = min(esc_lk, cfg.lado_flujo / max(W, H))
        nuestro = cfg.roi or cfg.piel or cfg.iluminacion or cfg.flujo or cfg.kalman

        det_v = DetectorMP("video", num_manos=cfg.num_manos, conf=cfg.conf_min)
        det_i = DetectorMP("imagen", num_manos=1, conf=cfg.conf_min) if (cfg.roi or cfg.piel or cfg.iluminacion) else None
        pre = Preprocesador(cfg)
        piel = ModeloPiel()

        pts_det, scores, grises, pieles = [], [], [], []
        ult = None          # últimos puntos elegidos (coordenadas de trabajo)
        ult_t = -999
        vel = np.zeros(2)
        t_inicio = time.time()
        n_cuadros = 0
        for i, frame in src:
            n_cuadros += 1
            if degradar is not None:
                frame = degradar(frame)
            img = frame if esc == 1.0 else cv2.resize(frame, (round(W * esc), round(H * esc)), interpolation=cv2.INTER_AREA)

            # 1) MediaPipe en modo video sobre la imagen completa, sin tocar (con su seguimiento interno).
            #    Las correcciones de imagen solo se usan para rescatar cuadros donde esto falla: probamos que
            #    meter la imagen corregida en todos los cuadros le quita precisión a MediaPipe.
            manos = det_v.detectar(img, i * 1000.0 / src.fps)
            pred_c = None
            s_prev = None
            if ult is not None and i - ult_t <= cfg.max_perdidos_roi:
                s_prev = tam(ult)
                pred_c = centro(ult) + vel * (i - ult_t)
            elegida = self._elegir([(m.pts, m.score) for m in manos], pred_c, s_prev)
            mejorada = None  # versión corregida del cuadro para los rescates (se calcula solo si hace falta)

            # 2) Rescate con recorte ampliado alrededor de donde debería estar la mano
            if elegida is None and cfg.roi and det_i is not None and pred_c is not None:
                variantes = [img]
                if cfg.iluminacion:
                    mejorada = pre.forzado(img) if mejorada is None else mejorada
                    variantes.append(mejorada)
                for v in variantes:
                    r = self._detectar_recorte(det_i, pre, v, pred_c, s_prev * 1.2)
                    if r is not None and np.linalg.norm(centro(r[0]) - pred_c) < 1.5 * s_prev:
                        elegida = r
                        break

            # 3) Rescate con el cuadro completo corregido (gamma + CLAHE) en modo imagen
            if elegida is None and cfg.iluminacion and det_i is not None:
                mejorada = pre.forzado(img) if mejorada is None else mejorada
                ms = det_i.detectar(mejorada)
                if ms:
                    r = self._elegir([(m.pts, m.score) for m in ms], pred_c, s_prev)
                    if pred_c is None or np.linalg.norm(centro(r[0]) - pred_c) < 1.5 * s_prev:
                        elegida = r

            # 4) Piel: propuestas de región cuando todavía no hay mano
            if cfg.piel:
                chico = cv2.resize(img, (round(W * esc_far), round(H * esc_far)), interpolation=cv2.INTER_AREA)
                if elegida is not None and i % 3 == 0:
                    piel.actualizar(chico, elegida[0] * (esc_far / esc))
                mp_ = piel.mascara(chico)
                pieles.append(mp_)
                if elegida is None and det_i is not None:
                    pc = pred_c * (esc_far / esc) if pred_c is not None else None
                    sp = s_prev * (esc_far / esc) if s_prev is not None else None
                    fuente_img = mejorada if mejorada is not None else img
                    for bx in propuestas(mp_, pc, sp, k=2):
                        bx = bx * (esc / esc_far)
                        c = 0.5 * (bx[:2] + bx[2:])
                        sz = float(max(bx[2] - bx[0], bx[3] - bx[1]))
                        r = self._detectar_recorte(det_i, pre, fuente_img, c, sz)
                        if r is not None:
                            elegida = r
                            break
            else:
                pieles.append(None)

            # 5) Opcional: promediar con una segunda lectura en el recorte ampliado
            if elegida is not None and cfg.roi and cfg.roi_promediar and det_i is not None:
                r = self._detectar_recorte(det_i, pre, img, centro(elegida[0]), tam(elegida[0]))
                if r is not None and np.linalg.norm(r[0] - elegida[0], axis=1).mean() < 0.2 * tam(elegida[0]):
                    elegida = (0.5 * (r[0] + elegida[0]), max(r[1], elegida[1]))

            if elegida is not None:
                if ult is not None and i - ult_t <= 3:
                    vel = 0.5 * vel + 0.5 * (centro(elegida[0]) - centro(ult)) / (i - ult_t)
                else:
                    vel = np.zeros(2)
                ult, ult_t = elegida[0], i
                pts_det.append(elegida[0] / esc)
                scores.append(elegida[1])
            else:
                pts_det.append(np.full((21, 2), np.nan, np.float32))
                scores.append(0.0)

            if nuestro or guardar_grises:
                # para flujo se usa la imagen SIN CLAHE: CLAHE cambia de un cuadro a otro y el flujo lo
                # confundiría con movimiento. Si el video es oscuro se aplica después una gamma fija a todo.
                g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                grises.append(cv2.resize(g, (round(W * esc_lk), round(H * esc_lk)), interpolation=cv2.INTER_AREA))
            if progreso and n_cuadros % 100 == 0:
                print(f"  cuadro {n_cuadros}", flush=True)

        det_v.cerrar()
        if det_i is not None:
            det_i.cerrar()

        if grises and cfg.iluminacion:
            brillo = np.median([g[::4, ::4].mean() for g in grises[::5]]) / 255.0
            if brillo < 0.35:
                from .preproceso import gamma_lut
                lut = gamma_lut(float(np.clip(np.log(0.45) / np.log(max(brillo, 0.02)), 0.35, 1.0)))
                grises = [cv2.LUT(g, lut) for g in grises]

        est = {"pts_det": np.array(pts_det, np.float64).reshape(-1, 21, 2), "score": np.array(scores),
               "grises": grises, "pieles": pieles, "fps": src.fps, "tam_img": (W, H), "esc_lk": esc_lk,
               "esc_far": esc_far, "t_det": time.time() - t_inicio, "n": n_cuadros}
        return est

    def postprocesar(self, est, cfg=None, calcular_agarre=True):
        """Etapas que no necesitan volver a correr MediaPipe: corrección, relleno, Kalman y eventos.
        Se puede llamar varias veces con distintas configuraciones sobre la misma detección (ablación)."""
        cfg = cfg or self.cfg
        t0 = time.time()
        W, H = est["tam_img"]
        grises, pieles = est["grises"], est["pieles"]
        res = Resultado()
        res.fps = est["fps"]
        res.tam_img = (W, H)
        P = est["pts_det"].copy()
        res.pts_det = est["pts_det"]
        res.score = est["score"]
        fuente = np.where(np.isfinite(P).all((1, 2)), 1, 0)

        # 4) Corrección aprendida del sesgo por articulación
        if cfg.correccion:
            corr = self.corr if (self.corr is not None) else Correccion()
            if corr.lista:
                P = corr.aplicar_seq(P)
        # 5) Relleno de huecos con flujo óptico
        tiene_piel = cfg.piel and pieles and pieles[0] is not None
        if cfg.flujo and grises:
            rellenar_huecos(P, fuente, grises, est["esc_lk"], cfg, piel=pieles if tiene_piel else None)
        # 6) Kalman + RTS
        if cfg.kalman:
            tams = np.array([tam(p) if np.isfinite(p).all() else np.nan for p in P])
            P, _ = suavizar_puntos(P, fuente, tams, cfg)
        res.pts = P
        res.fuente = fuente

        # 7) Objetivo 2
        if calcular_agarre:
            from . import agarre
            if cfg.agarre != "sencillo" and grises:
                ef = est["esc_far"] / est["esc_lk"]
                gf = [cv2.resize(g, (round(g.shape[1] * ef), round(g.shape[0] * ef)), interpolation=cv2.INTER_AREA)
                      for g in grises] if ef < 0.999 else grises
                res.feats = agarre.caracteristicas(P, gf, pieles if tiene_piel else None, est["esc_far"], res.fps)
            else:
                res.feats = {"fps": res.fps}
            res.eventos, res.estado = agarre.detectar_eventos(res.feats, cfg, P)
        res.tiempos = {"deteccion_s": est["t_det"], "post_s": time.time() - t0, "cuadros": est["n"],
                       "total_s": est["t_det"] + time.time() - t0}
        return res

    @staticmethod
    def _elegir(cands, pred_c, s_prev):
        if not cands:
            return None
        if pred_c is None:
            # sin historia: la mano más grande y segura
            return max(cands, key=lambda c: c[1] + 0.002 * tam(c[0]))
        costo = [np.linalg.norm(centro(p) - pred_c) / max(s_prev, 1.0) - 0.5 * sc for p, sc in cands]
        return cands[int(np.argmin(costo))]

    def _detectar_recorte(self, det_i, pre, img, c, s):
        lado = self.cfg.margen_roi * s
        crop, (x0, y0) = recortar(img, c[0], c[1], lado)
        z = self.cfg.lado_roi / crop.shape[0]
        crop = cv2.resize(crop, (self.cfg.lado_roi, self.cfg.lado_roi),
                          interpolation=cv2.INTER_CUBIC if z > 1 else cv2.INTER_AREA)
        crop, _ = pre.recorte(crop)
        manos = det_i.detectar(crop)
        if not manos:
            return None
        cc = np.array([self.cfg.lado_roi / 2, self.cfg.lado_roi / 2])
        m = min(manos, key=lambda m: np.linalg.norm(centro(m.pts) - cc))
        return m.pts / z + np.array([x0, y0]), m.score
