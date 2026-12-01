"""Parámetros del sistema. Cada etapa se puede apagar para la tabla de ablación."""
from dataclasses import dataclass, asdict, field
import json
import os

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR_MODELOS = os.path.join(RAIZ, "modelos")


@dataclass
class Config:
    # --- Etapas del objetivo 1 (cada una se puede quitar en la ablación) ---
    iluminacion: bool = True      # gamma adaptativa + CLAHE (tema 2.4)
    filtros: bool = True          # filtro bilateral en poca luz y realce de bordes con desenfoque (2.3, 2.5)
    roi: bool = True              # recortar y ampliar la región de la mano (2.6)
    piel: bool = True             # segmentación de piel + morfología (1.5, 3.5, 4.3-4.5)
    flujo: bool = True            # flujo óptico Lucas-Kanade para rellenar cuadros perdidos (6.5)
    kalman: bool = True           # filtro de Kalman + suavizado RTS (6.1)
    correccion: bool = True       # corrección por articulación aprendida en subject-01 (regresión ridge)

    # --- Detector de agarre (objetivo 2) ---
    agarre: str = "difuso"        # "difuso", "svm" o "sencillo"
    # "entrenados": los umbrales ajustados en DexYCB (clips de 2.4 s con un solo agarre);
    # "defecto": los elegidos a mano, que funcionan mejor en videos largos con varios agarres y sueltas
    params_agarre: str = "entrenados"

    # --- Resolución de trabajo ---
    lado_max: int = 1280          # lado mayor de la imagen que entra al detector
    lado_flujo: int = 400         # lado mayor de la imagen para flujo óptico denso

    # --- MediaPipe ---
    num_manos: int = 2            # candidatos por cuadro; luego elegimos la mano que seguimos
    conf_min: float = 0.5

    # --- ROI ---
    margen_roi: float = 2.0       # tamaño del recorte respecto a la caja de la mano
    lado_roi: int = 320           # el recorte se reescala a este tamaño (zoom)
    roi_promediar: bool = False   # además promediar cada detección con una lectura en el recorte
    max_perdidos_roi: int = 15    # cuadros seguidos sin mano en que todavía buscamos con la ROI predicha

    # --- Relleno con flujo óptico ---
    max_hueco: int = 12           # huecos más largos se dejan vacíos
    max_borde: int = 4            # extender hacia antes/después de la primera/última detección

    # --- Kalman (en unidades de tamaño de mano, se convierten a px) ---
    kalman_q: float = 0.035       # desviación de la aceleración (fracción del tamaño de mano por cuadro^2)
    kalman_r: float = 0.030       # desviación de la medición para detecciones directas
    kalman_r_flujo: float = 0.08  # desviación de la medición para puntos rellenados con flujo
    kalman_compuerta: float = 4.0 # innovaciones mayores (en sigmas) se tratan como atípicas

    # --- Agarre ---
    adelanto_agarre: int = 0      # desplazamiento fijo (cuadros) que se aplica al evento de agarre
    adelanto_suelta: int = 0

    extra: dict = field(default_factory=dict)

    def guardar(self, ruta):
        with open(ruta, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2, ensure_ascii=False)

    @staticmethod
    def desde_dict(d):
        c = Config()
        for k, v in d.items():
            if hasattr(c, k):
                setattr(c, k, v)
        return c


def config_base_mediapipe():
    """MediaPipe sin cambios: ninguna etapa nuestra."""
    return Config(iluminacion=False, filtros=False, roi=False, piel=False, flujo=False,
                  kalman=False, correccion=False, agarre="sencillo", num_manos=1,
                  lado_max=100000)


# Configuraciones para la tabla de ablación: el sistema completo y el sistema sin cada etapa.
def configs_ablacion():
    completo = Config()
    out = {"completo": completo}
    for etapa in ["iluminacion", "filtros", "roi", "piel", "flujo", "kalman", "correccion"]:
        c = Config()
        setattr(c, etapa, False)
        out["sin_" + etapa] = c
    return out
