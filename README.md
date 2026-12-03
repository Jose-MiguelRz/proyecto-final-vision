# Del video de celular a la demostración para robot

Seguimiento robusto de la mano y detección de agarre y suelta a partir de video de celular, en CPU.

Proyecto final de Visión Artificial (LIS4042, Universidad de las Américas Puebla, otoño 2026).
Equipo: José Miguel Ruiz Márquez, Axel Iván Arroyo Lara y Miguel Ángel García Arrieta.

![MediaPipe sin cambios contra nuestro sistema](docs/demo.gif)

*Izquierda: MediaPipe sin cambios. Derecha: nuestro sistema, con la barra de "sosteniendo". La línea de abajo
compara los eventos anotados a mano (blanco) con los detectados (verde: agarrar; amarillo: soltar).*

* Reporte (formato IEEE, 6 páginas): [docs/reporte.pdf](docs/reporte.pdf)
* Presentación: [docs/presentacion.pdf](docs/presentacion.pdf)
* Videos lado a lado completos: [docs/lado_a_lado/](docs/lado_a_lado/)
* Presentación en video: [docs/presentacionenvideo.mp4](docs/presentacionenvideo.mp4)

## Qué hace

Para que un robot aprenda una tarea viendo a una persona necesita saber dónde está la mano en cada cuadro y cuándo
agarra y suelta un objeto. MediaPipe Hands resuelve lo primero con video limpio, pero pierde la mano con poca luz,
desenfoque y oclusión, y sus puntos tiemblan de un cuadro a otro.

Este sistema usa a MediaPipe como base y solo interviene cuando falla. Recibe un video y entrega dos archivos:

* `puntos.csv`: los 21 puntos de la mano por cuadro, en el orden de MediaPipe y en píxeles de la imagen original.
* `eventos.csv`: los cuadros en que la mano agarra o suelta un objeto.

```
python correr.py --entrada video.mp4 --salida salida/
```

## Cómo funciona

```mermaid
flowchart LR
    V[Video] --> MP[MediaPipe en modo video]
    MP -->|encontró la mano| POS
    MP -->|no la encontró| R1[Recorte ampliado<br/>en la posición predicha]
    R1 -->|falla| R2[Gamma + CLAHE,<br/>bilateral, realce]
    R2 -->|falla| R3[Propuestas de piel<br/>YCrCb + morfología]
    R1 --> POS
    R2 --> POS
    R3 --> POS
    POS[Corrección aprendida<br/>por articulación] --> LK[Relleno de huecos<br/>con Lucas-Kanade]
    LK --> K[Kalman + suavizador RTS]
    K --> P[puntos.csv]
    K --> C[Señal C: ¿algo se mueve<br/>junto con la mano?]
    C --> D[Lógica difusa Sugeno<br/>+ histéresis]
    D --> E[eventos.csv]
```

| Etapa | Tema del curso | Código |
|---|---|---|
| MediaPipe en modo video sobre el cuadro sin tocar | modelo base | `manos/detector.py` |
| Rescate con recorte ampliado alrededor de la posición predicha | 2.6 | `manos/seguimiento.py` |
| Rescate con gamma adaptativa + CLAHE, filtro bilateral y realce | 2.3 a 2.5 | `manos/preproceso.py` |
| Segmentación de piel en YCrCb (modelo gaussiano aprendido en línea), apertura y cierre | 1.5, 3.5, 4.3 a 4.5 | `manos/piel.py` |
| Relleno de huecos con Lucas-Kanade de ida y vuelta | 6.5 | `manos/flujo.py` |
| Filtro de Kalman de velocidad constante + suavizador RTS | 6.1 | `manos/kalman.py` |
| Corrección del sesgo por articulación (regresión ridge en el marco de la mano) | regresión | `manos/correccion.py` |
| Señal de movimiento conjunto (prueba de hipótesis con compensación del movimiento de cámara) | 6.5 | `manos/flujo.py` |
| Clasificador de agarre: lógica difusa Sugeno con histéresis, o SVM | 5.5, 5.7 | `manos/agarre.py` |

La regla de diseño es no tocar la imagen cuando MediaPipe ya encontró la mano. Los rescates solo entran en los cuadros
donde falla.

## Resultados

### Seguimiento en DexYCB

Subject-01, 400 videos de prueba (secuencias impares, 8 cámaras). El entrenamiento usó solo las secuencias pares.

| Métrica | MediaPipe | Nuestro |
|---|---|---|
| Tasa de detección (%) | 84.8 | 90.8 |
| PCK@10 px (%) | 58.3 | 68.8 |
| Error medio (px) | 9.42 | 11.20 |
| Temblor (px/cuadro²) | 2.85 | 1.27 |

El temblor baja 55 %, casi todo por el filtro de Kalman con RTS, y el PCK sube 10.5 puntos, sobre todo por la
corrección aprendida. El error medio sube porque nuestro sistema agrega cuadros difíciles, y algunos rescates se
enganchan a otra cosa y quedan a cientos de píxeles.

Con degradaciones sintéticas, MediaPipe pierde 27.9 puntos de detección con poca luz y nuestro sistema 13.7
(73.9 % contra 48.9 %). Con desenfoque, 15.8 y 8.0 puntos (79.7 % contra 61.0 %).

### Agarres en DexYCB

F1 a ±5 cuadros.

| Detector | F1 (%) | Precisión (%) | Recall (%) |
|---|---|---|---|
| Sencillo (la mano se detiene junto al objeto) | 41.3 | 49.0 | 35.8 |
| Lógica difusa | 27.6 | 42.1 | 20.5 |
| SVM | 52.6 | 55.6 | 50.0 |

### Videos propios

Tres videos de celular pasando 5 objetos de un lado a otro, con 10 eventos anotados a mano en cada uno. Los de buena
y poca luz son la misma escena grabada dos veces sin retoques (1024×576, unos 30 fps). El de movimiento rápido es una
toma real acelerada 1.45 veces con desenfoque agregado. Valores: MediaPipe / nuestro sistema.

| Video | Detección (%) | Temblor (px/cuadro²) | F1 eventos (%) |
|---|---|---|---|
| Buena luz | 87.2 / 99.8 | 13.56 / 4.73 | 9.1 / 0.0 |
| Poca luz | 76.5 / 95.5 | 14.12 / 4.71 | 0.0 / 12.5 |
| Movimiento rápido (acelerado) | 94.2 / 100.0 | 10.17 / 3.08 | 0.0 / 47.6 |

El F1 de MediaPipe usa el detector sencillo. El nuestro usa los umbrales por defecto del detector difuso. Con los
umbrales ajustados en DexYCB el F1 promedio baja a 5.6 % y con la SVM a 4.4 %. El seguimiento mejora en los tres
videos, pero los eventos no: en la escena de buena y poca luz, que el sistema no había visto, el plumón y los lentes
no se detectan nunca y las sueltas salen antes de tiempo. El 47.6 % del video rápido es optimista, porque la regla
de la suelta se fijó viendo ese video.

En una laptop con AMD Ryzen 7 7735HS, MediaPipe sin cambios tarda 20 ms por cuadro en video de 1280×720 y el sistema
completo 64 ms (unos 16 cuadros por segundo), contando la lectura del video y el posproceso.

### Lo que no funcionó

* Excluir la piel de la señal de agarre. Sin la segmentación de piel el F1 en DexYCB sube de 25.6 a 51.3 %. La señal
  descarta los píxeles de piel, y el modelo de piel también acepta objetos de colores cálidos, así que deja fuera
  justo al objeto.
* Los umbrales y la SVM ajustados en DexYCB, que son clips de 2.4 s con un solo agarre y sin suelta. En videos largos
  los umbrales casi no disparan y la SVM marca "sosteniendo" desde el primer cuadro.
* Durante el desarrollo también descartamos: aplicar CLAHE y gamma a todos los cuadros, promediar cada detección con
  una lectura en el recorte, flujo denso de Farnebäck para la señal de agarre, flujo óptico sobre la imagen con CLAHE
  y correlación de fase para el movimiento de cámara.

Los detalles y la ablación completa están en el [reporte](docs/reporte.pdf).

## Instalación

Probado con Python 3.11, 3.12 y 3.13.

```
python -m venv .venv
.venv\Scripts\activate          # en Linux o Mac: source .venv/bin/activate
pip install -r requirements.txt
```

La primera vez que corre, el programa descarga el modelo de MediaPipe (`hand_landmarker.task`, 7.8 MB) a `modelos/`.
Sin internet, se puede copiar a mano desde
https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task

Los modelos entrenados (corrección por articulación, umbrales y SVM) ya vienen en `modelos/`.

## Uso

```
python correr.py --entrada <video o carpeta de imágenes> --salida <carpeta>
```

Escribe `puntos.csv` (`cuadro,x0,y0,...,x20,y20`, vacía si no hay mano), `eventos.csv` (`cuadro,evento`) e
`info.json` (cuadros, cuadros con mano y tiempo). Opciones:

* `--video` guarda además un video con el esqueleto dibujado.
* `--solo-mediapipe` corre MediaPipe sin cambios.
* `--sin-iluminacion`, `--sin-filtros`, `--sin-roi`, `--sin-piel`, `--sin-flujo`, `--sin-kalman`,
  `--sin-correccion` apagan una etapa.
* `--agarre auto|difuso|svm|sencillo` elige el detector de eventos. Con `auto` (por defecto) usa la SVM con los
  umbrales entrenados en DexYCB si la entrada tiene 150 cuadros o menos, como los clips de DexYCB, y la lógica difusa
  con los umbrales por defecto en videos más largos.
* `--params-agarre auto|defecto|entrenados` permite forzar los umbrales del detector.

Video lado a lado (MediaPipe contra nuestro sistema):

```
python preparar_videos.py --entrada <carpeta con videos del celular> --salida demo
python lado_a_lado.py --entrada demo/video.mp4 --salida demo/lado_a_lado.mp4
```

## Reproducir los resultados

1. Descargar de https://dex-ycb.github.io `20200709-subject-01.tar.gz` (12 GB) y `calibration.tar.gz`, y
   descomprimir ambos en la misma carpeta. DexYCB no viene en este repositorio (licencia CC BY-NC 4.0).
2. Correr todo:

```
python ejecutar_todo.py --dexycb C:\dexycb
```

Entrena con las secuencias pares de subject-01, evalúa en las impares, hace la ablación y las pruebas con poca luz y
desenfoque, evalúa los videos de `videos/`, genera las figuras y copia las tablas a `reporte/`. Tarda unos 40 minutos
en una laptop de 8 núcleos. Con `--rapido` corre una versión corta para probar, y con `--continuar` retoma una
corrida que se cortó.

Pasos sueltos:

* `python entrenar.py --dexycb C:\dexycb`
* `python evaluar_dexycb.py --dexycb C:\dexycb [--ablacion] [--camaras 2] [--degradacion oscuro|desenfoque]`
* `python evaluar_videos.py --carpeta videos`
* `python figuras.py --dexycb C:\dexycb`
* `python anotar.py --video videos/1_buena_luz.mp4` para anotar eventos a mano (`g` agarrar, `s` soltar).

### Cómo medimos

* Agarre real en DexYCB: primer cuadro desde el que el objeto se mueve más de 5 mm o gira más de 3° durante tres
  cuadros seguidos.
* Tasa de detección: cuadros con mano anotada en los que entregamos puntos.
* PCK@10 px: puntos a 10 px o menos de la anotación; un cuadro sin salida cuenta como 21 fallas.
* Temblor: aceleración media de los puntos, ‖p(t+1) − 2p(t) + p(t−1)‖, en px/cuadro².
* F1 de eventos: emparejamiento uno a uno del mismo tipo a ±5 cuadros. En DexYCB solo se mide agarrar.

## Estructura

```
correr.py              comando principal
manos/                 el sistema: detector, rescates, flujo, Kalman, corrección, agarre y métricas
modelos/               modelos entrenados (el de MediaPipe se descarga solo)
videos/                los 3 videos propios y sus anotaciones (*_eventos.csv)
resultados/            métricas en DexYCB
resultados_ablacion/   ablación y degradaciones
resultados_videos/     puntos y eventos de cada video propio
reporte/               reporte en LaTeX (IEEEtran), tablas y figuras
docs/                  reporte y presentación en PDF, videos lado a lado
entrenar.py            entrenamiento con las secuencias pares
evaluar_dexycb.py      evaluación, ablación y degradaciones en DexYCB
evaluar_videos.py      métricas en videos propios y videos lado a lado
ejecutar_todo.py       corre todo en orden y actualiza el reporte
anotar.py              herramienta para anotar eventos
lado_a_lado.py         video MediaPipe contra nuestro sistema
preparar_videos.py     convierte videos del celular a 30 fps constantes
figuras.py             figuras del reporte
empaquetar.py          arma el .zip de la entrega del curso
```

## Referencias principales

* F. Zhang et al., "MediaPipe Hands: On-device real-time hand tracking", arXiv:2006.10214, 2020.
* Y.-W. Chao et al., "DexYCB: A benchmark for capturing hand grasping of objects", CVPR 2021.
* B. D. Lucas y T. Kanade, "An iterative image registration technique with an application to stereo vision",
  IJCAI 1981.
* H. E. Rauch, F. Tung y C. T. Striebel, "Maximum likelihood estimates of linear dynamic systems", AIAA Journal, 1965.
* T. Takagi y M. Sugeno, "Fuzzy identification of systems and its applications to modeling and control", IEEE
  Trans. SMC, 1985.

La lista completa está en el reporte.
