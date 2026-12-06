# CEIA_TP_VPC_II

## Carrera de especialización en Inteligencia Artificial

### Visión por computadora II - Trabajo práctico grupal

* Tomás Abraham - tabraham@fi.uba.ar
* Federico Romero - fecheromero@gmail.com
* Ailén Muñoz - ailenmunozz@gmail.com
* Jaime Pinzón - jaripia64@gmail.com

**Problemática a resolver:** Separación de residuos.

**Dataset elegido:** 'GARBAGE CLASSIFICATION 3', en roboflow. 
**Link:** https://universe.roboflow.com/material-identification/garbage-classification-3/dataset/2

La solución a implementar buscará resolver la detección de objetos y clasificación de ellos en las categorías que propone el dataset. Estas son:

* Plástico.
* Cartón.
* Metal.
* Vidrio.
* Papel.
* Biodegradable.

## Cómo trabajamos

Las reglas de trabajo del equipo (tickets, ramas, PR, bitácoras y registro de métricas) están en [`AGENTS.md`](AGENTS.md). **Son obligatorias** para las personas del grupo y para los agentes que trabajen en el repo. Las tareas están en los issues y en el [Project «cv2 TP reciclaje»](https://github.com/users/fecheromero/projects/3).

## Estructura del repo

```text
.
├── .github/           Plantillas de issue y de PR, y workflows (CI y tablero)
├── AGENTS.md          Lineamientos de trabajo (obligatorios)
├── CLAUDE.md          Apunta a AGENTS.md para Claude Code
├── README.md          Este archivo
├── requirements.txt   Dependencias con versiones fijadas
├── requirements-ci.txt  Dependencias mínimas del CI
├── Makefile           make check: los checks del CI en local
├── ruff.toml          Configuración del linter
├── TP_VPC_II.ipynb    Notebook de la prueba de concepto (EDA inicial)
├── src/               Código reutilizable
├── tests/             Pruebas de lo que hay en src/
├── notebooks/         Exploración y análisis
├── configs/           Configuración de los experimentos
├── data/              Manifiestos livianos
│   └── raw/           (local, NO versionado) dataset descargado
├── results/           Métricas de las corridas
├── docs/              Backlog, bitácoras y notas
└── paper/             Fuentes del informe
```

| Carpeta | Qué va ahí |
|---|---|
| `src/` | Código reutilizable: entrenamiento, evaluación, benchmark y utilidades. Todo lo que otro script necesite importar. |
| `tests/` | Pruebas de lo que hay en `src/`. Se corren con `python -m unittest discover -s tests -v`. |
| `notebooks/` | Exploración y análisis. Sin lógica que otro script necesite importar. |
| `configs/` | Un archivo YAML por experimento, con sus hiperparámetros. Los hiperparámetros viven acá y no en el código. |
| `data/` | Solo manifiestos livianos, por ejemplo la lista de imágenes de cada partición. Las imágenes no se versionan. |
| `results/` | Un JSON por corrida de entrenamiento o evaluación, y los resúmenes por épica. De acá salen las tablas del informe. Se escriben solo con `src/utils/log_run.py`; el esquema está en [`results/README.md`](results/README.md). |
| `docs/` | Cómo se usa el tablero (`tablero.md`), bitácoras de cada épica (`bitacoras/`, con su plantilla) y notas técnicas. |
| `paper/` | Fuentes LaTeX del informe y la bibliografía. |

**Qué nunca se sube al repo:** imágenes del dataset, pesos entrenados (`*.pt`), la carpeta `runs/`, videos y claves de API. El `.gitignore` ya los excluye.

## Cómo correrlo

### 1. Requisitos

- **Python 3.11.**
- **Mac con Apple Silicon: usá un Python nativo (arm64).** Verificalo con:

  ```bash
  python3.11 -c "import platform; print(platform.machine())"
  ```

  Tiene que imprimir `arm64`. Si imprime `x86_64`, ese Python corre bajo Rosetta: pip instala una versión vieja de PyTorch que no funciona con las versiones fijadas acá, y además no se puede usar la GPU de la Mac. Instalá Python 3.11 nativo (por ejemplo con Homebrew: `brew install python@3.11`) y usá su ruta completa, `/opt/homebrew/bin/python3.11`, para crear el entorno.

### 2. Instalar las dependencias

Desde la raíz del repo:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Las versiones de `requirements.txt` están fijadas (`==`) para que todos tengamos el mismo entorno. No las cambies sin un ticket. Si hace falta una dependencia nueva, se agrega con su versión exacta en el mismo PR que la necesita.

### 3. Verificar la instalación

```bash
python -c "import torch, ultralytics; print('torch', torch.__version__, '| ultralytics', ultralytics.__version__, '| mps', torch.backends.mps.is_available())"
```

En una Mac con Apple Silicon, `mps` tiene que decir `True`. En otras máquinas dirá `False` y se entrena en CPU o con CUDA.

### 4. Obtener el dataset

El dataset **no se versiona** (pesa unos 254 MB): se baja con un script desde Roboflow.

- **Dataset:** [Garbage Classification 3](https://universe.roboflow.com/material-identification/garbage-classification-3/dataset/2), versión 2, formato YOLO11.
- **Licencia:** CC BY 4.0.
- **Qué trae:** 10.464 imágenes de 416×416 con etiquetas de *bounding boxes* para 6 clases (BIODEGRADABLE, CARDBOARD, GLASS, METAL, PAPER, PLASTIC), repartidas en train (7324), valid (2098) y test (1042).

**Pasos:**

1. Creá una cuenta gratuita en [Roboflow](https://roboflow.com) y copiá tu clave de la API (*Settings → API Keys*).
2. Guardá la clave de **una** de estas dos formas:

   - **Archivo `.env` (recomendado):** copiá la plantilla y completá la línea `ROBOFLOW_API_KEY=`.

     ```bash
     cp .env.example .env
     # editá .env y pegá tu clave después del signo =
     ```

     El `.env` está en el `.gitignore`: **nunca se sube al repo**. Dejá en el repo solo `.env.example`, que no tiene ninguna clave.
   - **Variable de entorno:** `export ROBOFLOW_API_KEY="<tu clave>"` en la terminal. Si está definida, tiene prioridad sobre el `.env`.

3. Con el entorno del paso 2 activado, corré el script desde la raíz del repo:

   ```bash
   python src/download_dataset.py
   ```

   Nunca escribas la clave en el código, en un notebook ni en un archivo versionado.

El script deja el dataset en `data/raw/garbage-classification-3-v2/` y, al terminar, **verifica** que los conteos sean los originales. Es idempotente: si el dataset ya está completo, no descarga nada. Otras opciones:

| Comando | Qué hace |
|---|---|
| `python src/download_dataset.py --verify-only` | Solo verifica la carpeta, sin descargar ni pedir la clave. |
| `python src/download_dataset.py --force` | Vuelve a descargar. Reemplaza la carpeta solo si la descarga nueva verifica. |
| `python src/download_dataset.py --dest <carpeta>` | Usa otra carpeta de destino. |

Si ya tenías el dataset descargado a mano, movelo a la ubicación del script y verificalo, sin necesidad de volver a bajarlo:

```bash
mkdir -p data/raw
mv "dataset/YOLO V11" data/raw/garbage-classification-3-v2
python src/download_dataset.py --verify-only
```

### 5. Armar el split del proyecto

No usamos la partición original de Roboflow: deja clases enteras fuera de test (ver «Nota sobre el dataset»). El split del proyecto está versionado en [`data/splits.json`](data/splits.json): 70 / 15 / 15, estratificado por clase, con semilla 42 y sin casi-duplicados repartidos entre particiones. A partir de ese manifiesto se arman las carpetas en formato YOLO:

```bash
python src/build_yolo_split.py
```

Deja el dataset en `data/processed/garbage-resplit/` (con enlaces simbólicos a `data/raw/`, no duplica las imágenes) y un `data.yaml` listo para Ultralytics. Para copiar los archivos en vez de enlazarlos (por ejemplo, para subirlos a Colab), agregá `--copy`.

El manifiesto lo genera `src/make_splits.py`. **No lo regeneres ni lo cambies sin un ticket:** cambiar el split invalida las comparaciones entre corridas. Para comprobar que el manifiesto versionado es exactamente el que produce el script:

```bash
python src/make_splits.py --check
```

### 6. Entrenar y evaluar

Cada experimento es un YAML en `configs/` y se corre con un solo comando:

```bash
python src/train.py --config configs/smoke-yolo11n.yaml
```

El script entrena sobre el split del paso 5 con semilla 42 y operaciones deterministas, evalúa el mejor checkpoint en valid y en test y registra la corrida con `log_run` en `results/<épica>/<run_id>.json` (métricas de valid arriba, las de test en `metrics.test`). Si el entrenamiento falla, la corrida queda registrada igual con `status: failed`. Los pesos y las curvas quedan en `runs/<épica>/<run_id>/`, fuera de git. Con un modelo de segmentación (`task: segment`, por ejemplo `configs/yolo11s-seg.yaml`, que entrena sobre el dataset de T3.3), las métricas de primer nivel son las de caja y las de máscara quedan en `metrics.mask` y en `metrics.test.mask`, con la misma estructura.

- **El YAML** define `epic`, `model` (por ejemplo `yolo11n.pt`), `task` (`detect` o `segment`), `notes`, opcionalmente `run_id`, `data` y `weights_url`, y en `train` cualquier argumento de entrenamiento de Ultralytics (`epochs` es obligatorio). La semilla, el split y la carpeta de salida los fija el pipeline y no se pueden pisar.
- **Dispositivo:** elige solo CUDA (Colab), MPS (Mac con Apple Silicon) o CPU, en ese orden. Se puede forzar con `train.device`.
- **Reanudar una corrida interrumpida** (por ejemplo, si la máquina se suspendió): `--resume` sigue desde `runs/<épica>/<run_id>/weights/last.pt` con los argumentos guardados en el checkpoint, y al terminar evalúa y registra igual. El JSON queda con `extra.resumed: true`.
- **Repetir una corrida** con el mismo YAML: `--run-id <otro-id>`. Un `run_id` que ya tiene JSON no se pisa.
- **Avance en pantalla:** por cada época imprime una línea `[train]` con el avance, el mAP50 de valid, lo que tardó y cuánto falta (con una hora estimada de fin). `--log-every N` la imprime cada N épocas.
- **Corridas largas en varias sesiones (Colab, o cortes del equipo):** guardá la salida fuera de la sesión con `--project-dir` (por ejemplo, una carpeta de Drive) y retomá con el mismo comando más `--resume`:

  ```bash
  python src/train.py --config configs/rtdetr-l.yaml --run-id rtdetr-l-final --project-dir /content/drive/MyDrive/vpc2/runs --resume
  ```

  Si hay un entrenamiento a medias, sigue desde la última época completa y avisa desde cuál retoma y cuánto falta; si no hay nada, arranca de cero. Una interrupción a mano (Ctrl-C) no se registra como fallida. La corrida termina en un solo JSON, con las sesiones usadas en `extra.sessions`. Una corrida retomada puede no dar exactamente los mismos números que una sin cortes (en una prueba de 4 épocas el mAP50 de valid dio 0,052 contra 0,054), así que si el resultado va al informe, aclará en la bitácora que se entrenó en varias sesiones.
- **En Colab:** lo más simple es [`notebooks/colab_train.ipynb`](notebooks/colab_train.ipynb). Clona la rama, baja el dataset, arma el mismo split, corre `train.py` y guarda `runs/` en Drive para poder retomar. Necesita dos secretos de Colab: `GH_TOKEN` (lectura del repo) y `ROBOFLOW_API_KEY`. A mano: armá el split con `--copy`, subilo y pasá su `data.yaml` con `--data /content/garbage-resplit/data.yaml`, después de corregir su línea `path:` para que apunte a la carpeta subida.

`configs/smoke-yolo11n.yaml` es una corrida corta (3 épocas sobre el 25 % de train) que sirve para probar que todo funciona; no es un experimento del informe.

### Train sobremuestreado por clase rara (T2.4)

```bash
python src/make_oversampled_split.py     # escribe data/processed/garbage-resplit-rfs/ (train.txt y data.yaml)
python src/train.py --config configs/rtdetr-l-rfs.yaml --data data/processed/garbage-resplit-rfs/data.yaml
```

Repite en el train las imágenes con clases poco frecuentes (*repeat factor sampling* con la frecuencia de instancias; semilla 42, siempre el mismo resultado) y deja la tabla de cuánto cambia el reparto de clases. No copia imágenes y no toca valid, test ni `data/splits.json`: el `split_hash` de los registros es el mismo y las corridas siguen siendo comparables con el baseline.

### Análisis de errores de un modelo entrenado

```bash
python src/error_analysis.py --weights <pesos.pt> --weights-url <enlace> --device mps   # analiza valid y escribe results/E2/analisis-errores-baseline.json
```

Cruza las detecciones con las etiquetas de **valid** (con IoU 0,5 y el umbral de confianza que maximiza el F1 global, o el que se pase con `--conf`) y registra la matriz de confusión, el recall por tamaño de objeto y por densidad de la imagen, y el AP50 por clase. Las figuras (matriz, curvas P-R, peores falsos positivos y negativos de cada clase) y la lectura están en `notebooks/analisis_errores_baseline.ipynb`; para correrlo, apuntá la variable de entorno `BASELINE_WEIGHTS` a los pesos del baseline (release `weights-t2.2`). El test no se usa: se reserva para las cifras finales.

Para analizar otro modelo, pasá `--model-name`, `--run-id` y sus pesos (la comparación del baseline con RT-DETR-L está en `notebooks/analisis_errores_comparacion_A_B.ipynb` y solo lee los dos JSON).

### 7. Abrir el notebook de la prueba de concepto

```bash
jupyter lab
```

Abrí `TP_VPC_II.ipynb` y ejecutalo de arriba abajo. El notebook lee el dataset desde `data/raw/garbage-classification-3-v2/`, así que el paso 4 tiene que estar hecho antes.

### 8. Bajar los videos de la demo

**Video de la demo:** [Ver en YouTube](https://www.youtube.com/watch?v=Gh9iLfAW5QA).

Los videos fuente de la demo no se versionan. [`data/videos.json`](data/videos.json) registra de dónde sale cada uno, con su autor, su licencia y su SHA-256, y el script los deja en `data/videos/`:

```bash
python src/download_video.py                 # baja los que falten y verifica todos
python src/download_video.py --verify-only   # solo verifica
```

El video principal de la demo es una grabación propia (`propio-repasador-20261123`, un objeto por vez sobre un repasador). No tiene URL de descarga directa: se baja a mano desde el enlace de Google Drive de su campo `source`, se guarda como `data/videos/propio-repasador-20261123.mp4` y el script verifica su hash. Los tres clips de internet (Pixabay y Pexels, con licencias libres) muestran escenas reales donde el baseline falla por cambio de dominio, y se usan para la parte de limitaciones. El campo `notes` de cada video dice qué se ve y qué detecta el baseline.

Los videos de prueba generados con IA y sus versiones procesadas están en una carpeta compartida de Drive. Con la carpeta habilitada para **cualquier persona con el enlace**, descargalos (incluidas sus subcarpetas) con:

```bash
python src/download_demo_drive.py
```

El script guarda el contenido en `data/videos/drive-demo/`, fuera de Git. Para cambiar la carpeta o el destino, usá `--url` o `--dest`. Si Drive rechaza el acceso, verificá los permisos de uso compartido; si la descarga se interrumpe, volvé a ejecutar el mismo comando para reanudarla.

### 9. Pasar el modelo por un video

```bash
python src/predict_video.py --video propio-repasador-20261123 --weights runs/E2/baseline-yolo11s/weights/best.pt \
    --speed 0.75 --margin 0.12
```

Escribe un `.mp4` anotado en `runs/video/` (o donde indique `--out`) e imprime los FPS promedio de inferencia. No abre ninguna ventana. `--video` acepta una ruta o un `id` de `data/videos.json`, y `--weights` acepta cualquier modelo de detección o segmentación de Ultralytics (con un modelo de segmentación, dibuja también las máscaras). Las opciones que más se usan:

- `--max-box-area` (0,6 por defecto): descarta las cajas que cubren más de esa fracción del cuadro. Sin este filtro, el modelo marca fondos lisos (una mesa, un repasador) como PAPER o CARDBOARD.
- **Seguimiento entre cuadros**, para que las etiquetas no parpadeen: un objeto aparece después de `--min-hits` cuadros seguidos (3), se mantiene `--hold` cuadros (8) si el modelo lo pierde y muestra la clase por mayoría de votos. `--no-track` dibuja la salida cruda.
- `--speed` (velocidad de salida; 0,75 = un 25 % más lento) y `--margin` (borde alrededor del video), para que la demo se pueda seguir.

Los FPS que se ven en el video son un promedio móvil de la inferencia y dependen de qué más esté corriendo en la máquina. Para comparar modelos se usa el benchmark común (`src/benchmark.py`).

### Comparación de modelos sobre el video de la demo (T4.6)

Las cuatro corridas se hacen sobre `data/videos/objetos-random.mp4`, en la misma máquina y con los ajustes de la demo (`imgsz` 416, confianza 0,25, filtro de caja 0,6, seguimiento, salida a 0,75x y margen 0,12). Se verifica que todas usen el mismo archivo mediante el SHA-256 registrado en cada JSON. El FPS de cada modelo incluye la inferencia del detector y, para SAM, también la inferencia de segmentación. Cada ejecución escribe su registro con `log_run` en `results/E4/`.

```bash
VIDEO=data/videos/objetos-random.mp4
BASELINE=runs/E2/baseline-yolo11s/weights/baseline-yolo11s.pt
mkdir -p runs/E3/rtdetr-l-b50/weights
gh release download weights-t3.6 -p rtdetr-l-b50.pt -D runs/E3/rtdetr-l-b50/weights
RTDETR=runs/E3/rtdetr-l-b50/weights/rtdetr-l-b50.pt
SEG=runs/E3/yolo11s-seg/weights/yolo11s-seg.pt # release weights-t3.4

python src/predict_video.py --video "$VIDEO" --weights "$BASELINE" \
    --weights-url https://github.com/tabraham1998/CEIA_TP_VPC_II/releases/download/weights-t2.2/baseline-yolo11s.pt \
    --label yolo11s \
    --run-id video-demo-yolo11s --out runs/video/demo-yolo11s.mp4 --speed 0.75 --margin 0.12
python src/predict_video.py --video "$VIDEO" --weights "$RTDETR" \
    --weights-url https://github.com/tabraham1998/CEIA_TP_VPC_II/releases/download/weights-t3.6/rtdetr-l-b50.pt \
    --label rtdetr-l \
    --run-id video-demo-rtdetr-l --out runs/video/demo-rtdetr-l.mp4 --speed 0.75 --margin 0.12
python src/predict_video.py --video "$VIDEO" --weights "$BASELINE" \
    --weights-url https://github.com/tabraham1998/CEIA_TP_VPC_II/releases/download/weights-t2.2/baseline-yolo11s.pt \
    --label yolo11s-sam-b --sam sam_b \
    --run-id video-demo-yolo11s-sam_b --out runs/video/demo-yolo11s-sam-b.mp4 --speed 0.75 --margin 0.12
python src/predict_video.py --video "$VIDEO" --weights "$SEG" \
    --weights-url https://github.com/tabraham1998/CEIA_TP_VPC_II/releases/download/weights-t3.4/yolo11s-seg.pt \
    --label yolo11s-seg \
    --run-id video-demo-yolo11s-seg --out runs/video/demo-yolo11s-seg.mp4 --speed 0.75 --margin 0.12

python src/compare_demo.py report
python src/compare_demo.py compose --clips runs/video/demo-yolo11s.mp4 runs/video/demo-rtdetr-l.mp4 \
    runs/video/demo-yolo11s-sam-b.mp4 runs/video/demo-yolo11s-seg.mp4
```

`--sam sam_b` (o `sam_l`) usa las cajas detectadas como prompts de SAM; los pesos se pueden indicar con `--sam-weights` y la resolución con `--sam-imgsz`. La tabla se genera exclusivamente desde los cuatro JSON de resultados y queda en [`docs/figuras/comparacion-demo.md`](docs/figuras/comparacion-demo.md). El video compuesto se escribe en `runs/video/comparacion-demo.mp4`, fuera de Git. El video comparativo y las salidas están en esta [carpeta de Drive](https://drive.google.com/drive/u/0/folders/1v3W1oIjRl6Oc9QUPa0z2hJAQ2UohscwG).

`predict_video.py` unifica el estilo de la demo: con un modelo de detección dibuja la caja y la clase; con uno de segmentación, solo la máscara y la clase. Abajo a la izquierda muestra un panel con el mAP50-95 de caja y de máscara en test (de `results/E3/comparacion-a.json`, T3.5) y los FPS medidos en ese video; `--no-metrics` lo quita y `--metrics-model` elige de qué modelo salen las cifras.

**Edición de la demo (T4.7).** `src/build_demo_video.py` monta la demo con el formato de la demo original (diapositiva con título, `Yolo11s` y `Yolo11s + sam-b` lado a lado y el panel de métricas). Las escenas 2 a 4 salen de los `.mp4` anotados (`<escena>-yolo11s.mp4` y `<escena>-yolo11s-seg.mp4`); la escena 2 es el video real propio. La escena 1 (objetos generados por IA) no tiene video fuente en el repo y se recorta de la demo original (`--tomas`); la música (`--audio`) no se versiona.

```bash
python src/predict_video.py --video propio-repasador-20261123 --weights <yolo11s.pt> --label yolo11s --metrics-model yolo11s --out work/propio-repasador-20261123-yolo11s.mp4
python src/predict_video.py --video propio-repasador-20261123 --weights <yolo11s-seg.pt> --label yolo11s-seg --metrics-model yolo11s-seg --out work/propio-repasador-20261123-yolo11s-seg.mp4
# lo mismo para las escenas cinta2 y cinta3 (--speed 0.75), y después:
python src/build_demo_video.py build --work work --tomas <demo-original.mp4> --audio <musica> --out runs/video/demo.mp4
```

### 10. Máscaras de segmentación con SAM (T3.1)

El dataset solo trae cajas. Las máscaras para entrenar el modelo de segmentación se generan con SAM-B, usando cada caja como indicación, y se publican en el release [`masks-t3.1`](https://github.com/tabraham1998/CEIA_TP_VPC_II/releases/tag/masks-t3.1) (`sam_b-masks-yolo-seg.zip`, 51 MB). El zip tiene las etiquetas YOLO-seg con la misma estructura que el dataset (`train/`, `valid/` y `test/`, cada una con `labels/`), más `failures.json` y `fallbacks.jsonl` con las imágenes y cajas sin máscara de SAM.

```bash
gh release download masks-t3.1 -p sam_b-masks-yolo-seg.zip -D data/processed/
unzip -q data/processed/sam_b-masks-yolo-seg.zip -d data/processed/sam_b-masks
```

Para regenerarlas (alrededor de 1 s por imagen en una Mac con MPS, unas 3 a 4 horas en total; se puede cortar y retomar):

```bash
python src/sam_masks.py --out ~/ceia_sam_masks/sam_b --device mps   # o --device 0 con CUDA
```

La corrida queda registrada en [`results/E3/sam-masks-sam_b.json`](results/E3/sam-masks-sam_b.json), con la cobertura por partición.

### 11. Validación de las máscaras (T3.2)

La calidad de las máscaras se mide con una revisión manual y chequeos automáticos. El sorteo (120 máscaras, 20 por clase, semilla 42) está versionado en `data/mask_review_sample.json`. Para revisar, se arma una página que se abre con doble clic (necesita las máscaras del release `masks-t3.1` descomprimidas en `~/ceia_sam_masks/sam_b`):

```bash
python src/mask_review.py build --out ~/ceia_mask_review/revision.html
```

Teclas: `1`/`B` buena, `2`/`P` parcial, `3`/`M` mala, `←` vuelve, `0` borra. «Exportar JSON» baja `revision-<nombre>.json`; los exportados van a `data/mask_review/`. Para calcular los porcentajes y los chequeos automáticos y registrarlos en `results/E3/validacion-mascaras.json`:

```bash
python src/mask_checks.py --review data/mask_review/revision-<nombre>.json
```

### 12. Dataset de segmentación en formato YOLO-seg (T3.3)

Arma `data/processed/garbage-seg/` con la estructura de Ultralytics (`{train,valid,test}/{images,labels}` y `data.yaml`) a partir del split de T1.3 y de las máscaras de SAM-B (release `masks-t3.1`, descomprimido en `~/ceia_sam_masks/sam_b`). Excluye las máscaras descartadas en T3.2 y saca las imágenes que se quedan sin ninguna; cuánto se excluyó queda en [`results/E3/dataset-yolo-seg.json`](results/E3/dataset-yolo-seg.json). Es determinista e idempotente.

```bash
python src/build_yolo_seg_dataset.py                       # enlaces simbólicos a las imágenes
python src/build_yolo_seg_dataset.py --copy                # o con copias (Colab, Drive)
yolo segment train data=data/processed/garbage-seg/data.yaml model=yolo11s-seg.pt imgsz=416
```

### 13. Comparación A: detección contra segmentación (T3.5)

Evalúa `yolo11s` (release `weights-t2.2`) y `yolo11s-seg` (release `weights-t3.4`) sobre el mismo valid y test del dataset de segmentación, y arma la tabla y la figura solo desde los JSON de `results/E3/`. La latencia sale de `src/benchmark.py` (ver los `run_id` `benchmark-comparacion-a-*`). El mAP de máscara se mide contra máscaras de SAM-B, no contra anotaciones manuales.

```bash
python src/compare_det_seg.py measure --baseline <yolo11s.pt> --seg <yolo11s-seg.pt>   # registra results/E3/comparacion-a.json
python src/compare_det_seg.py report                                                     # docs/figuras/comparacion-a.{md,png}
```

### 14. Imágenes externas al dataset (T4.1)

[`data/external_images.json`](data/external_images.json) lista 24 fotos de Pexels (cuatro por clase) con su URL, autor, licencia, SHA-256 (del archivo y del contenido sin metadatos), clase esperada y qué condición prueba cada una. Se bajan a `data/external/` (no versionado) y se pasan por el detector y el segmentador:

```bash
python src/download_external_images.py               # baja y verifica las imágenes
python src/external_inference.py --device mps        # registra results/E4/imagenes-externas.json
```

Usa los pesos de `weights-t2.2` y `weights-t3.4` en sus rutas por defecto (`--det-weights` y `--seg-weights` para otras). Las imágenes con las predicciones dibujadas quedan en `data/external/predicciones/` y también están en el release [`external-t4.1`](https://github.com/tabraham1998/CEIA_TP_VPC_II/releases/tag/external-t4.1). El análisis está en la bitácora de la épica 4.

## CI de consistencia

Cada PR corre el workflow **CI de consistencia** (`.github/workflows/ci.yml`): checks rápidos, sin dataset ni GPU, que mantienen el repo de acuerdo con las reglas de [`AGENTS.md`](AGENTS.md). También corre en cada push a `main`, sin los dos checks que dependen del PR.

| Check | Qué valida |
|---|---|
| `pr-meta` | La rama es `T<épica>.<n>-<slug>` (slug de 2 a 4 palabras en minúsculas), el título es `T<épica>.<n>: …` del mismo ticket, la primera línea del cuerpo es `Closes #N`, y el issue N existe, es ese ticket y tiene la etiqueta de su épica. |
| `bitacora` | Si el PR agrega o modifica JSON de `results/<épica>/` o `results/snapshots/`, también modifica `docs/bitacoras/epica-NN.md`. Con la etiqueta `cierra-epica`, la bitácora de la épica está completa: encabezado, las ocho secciones en orden y no vacías, sin `TODO` ni marcas `<…>` de la plantilla. |
| `results` | Cada JSON de `results/` cumple el esquema de `src/utils/log_run.py` (ver [`results/README.md`](results/README.md)). |
| `splits` | Si existe `data/splits.json`: ninguna imagen está en dos particiones y los conteos coinciden con los del manifiesto. |
| `higiene` | Ningún archivo versionado pesa más de 5 MB; no hay pesos (`*.pt`, `*.pth`, `*.onnx`…), `runs/`, imágenes del dataset ni `.env`; no hay claves literales en el código ni en los notebooks. Una línea que dispare un falso positivo se puede exceptuar con el comentario `# noqa: secret`. |
| `calidad` | `ruff check` y `pytest` sobre `src/` y `tests/`. |
| `requirements` | Todas las dependencias de `requirements*.txt` tienen la versión fijada con `==`, y las que se repiten tienen la misma versión. |

**Antes de abrir un PR, corré `make check`:** ejecuta los mismos checks en local. En local, `pr-meta` solo valida el nombre de la rama (el título y el cuerpo existen recién en GitHub) y `bitacora` compara contra `origin/main`; para un PR apilado, `make check BASE=<rama-base>`. Un check suelto: `python src/checks.py <check>`.

**El CI avisa, pero no bloquea el merge.** El repo es privado en el plan gratuito de GitHub, que no permite exigir checks para mergear. Por regla del equipo, un check en rojo se trata como bloqueante igual (`AGENTS.md`, sección 5).

## Nota sobre el dataset

Las etiquetas del dataset son **bounding boxes** (detección). No trae máscaras de segmentación: eso se trata en la épica 3.

La partición original agrupa las imágenes por categoría de origen y deja algunas clases sin representación (el test no tiene ninguna instancia de GLASS). Por eso usamos un split propio (paso 5), generado por `src/make_splits.py`:

- **Casi-duplicados:** Roboflow rotó y volteó cada imagen al azar al exportar, así que la detección es invariante a esas transformaciones. Un hash perceptual (pHash de 64 bits, distancia ≤ 8) propone candidatos y la correlación de píxeles (≥ 0,95, en la mejor orientación) los confirma. Cada grupo de casi-duplicados va entero a una sola partición.
- **Estratificación:** iterativa multietiqueta (Sechidis et al., 2011) sobre esos grupos, con las clases presentes en cada imagen.
- Los conteos por clase y partición están en la sección `stats` del manifiesto.
