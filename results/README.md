# Resultados

Acá queda registrada **toda** corrida de entrenamiento, evaluación, benchmark o análisis, aunque salga mal o se descarte (ver `AGENTS.md`, sección 6). Las tablas y cifras del informe salen de estos archivos: ningún número se copia a mano.

| Ruta | Qué es |
|---|---|
| `results/<épica>/<run_id>.json` | Una corrida. `<épica>` es `E1` a `E5`. |
| `results/snapshots/epica-NN.json` | Las métricas que resumen una épica, escritas al cerrarla. |

**Todos los JSON se escriben con `src/utils/log_run.py`.** No se escriben ni editan a mano: el helper completa solo el commit, el hash del split, el hardware y la fecha, valida el esquema y no escribe nada si falta un campo obligatorio.

## Cómo registrar una corrida

Desde un script de `src/` (al correr `python src/<script>.py`, `src/` ya está en el path):

```python
from utils.log_run import log_run

log_run(
    epic="E2",
    kind="train",
    run_id="baseline-yolo11n",                       # opcional: si falta, se arma con el modelo y la fecha
    config="configs/baseline-yolo11n.yaml",
    model={"name": "yolo11n", "task": "detect", "weights_url": "https://drive.google.com/..."},
    hyperparams={"epochs": 100, "imgsz": 416, "batch": 16},
    metrics={
        "map50": 0.71,
        "map50_95": 0.52,
        "per_class": {
            "BIODEGRADABLE": {"map50": 0.80, "map50_95": 0.61},
            "CARDBOARD":     {"map50": 0.75, "map50_95": 0.55},
            "GLASS":         {"map50": 0.62, "map50_95": 0.43},
            "METAL":         {"map50": 0.70, "map50_95": 0.50},
            "PAPER":         {"map50": 0.66, "map50_95": 0.47},
            "PLASTIC":       {"map50": 0.73, "map50_95": 0.54},
        },
        "latency_ms": 8.4,
        "fps": 119.0,
    },
    notes="Baseline sin tratamiento del desbalance.",
)
```

Los números del ejemplo son ilustrativos: no salen de ninguna corrida.

Desde un notebook, primero agregá `src/` al path: `sys.path.insert(0, "../src")`.

Si la corrida falla o se descarta, se registra igual con `status="failed"` o `status="discarded"` y el motivo en `notes`. En ese caso no se exigen métricas.

Para el cierre de una épica:

```python
from utils.log_run import log_snapshot

log_snapshot("E2", runs=["results/E2/baseline-yolo11n.json"], metrics={"mejor_map50_95": 0.52})
```

## Validar

```bash
python src/utils/log_run.py --validate results/
```

Devuelve 0 si todos los JSON cumplen el esquema y 1 si alguno no, con la lista de problemas de cada archivo. Es lo que corre el CI.

## Esquema de una corrida (`schema_version: 1`)

| Campo | Tipo | Obligatorio | Qué es |
|---|---|---|---|
| `schema_version` | entero | siempre | `1`. |
| `run_id` | texto | siempre | Identificador único: minúsculas, números, `.`, `_` y `-`. Es el nombre del archivo. |
| `epic` | texto | siempre | `E1` a `E5`. Es la carpeta del archivo. |
| `kind` | texto | siempre | `train`, `eval`, `benchmark` o `analysis` (por ejemplo, el EDA). |
| `status` | texto | siempre | `ok`, `failed` o `discarded`. |
| `created_at` | texto | siempre | Fecha y hora UTC, ISO 8601. Automático. |
| `notes` | texto | siempre | Comentario libre; puede estar vacío. |
| `git.commit`, `git.dirty` | texto, booleano | siempre | Commit con el que se corrió y si había cambios sin commitear. Automático. |
| `seed` | entero | siempre | Tiene que ser `42`. |
| `split_hash` | texto o null | `train` y `eval` | `sha256:…` de `data/splits.json`. Identifica la partición con la que se midió. Automático. |
| `config` | texto o null | no | Ruta al YAML de `configs/` con la configuración de la corrida. |
| `model.name` | texto | `train`, `eval`, `benchmark` | Por ejemplo `yolo11n` o `yolo11n-seg`. |
| `model.task` | texto | `train`, `eval`, `benchmark` | `detect` o `segment`. |
| `model.weights_url` | texto o null | `train`, `eval`, `benchmark` | Enlace a los pesos, que van fuera de git. `null` si no se guardaron. |
| `hyperparams` | objeto | `train` | Hiperparámetros efectivos de la corrida. |
| `metrics.map50`, `metrics.map50_95` | número entre 0 y 1 | `train` y `eval` con `status: ok` | mAP global en el conjunto evaluado. |
| `metrics.per_class.<CLASE>.map50`, `.map50_95` | número entre 0 y 1 | `train` y `eval` con `status: ok` | mAP por clase. Tienen que estar las seis clases. |
| `metrics.latency_ms`, `metrics.fps` | número mayor que 0 | `benchmark` con `status: ok` | Latencia por imagen y cuadros por segundo. |
| `metrics.*` (otras) | libre | no | Cualquier otra métrica (precisión, recall, F1, conteos del EDA…). |
| `hardware` | objeto | siempre | `platform`, `machine`, `processor`, `python`, `device` (`cuda:<GPU>`, `mps` o `cpu`) y `torch`. Automático; se puede pisar con el argumento `hardware`. |
| `extra` | objeto | no | Datos libres que no son métricas (por ejemplo, curvas de entrenamiento). |

Las clases son: `BIODEGRADABLE`, `CARDBOARD`, `GLASS`, `METAL`, `PAPER`, `PLASTIC`.

## Esquema de un snapshot

| Campo | Tipo | Qué es |
|---|---|---|
| `schema_version` | entero | `1`. |
| `epic` | texto | `E1` a `E5`. El archivo se llama `epica-NN.json` (por ejemplo, `E1` → `epica-01.json`). |
| `kind` | texto | `snapshot`. |
| `created_at`, `notes`, `git` | | Igual que en una corrida. |
| `runs` | lista de textos | Rutas a los JSON de corridas de los que salen las métricas. |
| `metrics` | objeto | Las métricas que resumen la épica. |

## Bitácora

Un PR que agrega o modifica JSON de corridas en `results/` tiene que sumar una entrada en la sección «Experimentos» de la bitácora de su épica (`docs/bitacoras/epica-NN.md`). Ver `AGENTS.md`, sección 7.
