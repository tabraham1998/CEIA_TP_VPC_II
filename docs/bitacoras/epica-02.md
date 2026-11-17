<!--
Bitácora de la épica 2 (Detección). Creada por el primer PR con experimentos de la épica (T2.5, #12).
Cada PR que agregue o modifique JSON de corridas en `results/E2/` suma su entrada en «Experimentos».
El PR del último ticket de la épica (etiqueta `cierra-epica`) completa TODAS las secciones.
-->

# Épica 2 · Detección (baseline)

**Fechas:** 16 de noviembre de 2026 a <fecha de cierre>
**PRs:** #46 (T2.5), <#N del PR de T2.1, …>

## 1. Backlog comprometido vs. completado

<!-- Se completa al cerrar la épica. -->

| Ticket | SP | Estado |
|---|---|---|
| <T…> · <título> (#N) | <SP> | <estado> |

Total completado: <X>/<Y> story points.

## 2. Objetivos modificados

| # | Objetivo |
|---|---|
| O1 | Detectar residuos en imágenes |
| O2 | Segmentar residuos (máscaras) |
| O3 | Comparar rendimiento: precisión y velocidad |
| O4 | Demo en video |
| O5 | Reproducibilidad (repo, dependencias, datos) |

<O#>: <qué cambió, con la evidencia>.

## 3. Objetivos no modificados

<O#, O#, …>

## 4. Experimentos

### T2.5 · Benchmark de latencia de referencia (yolo11s preentrenado)

- **Hipótesis:** medir `yolo11s` preentrenado (COCO, sin entrenar) con el benchmark común deja la referencia de velocidad
  contra la que se compararán los modelos entrenados; se espera que la latencia esté dominada por la inferencia y no por el
  preprocesado ni el NMS.
- **Configuración:** `configs/benchmark-yolo11s-pretrained.yaml` — `yolo11s.pt`, `imgsz` 416, lote de 1, 10 pasadas de
  *warm-up*, 100 imágenes del test del split del proyecto muestreadas con semilla 42; CPU (Intel Core i7, torch 2.15.0+cpu).
- **Resultado:** mediana 121,4 ms por imagen, p95 154,3 ms, 8,2 FPS. La inferencia explica 119,1 ms de la mediana; el
  preprocesado (1,0 ms) y el postprocesado/NMS (1,4 ms) son marginales. JSON:
  [`results/E2/benchmark-yolo11s-pretrained.json`](../../results/E2/benchmark-yolo11s-pretrained.json).
- **Decisión:** queda fijado el benchmark común (`src/benchmark.py` + ese YAML): los modelos de la comparación A se miden
  con el mismo script, muestreo y métricas. En CPU, `yolo11s` a 416 px queda lejos del tiempo real (~8 FPS), así que la
  demo en video (épica 4) va a necesitar GPU, un modelo más chico o menor resolución; se decidirá con los datos de la
  comparación A.

### T2.1 · Reproducibilidad del pipeline de entrenamiento

- **Hipótesis:** con la semilla 42, `deterministic=True` y el split fijo, dos corridas de `src/train.py` con el mismo YAML dan métricas equivalentes (criterio de aceptación de T2.1: diferencia de mAP50 menor a 0,01).
- **Configuración:** [`configs/smoke-yolo11n.yaml`](../../configs/smoke-yolo11n.yaml): `yolo11n.pt` preentrenado, 3 épocas sobre el 25 % de train, `imgsz` 416, lote 16, MPS (Apple M4). Split `data/splits.json`. Dos corridas con `--run-id` distinto, desde el commit 5567fc10.
- **Resultado:** las dos corridas dieron métricas idénticas en valid y en test, global y por clase (diferencia 0). JSON: [`smoke-yolo11n-a`](../../results/E2/smoke-yolo11n-a.json) y [`smoke-yolo11n-b`](../../results/E2/smoke-yolo11n-b.json). Las cifras absolutas no son informativas (3 épocas sobre un cuarto de los datos) y no van al informe. La corrida `b` figura con `git.dirty: true` solo porque el JSON de `a` todavía no estaba commiteado; el código era el mismo.
- **Decisión:** el pipeline es reproducible en MPS y queda como base para T2.2 en adelante. Queda pendiente confirmar el determinismo en CUDA (Colab) en la primera corrida que se haga ahí.

## 5. Aspectos relevantes

<decisiones, problemas y desviaciones>

## 6. Métricas clave

| Métrica | Valor | Fuente |
|---|---|---|
| <métrica> | <valor> | <enlace al JSON> |

## 7. Insumos para el paper

| Resultado o decisión | Sección del paper |
|---|---|
| <qué> | <dónde va> |

## 8. Pendientes y arrastres

<pendientes>
