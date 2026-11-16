# Épica 2 · Detección

**Fechas:** 2026-11-16 a <fecha de cierre>
**PRs:** <#N de T2.1, …>

## 1. Backlog comprometido vs. completado

<!-- Todos los tickets de la épica, con sus SP y cómo terminaron. Estados: ✅ Completado, 🔄 En progreso, ⏳ No iniciado (arrastre), ❌ Descartado. -->

| Ticket | SP | Estado |
|---|---|---|
| <T…> · <título> (#N) | <SP> | <estado> |

Total completado: <X>/<Y> story points.

## 2. Objetivos modificados

<!-- Del catálogo de abajo, cuáles tuvieron cambios observables en esta épica y qué cambió concretamente.
     Puede no haber ninguno (épica de infraestructura): se declara explícitamente, no se omite la sección. -->

| # | Objetivo |
|---|---|
| O1 | Detectar residuos en imágenes |
| O2 | Segmentar residuos (máscaras) |
| O3 | Comparar rendimiento: precisión y velocidad |
| O4 | Demo en video |
| O5 | Reproducibilidad (repo, dependencias, datos) |

<O#>: <qué cambió, con la evidencia>.

## 3. Objetivos no modificados

<!-- El resto del catálogo, listado completo. No hace falta explicar cada uno. -->

<O#, O#, …>

## 4. Experimentos

<!-- Una entrada por experimento, acumuladas durante la épica (cada PR que suma JSON en `results/` agrega la suya).
     Formato de cada entrada: -->

### T2.1 · Reproducibilidad del pipeline de entrenamiento

- **Hipótesis:** con la semilla 42, `deterministic=True` y el split fijo, dos corridas de `src/train.py` con el mismo YAML dan métricas equivalentes (criterio de aceptación de T2.1: diferencia de mAP50 menor a 0,01).
- **Configuración:** [`configs/smoke-yolo11n.yaml`](../../configs/smoke-yolo11n.yaml): `yolo11n.pt` preentrenado, 3 épocas sobre el 25 % de train, `imgsz` 416, lote 16, MPS (Apple M4). Split `data/splits.json`. Dos corridas con `--run-id` distinto, desde el commit 5567fc10.
- **Resultado:** las dos corridas dieron métricas idénticas en valid y en test, global y por clase (diferencia 0). JSON: [`smoke-yolo11n-a`](../../results/E2/smoke-yolo11n-a.json) y [`smoke-yolo11n-b`](../../results/E2/smoke-yolo11n-b.json). Las cifras absolutas no son informativas (3 épocas sobre un cuarto de los datos) y no van al informe. La corrida `b` figura con `git.dirty: true` solo porque el JSON de `a` todavía no estaba commiteado; el código era el mismo.
- **Decisión:** el pipeline es reproducible en MPS y queda como base para T2.2 en adelante. Queda pendiente confirmar el determinismo en CUDA (Colab) en la primera corrida que se haga ahí.

## 5. Aspectos relevantes

<!-- Se arma al cerrar la épica, a partir de los comentarios de los issues. Concreto, no genérico.
     - Decisiones técnicas y su justificación.
     - Problemas que surgieron y cómo se resolvieron.
     - Desviaciones del plan (tickets abandonados, SP reales mayores a los estimados, tareas movidas). -->

<decisiones, problemas y desviaciones>

## 6. Métricas clave

<!-- Las pocas cifras que resumen la épica, con enlace al JSON de `results/` o al snapshot `results/snapshots/epica-NN.json`. -->

| Métrica | Valor | Fuente |
|---|---|---|
| <métrica> | <valor> | <enlace al JSON> |

## 7. Insumos para el paper

<!-- Qué sección del informe alimenta cada resultado de esta épica: Metodología, Resultados, Análisis, Conclusiones. -->

| Resultado o decisión | Sección del paper |
|---|---|
| <qué> | <dónde va> |

## 8. Pendientes y arrastres

<!-- Tickets sin completar, deuda técnica detectada, cosas para atender en una épica posterior. Si no hay, escribilo. -->

<pendientes>
