<!--
Bitácora de la épica 4 (Demo en video). Creada por el primer PR con experimentos de la épica (T4.1, #19).
Cada PR que agregue o modifique JSON de corridas en `results/E4/` suma su entrada en «Experimentos».
El PR del último ticket de la épica (etiqueta `cierra-epica`) completa TODAS las secciones.
-->

# Épica 4 · Demo en video

**Fechas:** 29 de noviembre de 2026 a <fecha de cierre>
**PRs:** <#N del PR de T4.1, …>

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

### T4.1 · Detector y segmentador sobre imágenes externas al dataset

- **Hipótesis:** los modelos entrenados con el dataset (fotos de un solo residuo, mayormente sobre fondo liso) pierden rendimiento en fotos reales con otro encuadre, fondo o iluminación. Se espera que fallen más en fondos cargados, objetos transparentes y escenas con personas, y que el segmentador no sea mejor que el detector en ese cambio de dominio.
- **Configuración:** 24 fotos de Pexels (licencia Pexels, sin atribución obligatoria), 4 por clase, en [`data/external_images.json`](../../data/external_images.json) con su URL, autor, licencia, hash SHA-256 y una nota de qué condición prueba cada una (objeto solo sobre fondo liso, en la mano, con marca, transparente, con poca luz, deformado, escena densa, dentro de un tacho). Se bajan con `src/download_external_images.py` a `data/external/` (no versionado). Inferencia con `src/external_inference.py`: `yolo11s` (baseline, T2.2) y `yolo11s-seg` (T3.4), `imgsz` 416, `conf` 0,25 (umbral de mejor F1 del baseline en valid), MPS. Cada imagen tiene una clase esperada (la del residuo principal) y un resultado por modelo: `acierto` (la predicción de mayor confianza es de la clase esperada), `detectada` (aparece pero no es la de mayor confianza), `otra_clase` o `nada`. El resultado se calcula también sin las cajas que cubren más del 60 % de la imagen (`outcome_filtrado`), el filtro de la demo de video. Las imágenes con las predicciones dibujadas quedan en `data/external/predicciones/` (por modelo y lado a lado).
- **Resultado:** aciertos sobre 24: `yolo11s` 12 (1 detectada, 10 otra clase, 1 nada); `yolo11s-seg` 11 (2 detectadas, 10 otra clase, 1 nada). Con el filtro de cajas grandes: 11 y 10, y la mayoría de las `otra_clase` pasan a `nada`. JSON: [`imagenes-externas`](../../results/E4/imagenes-externas.json). Patrones de fallo observados en las imágenes:
  - **Cajas de imagen entera de PAPER** en fondos cargados (cocina, tacho, piso): aparecen en 8 de las 24 imágenes con `yolo11s` y en 6 con `yolo11s-seg`. Es el mismo artefacto de las etiquetas del dataset que ya se vio en la demo de video. Al filtrarlas, casi nunca aparece la clase correcta debajo: en general tapaban un fallo, no un acierto.
  - **Personas como BIODEGRADABLE:** caras, manos y guantes se predicen como orgánico (la mujer que tira la cáscara de banana, la mano con el diario, la mano con el bollo de papel). El segmentador lo hace más que el detector: predice 84 cajas BIODEGRADABLE en las 24 imágenes, contra 31 del detector.
  - **Plástico transparente o blando:** la botella de agua sobre fondo liso sale bien con los dos modelos, pero la botella aplastada se predice como PAPER, la botella sobre pasto como GLASS (detector) y el film negro como GLASS o METAL.
  - **Vidrio como METAL en el segmentador:** las botellas de gaseosa oscuras y las del tacho de reciclaje las acierta el detector (GLASS) y el segmentador las marca como METAL.
  - **Escena densa sin detecciones:** el primer plano de muchas botellas verdes no da ninguna predicción con ninguno de los dos modelos.
  - **Clase esperada ambigua:** en la caja de cereal, los dos modelos detectan los copos como BIODEGRADABLE y no la caja como CARDBOARD; no es un error claro del modelo.
  - **Donde el segmentador gana:** las latas aplastadas en montón, la lata en la mano y los restos de comida sobre el tacho de compost, que el detector tapa con una caja de imagen entera.
- **Decisión:** el análisis es cualitativo: con 4 imágenes por clase elegidas a mano, los conteos describen la muestra y no estiman una precisión, ni permiten decir que un modelo generaliza mejor que el otro. Lo que sí muestra es que los dos modelos funcionan en fotos parecidas al dataset (un objeto, fondo liso) y fallan con fondos cargados, personas en cuadro y plástico transparente. Para la demo de video (T4.3) se mantiene el filtro de cajas grandes y conviene encuadrar los residuos de cerca, sobre un fondo simple y con poca presencia de manos. El párrafo para el informe está en la sección 7.

### T4.6 · Comparación de modelos sobre `objetos-random.mp4`

- **Hipótesis:** las cuatro alternativas producen velocidades distintas en la misma entrada; SAM-B, que añade segmentación por cada caja detectada, será la más lenta.
- **Configuración:** video `objetos-random.mp4`, 155 cuadros; `imgsz` 416, `conf` 0,25, filtro de cajas grandes 0,6, seguimiento activado, salida a 0,75x con margen 0,12. Las cuatro corridas se hicieron en Windows sobre CPU con el mismo SHA-256. Registros: [`video-demo-yolo11s`](../../results/E4/video-demo-yolo11s.json), [`video-demo-rtdetr-l`](../../results/E4/video-demo-rtdetr-l.json), [`video-demo-yolo11s-sam_b`](../../results/E4/video-demo-yolo11s-sam_b.json) y [`video-demo-yolo11s-seg`](../../results/E4/video-demo-yolo11s-seg.json).
- **Resultado:** FPS promedio: `yolo11s` 13,82; RT-DETR-L 2,52; `yolo11s + SAM-B` 0,083; `yolo11s-seg` 9,96. Tabla generada desde los JSON: [`comparacion-demo.md`](../figuras/comparacion-demo.md). Video compuesto: `runs/video/comparacion-demo.mp4` (local, fuera de Git); video comparativo y salidas publicados en la [carpeta de Drive](https://drive.google.com/drive/u/0/folders/1v3W1oIjRl6Oc9QUPa0z2hJAQ2UohscwG).
- **Decisión:** la comparación se hizo con el clip corto `objetos-random.mp4`, en lugar del video propio indicado originalmente, para poder completar las cuatro corridas en este equipo CPU. Los FPS describen este clip y este hardware; no se extrapolan al video propio ni a otras máquinas.

## 5. Aspectos relevantes

<decisiones, problemas y desviaciones>

## 6. Métricas clave

<tabla con enlaces a los JSON de `results/`>

## 7. Insumos para el paper

| Resultado o decisión | Sección del paper |
|---|---|
| Imágenes externas (T4.1): aciertos por modelo y patrones de fallo | Resultados, «Imágenes externas» |

Párrafo propuesto para «Imágenes externas» (en el paper, las cifras van con macros que salen de `results/E4/imagenes-externas.json`):

> Para ver cómo se comportan los modelos fuera del dataset, se probaron 24 fotos de Pexels, cuatro por clase, elegidas para cubrir condiciones que el dataset casi no tiene: fondos cargados, objetos en la mano, objetos transparentes o deformados, poca luz y escenas densas. La predicción de mayor confianza coincidió con la clase del residuo principal en 12 de las 24 imágenes con el detector y en 11 con el segmentador. Con esta muestra, la diferencia no es significativa. Los dos modelos aciertan en las fotos parecidas a las del dataset, con un solo objeto sobre un fondo liso, y fallan de formas repetidas. En fondos cargados predicen una caja de PAPER que cubre toda la imagen, un artefacto de las etiquetas del dataset; las caras y las manos se confunden con residuos orgánicos; el plástico transparente o blando se toma por vidrio o papel; y el primer plano de muchas botellas verdes no da ninguna detección. El segmentador marca además como metal las botellas de vidrio oscuro que el detector acierta, pero resuelve mejor las latas aplastadas y los restos de comida sobre un tacho. Estos fallos indican que el dataset no alcanza para un uso en condiciones reales sin más datos de esos dominios.

## 8. Pendientes y arrastres

- Subir `data/external/predicciones/` (imágenes con las predicciones de los dos modelos) a un release para que el resto del grupo las vea sin correr la inferencia.
- Pasar el párrafo de la sección 7 a `paper/secciones/resultados.tex`, con macros, en el PR de T5.3 (#61).
