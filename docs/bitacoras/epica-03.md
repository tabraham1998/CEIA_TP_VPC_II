<!--
Bitácora de la épica 3 (Segmentación y comparación). Creada por el primer PR con experimentos de la épica (T3.6, #18).
Cada PR que agregue o modifique JSON de corridas en `results/E3/` suma su entrada en «Experimentos».
El PR del último ticket de la épica (etiqueta `cierra-epica`) completa TODAS las secciones.
-->

# Épica 3 · Segmentación con máscaras y comparación

**Fechas:** 18 de noviembre de 2026 a <fecha de cierre>
**PRs:** #50 (T3.1), <#N del PR de T3.6, T3.2, T3.3, …>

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

### T3.1 · Piloto de generación de máscaras con SAM desde cajas

- **Hipótesis:** SAM-B puede generar polígonos para las cajas YOLO con cobertura similar a SAM-L y menor latencia en el hardware local.
- **Configuración:** `notebooks/prueba_sam_mascaras.ipynb`; semilla 42; 100 imágenes de las particiones del split del proyecto, 936 cajas, `imgsz` 1024; tres corridas por modelo en CPU, Windows, Python 3.12, PyTorch 2.15.0+cpu y Ultralytics 8.4.213. Las máscaras se exportaron fuera del repositorio. Comparación visual disponible en `notebooks/ver_mascaras_sam_desde_txt.ipynb`.
- **Resultado:** en las tres corridas exitosas de cada modelo, ambos produjeron 936 polígonos para 936 cajas (cobertura 1,0). La mediana de latencia fue 12,05 s/imagen para SAM-B y 26,43 s/imagen para SAM-L; SAM-B tardó aproximadamente un 54 % menos por imagen en este equipo y configuración. La cobertura cuenta polígonos devueltos y no mide fidelidad de los contornos. El dataset no tiene máscaras de referencia para calcular IoU o Dice. Corridas: [SAM-B 1](../../results/E3/sam-pilot-sam_b-1794963083866473500.json), [SAM-B 2](../../results/E3/sam-pilot-sam_b-1794968328061617300.json), [SAM-B 3](../../results/E3/sam-pilot-sam_b-1795046363020416900.json), [SAM-L 1](../../results/E3/sam-pilot-sam_l-1794965799077065900.json), [SAM-L 2](../../results/E3/sam-pilot-sam_l-1794970954042253900.json), [SAM-L 3](../../results/E3/sam-pilot-sam_l-1795049011453751100.json). SAM-H no pudo cargarse en las tres corridas registradas: [1](../../results/E3/sam-pilot-sam_h-1794965803710477700.json), [2](../../results/E3/sam-pilot-sam_h-1794970959054208000.json), [3](../../results/E3/sam-pilot-sam_h-1795049016700785600.json).
- **Decisión:** SAM-B es la opción preferida para continuar el piloto por su menor latencia y cobertura observada equivalente a SAM-L en esta muestra. La equivalencia de calidad visual debe asentarse luego de inspeccionar pares de máscaras en el notebook comparativo; estos resultados por sí solos no prueban que los contornos sean igual de precisos.

### T3.1 · Generación de las máscaras de todo el dataset con SAM-B

- **Hipótesis:** SAM-B, elegido en el piloto, genera una máscara por cada caja de las tres particiones con cobertura cercana al 100 %, en un tiempo razonable con GPU.
- **Configuración:** [`src/sam_masks.py`](../../src/sam_masks.py) (la lógica del piloto, pasada a script), `sam_b.pt`, `imgsz` 1024, cada caja del dataset como indicación, de a 32 cajas por llamada. Las 10.464 imágenes de `data/processed/garbage-resplit`. MPS (Apple M4, 16 GB). Si SAM devuelve una máscara vacía para una caja, se usa el rectángulo de la caja; si la cantidad de máscaras no coincide con la de cajas, la imagen no se escribe. Máscaras en el release [`masks-t3.1`](https://github.com/tabraham1998/CEIA_TP_VPC_II/releases/tag/masks-t3.1).
- **Resultado:** 74.067 polígonos para 74.090 cajas (cobertura 99,97 %): 99,96 % en train y 100 % en valid y test. Una imagen fallida (`paper1249`, train): SAM devolvió 22 máscaras para 23 cajas, así que no se puede asignar cada máscara a su caja y quedó sin etiqueta (son las 23 cajas faltantes). En 4 cajas SAM devolvió una máscara vacía (objetos diminutos) y se usó el rectángulo. Tiempo por imagen: media 1,19 s, mediana 1,00 s y p95 2,13 s; **mide solo el último tramo de la corrida (4.002 imágenes)**, porque se retomó dos veces: las imágenes densas del comienzo iban a 1,3–1,8 s. Revisión visual de 3 imágenes de test por clase: los contornos son buenos en la mayoría (vidrio, plástico, cartón y metal salen limpios); en papeles arrugados y en algunas escenas la máscara sale fragmentada, y Ultralytics une los fragmentos con segmentos finos. JSON: [`sam-masks-sam_b`](../../results/E3/sam-masks-sam_b.json).
- **Decisión:** se usan estas máscaras como pseudoetiquetas para T3.3 y T3.4. Los fragmentos unidos y las máscaras parciales son ruido de etiqueta: se revisan con más detalle en T3.2 y se declaran en el paper.
- **Problema y arreglo:** la primera corrida se trabó porque, con MPS, la memoria crecía con cada imagen hasta llenar la RAM (16 GB). Se agregó la liberación de la caché entre imágenes y el procesamiento de las cajas por tandas; la memoria quedó estable en unos 4,5 GB.

### T3.2 · Validación de la calidad de las máscaras

- **Hipótesis:** las máscaras de SAM-B, generadas desde las cajas, son buenas en la gran mayoría de los casos, y los chequeos automáticos (área contra la caja, piezas sueltas) permiten descartar las malas.
- **Configuración:** muestra de 120 máscaras, 20 por clase, semilla 42, a lo sumo una por imagen (`src/mask_review.py sample`, [`data/mask_review_sample.json`](../../data/mask_review_sample.json)): 90 de train, 16 de valid y 14 de test. Quedaron afuera las imágenes con falla o con caja de reserva. Una página HTML autocontenida mostró cada objeto con y sin la máscara y se clasificó como buena, parcial o mala ([`data/mask_review/revision-feche.json`](../../data/mask_review/revision-feche.json)). `src/mask_checks.py` midió las 74.067 máscaras del dataset (área de la máscara contra la de su caja, piezas sueltas tras una apertura de 3×3, rectángulos de reserva).
- **Resultado:** 83 buenas (69,2 %, IC 95 % 60,4 a 76,7), 23 parciales (19,2 %, 13,1 a 27,1) y 14 malas (11,7 %, 7,1 a 18,6). Por clase, con 20 máscaras cada una: CARDBOARD 90 % buenas y 0 malas; METAL 80 % y 10 %; PAPER 65 % y 25 %; PLASTIC 65 % y 5 %; BIODEGRADABLE 60 % y 10 %; GLASS 55 % y 20 %. El área de la máscara es en mediana el 68 % de la de su caja (0,68 en las 74.067; 0,73 en las buenas, 0,61 en las parciales, 0,58 en las malas). Hay 2.966 máscaras con más de una pieza (4 %), 56 rectángulos de reserva y 25 máscaras que desaparecen tras la apertura. Sobre la muestra, los chequeos separan mal: la mejor regla que no descartaba más del 10 % de las buenas atrapaba 1 de las 14 malas. JSON: [`validacion-mascaras`](../../results/E3/validacion-mascaras.json).
- **Decisión:** umbral de descarte solo para casos extremos: área menor a 0,20 o mayor a 1,30 de la caja, pieza principal con menos del 60 % del área, máscara vacía o rectángulo de reserva. Marca 1.281 máscaras (1,7 %); sobre la muestra, 2 de 120 (1 parcial y 1 mala). Con este umbral no se pueden filtrar las máscaras malas que juzgó la persona: se estima que alrededor de 1 de cada 9 (entre 1 de cada 14 y 1 de cada 5) no se detecta con medidas automáticas, así que la métrica de segmentación de T3.3 y T3.4 se interpreta con ese ruido de etiqueta.
- **Párrafo para el informe (limitaciones):** «Las máscaras de segmentación no son anotaciones humanas: se generaron con SAM-B usando como indicación las cajas del dataset. Una revisión manual de 120 máscaras (20 por clase) las clasificó en 69 % buenas, 19 % parciales y 12 % malas (IC 95 % de 7 a 19 % para las malas), con diferencias entre clases: CARDBOARD tiene la mejor calidad (90 % buenas) y GLASS la peor (55 % buenas y 20 % malas). Una máscara «buena» significa que cubre al objeto de su caja, no que todos los objetos de la imagen estén etiquetados. La revisión la hizo una sola persona, sin acuerdo entre revisores, y con 20 máscaras por clase el margen por clase es amplio. Los chequeos automáticos (área contra la caja, piezas sueltas) solo descartan casos extremos (1,7 % de las máscaras) y no distinguen de forma fiable las malas de las buenas. Por eso las métricas de segmentación se miden contra pseudoetiquetas con ruido y deben leerse como una cota aproximada, no como la precisión real sobre el contorno.»
- **Límites y desviación del ticket:** el alcance pedía al menos dos revisores; se cerró con uno (decisión del equipo, a registrar en el issue). El sorteo excluye imágenes con fallas o con rectángulos de reserva, que se cuentan aparte (56 y 25 máscaras). La regla de descarte se miró sobre la misma muestra que se revisó: es una descripción, no una validación.

### T3.3 · Dataset en formato YOLO-seg

- **Hipótesis:** con el umbral de descarte de T3.2 se arma un dataset de segmentación que Ultralytics carga sin advertencias, y descartar esas máscaras cuesta poco.
- **Configuración:** `src/build_yolo_seg_dataset.py` toma el split de T1.3 (`garbage-resplit`) y las máscaras de SAM-B del release `masks-t3.1`, quita las máscaras que marca `mask_checks.flag_reasons` y escribe `data/processed/garbage-seg/` con su `data.yaml`. Las imágenes que se quedan sin ninguna máscara, o sin etiqueta de SAM, se sacan del dataset en vez de dejarlas con la etiqueta vacía. Se verificó con `YOLODataset` de Ultralytics 8.4.213 (`task="segment"`, 416 px).
- **Resultado:** de 74.090 máscaras se excluyen 1.304 (1,8 %): 1.281 por el umbral de T3.2 (578 repartidas en piezas, 510 con área menor a 0,20 de su caja, 121 con área mayor a 1,30, 56 rectángulos de reserva y 16 sin piezas tras la apertura) y 23 de la única imagen sin etiqueta de SAM. Quedan 72.786 máscaras en 10.268 de 10.464 imágenes (se sacan 195 por quedar sin máscaras y 1 por falla): train 7.192 imágenes y 51.094 máscaras, valid 1.521 y 10.813, test 1.555 y 10.879. Por clase se pierde 5,6 % de PAPER, 3,7 % de CARDBOARD y entre 1,3 % y 1,7 % del resto. Ultralytics cargó las tres particiones con 0 etiquetas corruptas y sin advertencias, y todas las imágenes tienen segmentos. Dos corridas seguidas dan etiquetas idénticas (mismo hash). JSON: [`dataset-yolo-seg`](../../results/E3/dataset-yolo-seg.json).
- **Decisión:** este es el dataset de entrenamiento de T3.4 y T3.5. Límites: en 692 imágenes se descartó alguna máscara pero no todas, así que quedan objetos sin etiqueta dentro de imágenes que sí se usan (ruido de etiqueta); el valid y el test sufren la misma exclusión, así que las métricas de segmentación se miden sobre las máscaras que pasaron el umbral y no son comparables punto a punto con las de detección, que usan las 74.090 cajas. Las 196 imágenes que se sacan salen de los tres splits y cambian apenas sus tamaños (T1.3 los fijó en 7.335 / 1.552 / 1.577).

### T3.4 · Entrenamiento de yolo11s-seg con las máscaras de SAM-B

- **Hipótesis:** entrenar `yolo11s-seg` con las máscaras pseudoetiquetadas de T3.3 permite segmentar los residuos con una calidad usable y no empeora la detección respecto del baseline `yolo11s` (T2.2), en las mismas condiciones.
- **Configuración:** [`configs/yolo11s-seg.yaml`](../../configs/yolo11s-seg.yaml): `yolo11s-seg.pt` preentrenado en COCO, **50 épocas, igual que el baseline**, `imgsz` 416, lote 16, semilla 42, `deterministic`, dataset `garbage-seg` de T3.3 (72.786 máscaras). MPS (Apple M5 Pro), una sola sesión de 2,75 h. Pesos (mejor época, la 50) en el release [`weights-t3.4`](https://github.com/tabraham1998/CEIA_TP_VPC_II/releases/tag/weights-t3.4). `src/train.py` ahora registra además las métricas de máscara en `metrics.mask` y `metrics.test.mask`.
- **Resultado:** máscara, mAP50 y mAP50-95: valid 0,659 y 0,461; test 0,621 y 0,431 (precisión 0,710 y recall 0,568 en test). Caja en test: mAP50 0,671 y mAP50-95 0,527, contra 0,647 y 0,459 del baseline. Máscara en test por clase (mAP50-95): METAL 0,541, GLASS 0,505, PLASTIC 0,431, PAPER 0,388, BIODEGRADABLE 0,384, CARDBOARD 0,334. Caja en test por clase (mAP50-95, seg contra baseline): BIODEGRADABLE 0,461 · 0,322, CARDBOARD 0,447 · 0,448, GLASS 0,574 · 0,488, METAL 0,613 · 0,547, PAPER 0,492 · 0,468, PLASTIC 0,573 · 0,483. La mejor época fue la última y la curva seguía subiendo: +0,019 de mAP50-95 de caja en valid en las últimas 10 épocas. Curvas por época en `extra.curves`. JSON: [`yolo11s-seg`](../../results/E3/yolo11s-seg.json).
- **Decisión:** `yolo11s-seg` sirve como modelo de segmentación de partida para T3.5 y para el informe. Cuidado al interpretarlo:
  - **Caja contra baseline no es punto a punto:** valid y test del dataset de segmentación no tienen las 196 imágenes ni las 1.304 máscaras que T3.3 descartó, y las cajas se derivan de los polígonos; la mejora de caja (+0,07 de mAP50-95 en test) puede deberse en parte a ese cambio de conjunto de evaluación y no solo al modelo.
  - **Sin baseline de máscara:** no hay un valor de referencia contra el cual comparar 0,431; la métrica mide el acuerdo con máscaras de SAM-B, que tienen ruido de etiqueta (T3.2: 11,7 % malas y 19,2 % parciales en la muestra), no con máscaras manuales.
  - **No convergió:** con 50 épocas, igual que el baseline, la curva seguía mejorando; más épocas darían algo más.
  - **Una sola corrida y una sola semilla.** Además, Ultralytics subió `max_det` de 300 a 316 en valid y a 349 en test; no se verificó si el baseline tuvo el mismo ajuste.
  - **Desbalance:** sin tratar; CARDBOARD es la peor clase tanto en máscara (0,334) como en caja (0,447), y no mejora respecto del baseline.

### T3.5 · Comparación A: detección contra segmentación

- **Hipótesis:** entrenar con máscaras (`yolo11s-seg`) mejora la detección respecto del baseline `yolo11s` y cuesta algo de velocidad. Misma arquitectura base, 50 épocas, `imgsz` 416, semilla 42.
- **Configuración:** `src/compare_det_seg.py measure` evalúa los dos modelos sobre **el mismo** valid y test (dataset `garbage-seg` de T3.3, con las cajas derivadas de los polígonos), y `src/benchmark.py` mide la latencia de los dos en la misma sesión (lote de 1, 10 pasadas de *warm-up*, 100 imágenes del test con semilla 42, MPS). `report` arma la tabla y la figura solo desde los JSON: [`docs/figuras/comparacion-a.md`](../figuras/comparacion-a.md) y [`comparacion-a.png`](../figuras/comparacion-a.png). JSON: [`comparacion-a`](../../results/E3/comparacion-a.json), [`benchmark-comparacion-a-yolo11s`](../../results/E3/benchmark-comparacion-a-yolo11s.json), [`benchmark-comparacion-a-yolo11s-seg`](../../results/E3/benchmark-comparacion-a-yolo11s-seg.json).
- **Resultado:**

  | Métrica | yolo11s | yolo11s-seg |
  |---|---|---|
  | mAP50 de caja, test | 0,650 | 0,671 |
  | mAP50-95 de caja, test | 0,462 | 0,527 |
  | mAP50 / mAP50-95 de máscara, test | — | 0,621 / 0,431 |
  | Latencia mediana (p95) | 20,6 ms (21,8) | 27,4 ms (31,0) |
  | FPS | 48,5 | 36,5 |
  | Parámetros / pesos | 9,4 M / 19,2 MB | 10,1 M / 20,5 MB |

  Con el mismo conjunto de evaluación, la caja del modelo de segmentación mejora +0,021 en mAP50 y +0,065 en mAP50-95 (test; en valid +0,012 y +0,066). El baseline da 0,462 en este test contra 0,459 en el test original de T2.2, así que el cambio de conjunto casi no mueve la cifra. La mejora de mAP50-95 en test aparece en las seis clases: BIODEGRADABLE +0,101, PLASTIC +0,091, GLASS +0,076, METAL +0,069, PAPER +0,034, CARDBOARD +0,017. El costo es 6,8 ms más de latencia mediana (+33 %): unos 6,4 ms en la inferencia (la cabeza de máscara) y 0,4 ms en el postprocesado; los pesos casi no crecen (+1,3 MB).
- **Decisión:** entrenar con máscaras no empeora la detección y la mejora en mAP50-95, a cambio de un tercio más de latencia; el modelo sigue siendo en tiempo real en esta máquina (36 FPS). Cuidado al interpretarlo:
  - **El mAP de máscara se mide contra máscaras de SAM-B, no contra anotaciones manuales.** Mide cuánto reproduce el modelo lo que hizo SAM-B, que tiene ruido (T3.2: 11,7 % de malas y 19,2 % de parciales en la muestra revisada). No es la fidelidad a la forma real del objeto, y no hay baseline de máscara con que compararlo.
  - **La mejora de caja no se atribuye solo a las máscaras:** los dos modelos se evalúan contra cajas derivadas de los polígonos, que son más ajustadas que las anotadas a mano, y el modelo de segmentación se entrenó con ese mismo tipo de caja mientras el baseline se entrenó con las originales. Parte de la ganancia en mAP50-95 (que premia el ajuste de la caja) puede venir de ahí. Además el entrenamiento de segmentación usa 195 imágenes menos (sin máscaras).
  - **Una sola corrida y una sola semilla por modelo;** la diferencia de mAP50-95 (0,065) es mayor que lo que vimos por azar entre repeticiones (menos de 0,01), pero no se repitió con otras semillas.
  - **Latencia sobre MPS con lote de 1:** sirve para comparar los dos modelos en esta máquina, no como cifra absoluta (ver T3.6).

### T3.6 · Comparación B: RT-DETR-L contra el baseline YOLO11 (opcional)

- **Hipótesis:** una arquitectura de otra familia (RT-DETR, basada en transformers) puede igualar o mejorar la precisión del baseline `yolo11s` (T2.2), a costa de más latencia. La comparación pide mismo split, misma semilla y el mismo presupuesto de épocas.
- **Configuración:** [`configs/rtdetr-l-50ep.yaml`](../../configs/rtdetr-l-50ep.yaml): `rtdetr-l.pt` preentrenado en COCO (32,0 M de parámetros), **50 épocas, igual que el baseline**, `imgsz` 416, lote 16, train completo, semilla 42, `deterministic`, split `data/splits.json`. MPS (Apple M5 Pro), una sola sesión. Pesos en el release [`weights-t3.6`](https://github.com/tabraham1998/CEIA_TP_VPC_II/releases/tag/weights-t3.6) (`rtdetr-l-b50.pt`). Antes se hizo una corrida preliminar con 30 épocas ([`configs/rtdetr-l.yaml`](../../configs/rtdetr-l.yaml), 4,2 h): se conserva como dato de sensibilidad al presupuesto. Latencia con el benchmark común (`src/benchmark.py`: lote de 1, 10 pasadas de *warm-up*, 100 imágenes del test con semilla 42, `imgsz` 416), midiendo los dos modelos en esta misma máquina.
- **Resultado:** con 50 épocas en ambos, en test RT-DETR-L da mAP50 0,701 y mAP50-95 0,513, contra 0,647 y 0,459 del baseline. Mejora en las seis clases (mAP50-95 en test, RT-DETR-L contra baseline): METAL 0,605 · 0,547, PLASTIC 0,544 · 0,483, GLASS 0,535 · 0,488, CARDBOARD 0,527 · 0,448, PAPER 0,515 · 0,468, BIODEGRADABLE 0,350 · 0,322. Precisión y recall en test: 0,782 y 0,627, contra 0,740 y 0,559. La latencia es mucho peor: mediana 252,2 ms (p95 262,3 ms, 4,0 FPS) contra 21,2 ms (p95 22,0 ms, 47,2 FPS) del baseline, unas 12 veces más. La mejor época fue la 45 (mAP50-95 de valid 0,5557) y la curva ya estaba casi plana: +0,008 en las últimas 10 épocas. Corrida preliminar de 30 épocas: mAP50 0,701 y mAP50-95 0,510 en test, es decir que las 20 épocas extra aportaron menos de 0,005. Curvas por época en `extra.curves`. JSON: [`rtdetr-l-b50`](../../results/E3/rtdetr-l-b50.json), [`benchmark-rtdetr-l-b50`](../../results/E3/benchmark-rtdetr-l-b50.json), [`benchmark-yolo11s-baseline`](../../results/E3/benchmark-yolo11s-baseline.json) y la preliminar [`rtdetr-l-b`](../../results/E3/rtdetr-l-b.json) con su [`benchmark-rtdetr-l-b`](../../results/E3/benchmark-rtdetr-l-b.json).
- **Decisión:** RT-DETR-L gana en precisión con el mismo presupuesto y pierde claramente en velocidad: es el resultado de la comparación B para el informe. No se adopta como modelo principal; el trade-off queda para la discusión (O3). Cuidado al interpretarlo:
  - **Una sola corrida y una sola semilla:** la diferencia de 0,05 en mAP50-95 es mayor que la que vimos por azar entre repeticiones (menos de 0,01), pero no se repitió con otras semillas.
  - **Latencia sobre MPS con lote de 1:** los 252 ms pueden sobrestimar el costo de RT-DETR-L, porque los transformers rinden peor que las convoluciones con lotes chicos en MPS (en la validación con lote de 16 la inferencia dio unos 7 ms por imagen). Sirve para comparar los dos modelos en la misma máquina, no como cifra absoluta. La referencia de T2.5 (121 ms para `yolo11s` preentrenado) se midió en una CPU Intel y no es comparable con estas.
  - **Tamaño:** RT-DETR-L tiene 32,0 M de parámetros y `yolo11s` unos 9,4 M; parte de la ganancia puede venir de la capacidad y no de la arquitectura. No se probó un RT-DETR más chico.
  - **Desbalance:** igual que el baseline, no se trató; BIODEGRADABLE sigue siendo la peor clase (0,350).

## 5. Aspectos relevantes

<decisiones, problemas y desviaciones>

## 6. Métricas clave

<tabla con enlaces a los JSON de `results/`>

## 7. Insumos para el paper

<tabla: resultado o decisión → sección del paper>

## 8. Pendientes y arrastres

- Inspeccionar una muestra de comparaciones SAM-B/SAM-L y registrar en el issue si la calidad visual se considera comparable, indicando los casos revisados.
- Evaluar la fidelidad de máscaras con anotaciones de segmentación de referencia si se consiguen; las cajas YOLO actuales no permiten calcularla.
