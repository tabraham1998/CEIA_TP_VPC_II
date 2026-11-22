<!--
Bitácora de la épica 2 (Detección). Creada por el primer PR con experimentos de la épica (T2.5, #12).
Cada PR que agregue o modifique JSON de corridas en `results/E2/` suma su entrada en «Experimentos».
El PR del último ticket de la épica (etiqueta `cierra-epica`) completa TODAS las secciones.
-->

# Épica 2 · Detección (baseline)

**Fechas:** 16 al 22 de noviembre de 2026
**PRs:** #46 (T2.5), #47 (T2.1), #48 (T2.2), #52 (T2.3), #53 (T2.4), <#N del PR de T2.6>

## 1. Backlog comprometido vs. completado

| Ticket | SP | Estado |
|---|---|---|
| T2.1 · Pipeline de entrenamiento y evaluación (#8) | 3 | ✅ Completado (PR #47) |
| T2.2 · Entrenamiento del baseline (#9) | 3 | ✅ Completado (PR #48) |
| T2.3 · Análisis de errores por clase (#10) | 3 | ✅ Completado (PR #52) |
| T2.4 · Tratamiento del desbalance (#11) | 5 | ✅ Completado (PR #53), sobre RT-DETR-L en vez de `yolo11s` (ver sección 2) |
| T2.5 · Benchmark de latencia (#12) | 3 | ✅ Completado (PR #46) |
| T2.6 · Ablación de resolución a 50 épocas (#51) | 2 | ✅ Completado (<#N del PR de T2.6>, con el cierre de esta épica) |

Total completado: 19/19 story points. El plan original de la épica eran 17 SP (T2.1 a T2.5); durante la épica se agregó T2.6 (2 SP), a partir de un comentario de @fecheromero en el PR #48.

## 2. Objetivos modificados

| # | Objetivo |
|---|---|
| O1 | Detectar residuos en imágenes |
| O2 | Segmentar residuos (máscaras) |
| O3 | Comparar rendimiento: precisión y velocidad |
| O4 | Demo en video |
| O5 | Reproducibilidad (repo, dependencias, datos) |

- **O1 (detectar):** el mejor detector de la épica no es el previsto. El plan era trabajar todo sobre `yolo11s`, pero RT-DETR-L (T3.6, opcional de la épica 3) lo supera con el mismo presupuesto: mAP50-95 en test de 0,513 contra 0,459 ([`rtdetr-l-b50`](../../results/E3/rtdetr-l-b50.json), [`baseline-yolo11s`](../../results/E2/baseline-yolo11s.json)). Por eso T2.4 probó las estrategias contra el desbalance sobre RT-DETR-L, con una tabla que incluye también el baseline (decisión comentada en #11). `yolo11s` sigue siendo el baseline y la base de la comparación A (detección contra segmentación con la misma familia).
- **O3 (comparar precisión y velocidad):** el benchmark de referencia de T2.5 se midió en CPU (121,4 ms, 8,2 FPS: [`benchmark-yolo11s-pretrained`](../../results/E2/benchmark-yolo11s-pretrained.json)). Las comparaciones entre modelos se hicieron después en una misma máquina con MPS (T3.6): `yolo11s` 21,2 ms y 47,2 FPS, RT-DETR-L 252,2 ms y 4,0 FPS ([`benchmark-yolo11s-baseline`](../../results/E3/benchmark-yolo11s-baseline.json), [`benchmark-rtdetr-l-b50`](../../results/E3/benchmark-rtdetr-l-b50.json)). La comparación precisión contra velocidad pasa a ser un resultado central: RT-DETR-L acierta más pero es unas 12 veces más lento.

## 3. Objetivos no modificados

O2 (segmentar), O4 (demo en video) y O5 (reproducibilidad). O5 se reforzó durante la épica: `src/train.py` corre cada experimento desde un YAML con semilla y operaciones deterministas fijas, y T2.1 comprobó que dos corridas iguales dan métricas idénticas.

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

### T2.2 · Baseline de detección (yolo11s preentrenado, 416 px)

- **Hipótesis:** `yolo11s` preentrenado en COCO, ajustado 50 épocas a la resolución nativa del dataset y sin tratar el desbalance, da una referencia razonable para el resto del proyecto. Se espera el peor rendimiento en las clases con menos instancias.
- **Configuración:** [`configs/baseline-yolo11s.yaml`](../../configs/baseline-yolo11s.yaml): `yolo11s.pt`, 50 épocas, `imgsz` 416, lote 16, semilla 42, `deterministic`, split `data/splits.json`. MPS (Apple M4). Pesos en el release [`weights-t2.2`](https://github.com/tabraham1998/CEIA_TP_VPC_II/releases/tag/weights-t2.2).
- **Resultado:** mAP50 0,698 y mAP50-95 0,502 en valid; **mAP50 0,647 y mAP50-95 0,459 en test**. mAP50-95 por clase en test: METAL 0,547 · GLASS 0,488 · PLASTIC 0,483 · PAPER 0,468 · CARDBOARD 0,448 · BIODEGRADABLE 0,322. Las curvas de las 50 épocas están en `extra.curves`. JSON: [`baseline-yolo11s`](../../results/E2/baseline-yolo11s.json).
- **Decisión:** queda como baseline de la épica. La hipótesis sobre el desbalance no se cumple: la clase con más instancias, BIODEGRADABLE, es la de peor mAP50-95. Sus imágenes tienen muchos objetos chicos y amontonados, así que el problema parece de localización y no de cantidad de ejemplos. Se analiza en T2.3 antes de decidir el tratamiento del desbalance en T2.4.

### T2.2 · Ablación de resolución (416 contra 640 px)

- **Hipótesis:** las imágenes del dataset son de 416×416 px, así que entrenar a 640 px solo las agranda: no debería mejorar la precisión y cuesta más cómputo.
- **Configuración:** [`configs/ablation-res416-yolo11s.yaml`](../../configs/ablation-res416-yolo11s.yaml) y [`configs/ablation-res640-yolo11s.yaml`](../../configs/ablation-res640-yolo11s.yaml): mismo modelo, semilla y split que el baseline, 15 épocas cada una para que la ablación sea corta.
- **Resultado:** en test, 416 px da mAP50 0,596 y mAP50-95 0,413; 640 px da mAP50 0,577 y mAP50-95 0,398. 640 px no mejora en ninguna métrica global y cada época tardó unas 2,5 veces más en MPS (unos 4 min contra unos 10,5 min por época según `extra.curves.time`; parte de la diferencia puede deberse a que la máquina estuvo con poca memoria durante la corrida de 640). JSON: [`ablation-res416-yolo11s`](../../results/E2/ablation-res416-yolo11s.json) y [`ablation-res640-yolo11s`](../../results/E2/ablation-res640-yolo11s.json).
- **Decisión:** se confirma 416 px para el baseline y para los experimentos siguientes. La corrida de 640 px se cortó en la época 10 por falta de memoria en la máquina y se reanudó desde su checkpoint con `--resume` (queda `extra.resumed: true` en el JSON); el resto de la configuración no cambió.

### T2.3 · Análisis de errores del baseline

- **Hipótesis:** el baseline falla sobre todo en las clases con menos instancias, y en objetos chicos y escenas densas. En T2.2 ya se había visto que la hipótesis del desbalance no se cumplía (BIODEGRADABLE, la más numerosa, es la peor en mAP50-95).
- **Configuración:** `baseline-yolo11s` (pesos del release `weights-t2.2`) sobre **valid** (1.552 imágenes, 11.015 etiquetas; el test no se usa para no sesgar decisiones), IoU 0,5 y confianza ≥ 0,25, el umbral que maximiza el F1 global (0,649). `src/error_analysis.py` y `notebooks/analisis_errores_baseline.ipynb`. El AP50 por clase de la herramienta queda a menos de 0,023 del mAP50 por clase de Ultralytics. MPS (Apple M5 Pro).
- **Resultado:** casi no hay confusión entre clases: de 4.758 etiquetas no acertadas, 4.566 (96 %) no tienen ninguna detección y solo 192 se detectaron con otra clase. El recall es 0,29 en objetos chicos, 0,57 en medianos y 0,79 en grandes; baja de 0,85 en imágenes de 1 a 3 objetos a 0,46 en imágenes de 16 o más. Esas imágenes son 146 de 1.552 (9 %) y tienen el 66 % de las etiquetas; su etiqueta mediana ocupa unos 1.500 px² contra unos 24.000 px² en el resto. El 88 % de las etiquetas de BIODEGRADABLE está en esas escenas, y PAPER y CARDBOARD, que tienen recall 0,81 y 0,84 en imágenes de 1 a 3 objetos, bajan a 0,10 y 0,09 en las densas. Las confusiones que hay son entre PAPER y CARDBOARD y entre GLASS, PLASTIC y METAL. En los falsos negativos de mayor área de BIODEGRADABLE aparecen cajas que cubren la imagen o un grupo junto con cajas individuales (hay 225 etiquetas que cubren más del 90 % de la imagen). JSON: [`analisis-errores-baseline`](../../results/E2/analisis-errores-baseline.json).
- **Decisión:** el desbalance de clases no explica lo principal: CARDBOARD (549 etiquetas) tiene mejor recall que BIODEGRADABLE (6.979). Lo que pesa es la densidad y el tamaño de los objetos. Para T2.4, antes de recortar el dataset o generar imágenes sintéticas, probar lo barato (NMS y `max_det` en inferencia para imágenes densas) y, si se tocan los datos, hacerlo sobre escenas densas (copy-paste de PAPER, CARDBOARD, PLASTIC y GLASS en escenas con muchos objetos). Límites: una sola corrida, valid y no test, y la inconsistencia de etiquetas está vista en los recuadros pero sin cuantificar.

### T2.3 · Los mismos errores en la opción B (RT-DETR-L)

- **Hipótesis:** si los fallos son de los datos y no de la arquitectura, RT-DETR-L (T3.6) tiene que fallar en lo mismo que el baseline, aunque acierte más.
- **Configuración:** `rtdetr-l-b50` (release `weights-t3.6`) con el mismo código, IoU 0,5 y partición valid. Cada modelo usa su propio umbral de confianza, el que maximiza su F1 global (0,25 el baseline, 0,55 RT-DETR-L), porque las confianzas de un transformer están calibradas distinto. `notebooks/analisis_errores_comparacion_A_B.ipynb` lee los dos JSON.
- **Resultado:** RT-DETR-L tiene recall global 0,65 contra 0,57 del baseline y mejora en las seis clases, en los tres tamaños y en todas las densidades. Los fallos tienen la misma forma: 97 % son objetos sin detectar (3.794 de 3.908; en el baseline, 96 %). El recall en objetos chicos sube de 0,29 a 0,41 y en imágenes de 16 o más objetos de 0,46 a 0,55, lejos del 0,84 en objetos grandes y del 0,90 en imágenes de 1 a 3 objetos. PAPER sigue en 0,10 de recall en las imágenes de 16 o más objetos y CARDBOARD pasa de 0,09 a 0,15. Las confusiones entre clases bajan de 192 a 114. JSON: [`analisis-errores-rtdetr-l-b50`](../../results/E2/analisis-errores-rtdetr-l-b50.json).
- **Decisión:** se refuerza la conclusión de T2.3: con dos arquitecturas muy distintas el error está en las escenas densas y los objetos chicos, así que T2.4 tiene que apuntar ahí y no solo equilibrar el conteo de clases. Límites: una corrida por modelo, valid, y los umbrales distintos hacen que precisión y recall no se comparen punto a punto.
- **Con el mismo umbral (0,25) para los dos:** RT-DETR-L tiene recall 0,78 (el baseline, 0,57) pero precisión 0,41 (el baseline, 0,76): quedan 12.204 detecciones sin etiqueta contra 1.816, y el F1 baja a 0,54 (0,65 el baseline y 0,70 RT-DETR-L con su umbral de 0,55). Sube el recall de los objetos chicos a 0,59 y de las imágenes de 16 o más objetos a 0,72, pero con precisión 0,40 en esas imágenes. Con un umbral común, RT-DETR-L no es «mejor»: está en otro punto de la curva precisión-recall, y por eso la comparación principal usa el mejor F1 de cada uno. JSON: [`analisis-errores-rtdetr-l-b50-conf025`](../../results/E2/analisis-errores-rtdetr-l-b50-conf025.json).

### T2.4 · Tratamiento del desbalance sobre RT-DETR-L

- **Hipótesis:** T2.3 mostró que el error está en objetos chicos y escenas densas, no en el conteo de clases. Se prueban dos estrategias sobre RT-DETR-L (la opción B, mejor que el baseline): sobremuestrear las imágenes con clases raras mejora PAPER y CARDBOARD, y más variación de escala y `mixup` mejora los objetos chicos y las escenas densas.
- **Configuración:** misma receta que el control `rtdetr-l-b50` (50 épocas, 416 px, batch 16, semilla 42, mismo split). **rfs** ([`configs/rtdetr-l-rfs.yaml`](../../configs/rtdetr-l-rfs.yaml), `src/make_oversampled_split.py`): repeat factor sampling con t = 1/6; el train pasa de 7.335 a 10.186 imágenes y BIODEGRADABLE baja de 61,3 % a 52,8 % de las instancias. **aug** ([`configs/rtdetr-l-aug.yaml`](../../configs/rtdetr-l-aug.yaml)): `scale` 0,7 (era 0,5) y `mixup` 0,15 (era 0). Análisis de errores sobre valid con `src/error_analysis.py` y comparación en `notebooks/tratamiento_desbalance_comparacion.ipynb`.
- **Resultado (test):** ninguna estrategia supera al control. mAP50 / mAP50-95: control 0,701 / 0,513, rfs 0,693 / 0,502, aug 0,692 / 0,507 (baseline `yolo11s`, 0,647 / 0,459). Por clase, rfs sube GLASS (+2,0 puntos de mAP50) y PLASTIC (+1,6) pero baja CARDBOARD (−4,4) y PAPER (−2,1), justo las clases raras que quería ayudar; aug baja GLASS (−3,5) y CARDBOARD (−2,4) y deja el resto igual. En valid con el mismo umbral de 0,55 en las tres, el recall en objetos chicos es 0,406 (control), 0,380 (rfs) y 0,416 (aug), y en imágenes de 16 o más objetos 0,552, 0,545 y 0,553: no hay mejora donde se esperaba. Lo único que se mueve a favor es el recall de PAPER en esas escenas con rfs (0,095 a 0,160) y de CARDBOARD (0,155 a 0,186), pero son pocas etiquetas y no se compensa con el resto. JSON: [`rtdetr-l-rfs`](../../results/E2/rtdetr-l-rfs.json), [`rtdetr-l-aug`](../../results/E2/rtdetr-l-aug.json), [`analisis-errores-rtdetr-l-rfs`](../../results/E2/analisis-errores-rtdetr-l-rfs.json), [`analisis-errores-rtdetr-l-aug`](../../results/E2/analisis-errores-rtdetr-l-aug.json).
- **Decisión:** no se adopta ninguna: el modelo de T3.6 (`rtdetr-l-b50`) queda como mejor candidato y el desbalance se trata como no necesario con estas estrategias. Límites: una sola semilla por corrida y diferencias de menos de 1 punto globales, que no se pueden distinguir del ruido; no se probaron la pérdida ponderada ni el submuestreo de BIODEGRADABLE; el sobremuestreo duplica imágenes enteras, así que también repite sus objetos de BIODEGRADABLE. El registro `rtdetr-l-rfs` tiene `git.dirty: true` porque el JSON de `rtdetr-l-aug` estaba sin commitear mientras entrenaba; el código era el del commit registrado.

### T2.6 · Ablación de resolución a 50 épocas (416 contra 640 px)

- **Hipótesis:** la ablación de T2.2 (15 épocas) no fue concluyente porque ninguna corrida había convergido, como señaló @fecheromero en el PR #48. Con el mismo presupuesto que el baseline (50 épocas), 640 px podría mejorar los objetos chicos, que según T2.3 son la principal fuente de errores, aunque agrandar imágenes de 416×416 no agrega información.
- **Configuración:** [`configs/ablation-res640-e50-yolo11s.yaml`](../../configs/ablation-res640-e50-yolo11s.yaml): igual al baseline salvo `imgsz` 640 (50 épocas, lote 16, semilla 42, mismo split). Se comparó contra `baseline-yolo11s`, que es la corrida de 416 px con 50 épocas. Entrenó en Colab (CUDA, Tesla T4) con `notebooks/colab_train.ipynb`; el baseline había entrenado en MPS. El análisis de errores (`src/error_analysis.py --imgsz 640`, valid, IoU 0,5) y el benchmark de latencia de los dos modelos se hicieron en la misma Mac (MPS, Apple M4). Pesos en el release [`weights-t2.6`](https://github.com/tabraham1998/CEIA_TP_VPC_II/releases/tag/weights-t2.6).
- **Resultado:** 640 px mejora menos de 1 punto. En test, mAP50 0,656 contra 0,647 y mAP50-95 0,462 contra 0,459; en valid, mAP50-95 0,509 contra 0,502. Por clase (mAP50-95 en test), sube BIODEGRADABLE (0,331 contra 0,322) y GLASS (0,502 contra 0,488), y bajan levemente CARDBOARD y PAPER. Con el mismo umbral de confianza (0,25), el recall en objetos chicos pasa de 0,288 a 0,303 y en imágenes de 16 o más objetos de 0,464 a 0,478, pero en objetos grandes baja de 0,786 a 0,770. Las dos curvas terminan estables: el mejor mAP50-95 en valid está en la época 48 (416) y 49 (640). En la misma máquina, la inferencia a 640 px tarda el doble: mediana de 79,0 ms (12,7 FPS) contra 37,6 ms (26,6 FPS). JSON: [`ablation-res640-e50-yolo11s`](../../results/E2/ablation-res640-e50-yolo11s.json), [`analisis-errores-res640-e50-conf025`](../../results/E2/analisis-errores-res640-e50-conf025.json), [`benchmark-baseline-yolo11s-416-t26`](../../results/E2/benchmark-baseline-yolo11s-416-t26.json) y [`benchmark-res640-e50-yolo11s`](../../results/E2/benchmark-res640-e50-yolo11s.json). También queda el análisis con el umbral de mejor F1 del modelo de 640 (0,20): [`analisis-errores-res640-e50`](../../results/E2/analisis-errores-res640-e50.json).
- **Decisión:** se mantiene 416 px. La mejora es menor a 1 punto, el mismo margen que en T2.4 se consideró indistinguible del ruido con una sola semilla, y además las dos corridas entrenaron en hardware distinto. A cambio, 640 px duplica la latencia, lo que pesa para la demo en video. La ganancia en objetos chicos existe pero es chica: agrandar la imagen no resuelve el problema de las escenas densas. Límites: una semilla por resolución y entrenamiento en MPS contra CUDA. La latencia de `yolo11s` a 416 px en esta Mac (37,6 ms) es distinta de la medida en T3.6 en otra máquina (21,2 ms); solo se comparan mediciones hechas en la misma máquina.

## 5. Aspectos relevantes

**Decisiones técnicas**
- **Resolución de 416 px**, la nativa del dataset. La ablación corta de T2.2 (15 épocas) no fue concluyente porque ninguna corrida había convergido. T2.6 la repitió con 50 épocas: 640 px mejora menos de 1 punto de mAP y duplica la latencia, así que se mantiene 416 (sección 4).
- **El desbalance no explica los errores.** BIODEGRADABLE tiene el 61 % de las instancias de train y es la peor clase (mAP50-95 en test 0,322 en el baseline). T2.3 mostró que el 96 % de los errores son objetos no detectados y que el recall cae con el tamaño del objeto y la densidad de la imagen; la clase importa poco. Por eso T2.4 apuntó a escenas densas y objetos chicos, y como ninguna estrategia mejoró, no se adopta ninguna.
- **Las estrategias de T2.4 se probaron sobre RT-DETR-L** y no sobre `yolo11s`, porque ya era el mejor modelo con el mismo presupuesto (decisión del equipo, comentada en #11).
- **Validación para decidir, test para reportar:** el análisis de errores y la elección de umbrales usan solo valid.

**Problemas y cómo se resolvieron**
- **La primera corrida del baseline entrenó en CPU:** Ultralytics no elige MPS solo en Mac. Se agregó la selección automática de dispositivo en `src/train.py` (CUDA, después MPS, después CPU) y se repitió la corrida.
- **Corridas largas interrumpidas en la Mac:** la máquina se suspendió con la tapa cerrada y, en otra corrida, el sistema mató el entrenamiento por falta de memoria. Se agregó `--resume` (T2.2), después ampliado para entrenar en varias sesiones con la salida en Drive (T3.6). La ablación de 640 px de T2.2 quedó registrada con `extra.resumed: true`.
- **El CI fallaba al importar torch:** un test de `src/train.py` llamaba a la selección de dispositivo, y el CI no instala torch. El test pasa el dispositivo explícito.
- **Registros con `git.dirty: true`:** `smoke-yolo11n-b` y `rtdetr-l-rfs` se generaron mientras el JSON de otra corrida estaba sin commitear; el código era el del commit registrado. Queda documentado en cada entrada.
- **Colab:** la clave de Roboflow mal cargada en los secretos hizo fallar la descarga del dataset en cadena. El notebook `notebooks/colab_train.ipynb` ahora frena ante cada error y limpia la clave.

**Desviaciones del plan**
- Se agregó T2.6 (+2 SP) para repetir la ablación de resolución con 50 épocas.
- T2.4 se hizo sobre RT-DETR-L, como se explica arriba.

## 6. Métricas clave

| Métrica | Valor | Fuente |
|---|---|---|
| Baseline `yolo11s`, mAP50 / mAP50-95 en test | 0,647 / 0,459 | [`baseline-yolo11s`](../../results/E2/baseline-yolo11s.json) |
| Baseline, mAP50-95 en test de la mejor y la peor clase | METAL 0,547 · BIODEGRADABLE 0,322 | [`baseline-yolo11s`](../../results/E2/baseline-yolo11s.json) |
| RT-DETR-L, mAP50 / mAP50-95 en test (mejor modelo de la épica) | 0,701 / 0,513 | [`rtdetr-l-b50`](../../results/E3/rtdetr-l-b50.json) |
| T2.4, mAP50 / mAP50-95 en test: rfs y aug | 0,693 / 0,502 y 0,692 / 0,507 | [`rtdetr-l-rfs`](../../results/E2/rtdetr-l-rfs.json), [`rtdetr-l-aug`](../../results/E2/rtdetr-l-aug.json) |
| Baseline, errores que son objetos no detectados (valid) | 96 % (4.566 de 4.758) | [`analisis-errores-baseline`](../../results/E2/analisis-errores-baseline.json) |
| Baseline, recall en objetos chicos / grandes (valid) | 0,29 / 0,79 | [`analisis-errores-baseline`](../../results/E2/analisis-errores-baseline.json) |
| Latencia mediana en MPS: `yolo11s` / RT-DETR-L | 21,2 ms (47,2 FPS) / 252,2 ms (4,0 FPS) | [`benchmark-yolo11s-baseline`](../../results/E3/benchmark-yolo11s-baseline.json), [`benchmark-rtdetr-l-b50`](../../results/E3/benchmark-rtdetr-l-b50.json) |
| `yolo11s` a 640 px y 50 épocas, mAP50 / mAP50-95 en test | 0,656 / 0,462 | [`ablation-res640-e50-yolo11s`](../../results/E2/ablation-res640-e50-yolo11s.json) |
| Latencia mediana en la misma Mac: `yolo11s` a 416 / 640 px | 37,6 ms (26,6 FPS) / 79,0 ms (12,7 FPS) | [`benchmark-baseline-yolo11s-416-t26`](../../results/E2/benchmark-baseline-yolo11s-416-t26.json), [`benchmark-res640-e50-yolo11s`](../../results/E2/benchmark-res640-e50-yolo11s.json) |
| Snapshot de la épica | — | [`results/snapshots/epica-02.json`](../../results/snapshots/epica-02.json) |

## 7. Insumos para el paper

| Resultado o decisión | Sección del paper |
|---|---|
| Pipeline reproducible (`train.py`, YAML por experimento, semilla, `log_run`) y protocolo del benchmark | Metodología (ya escrito en T5.2) |
| Baseline `yolo11s`: mAP global y por clase en test | Resultados |
| Análisis de errores: no detectados, recall por tamaño y densidad, confusiones PAPER-CARDBOARD y GLASS-PLASTIC-METAL | Resultados y análisis |
| El desbalance no es la causa; ninguna estrategia de T2.4 mejora | Resultados y Conclusiones |
| RT-DETR-L contra `yolo11s`: precisión contra latencia | Resultados (comparación B) y Conclusiones |
| Ablación de resolución (416 contra 640 px a 50 épocas) | Metodología (justificación de 416 px) y Resultados |

## 8. Pendientes y arrastres

- **Determinismo en CUDA:** T2.1 lo comprobó en MPS. La corrida de T2.6 en Colab es la primera en CUDA, pero es una sola; no se repitió para comparar. Tampoco se comparó la misma configuración entrenada en MPS y en CUDA.
- **Una semilla por corrida:** las diferencias menores a 1 punto de mAP entre estrategias no se distinguen del ruido. Si sobra tiempo, repetir el control y la mejor estrategia con otra semilla.
- **No se probaron** la pérdida ponderada por clase ni el submuestreo de BIODEGRADABLE (T2.4).
- **Cambio de dominio:** en los videos de internet de T4.2 el baseline marca como PLASTIC remeras y bolsas, y no ve los objetos en la mano. Se mide en T4.1 (imágenes externas) y se discute en las conclusiones.
- **Elección del modelo para la demo (épica 4):** RT-DETR-L es el más preciso pero corre a unos 4 FPS en MPS; `yolo11s`, a unos 47. Hay que decidirlo en T4.3 según si la demo necesita tiempo real.
