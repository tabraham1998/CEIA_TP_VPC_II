# Guion de la presentación (T5.5)

Exposición del 7 de diciembre de 2026: **12 minutos** y 2 de preguntas. El guion suma **11:30**, con 30 segundos de margen.

- Diapositivas: [`diapositivas.pdf`](diapositivas.pdf), en esta carpeta. Las editables están en Claude Slides (enlace en el issue #28), con el texto completo de cada expositor en las notas de cada diapositiva; se exportan a PDF o PowerPoint desde *Share › Export*.
- Todas las cifras salen de los archivos de `results/` que figuran en la columna «Fuente», los mismos que usa `src/paper_numbers.py`. Si una corrida cambia, hay que actualizar la diapositiva.
- Las notas se escribieron para unas 120 palabras por minuto. Si en el ensayo (T5.6) alguien se pasa, se recorta su texto, no la demo.

## Reparto del tiempo

| Integrante | Diapositivas | Tiempo |
|---|---|---|
| Jaime Pinzón | 1, 2 y 7 | 2:30 |
| Ailén Muñoz | 3, 4 y 12 | 2:45 |
| Federico Romero | 5, 6 y 9 | 2:45 |
| Tomás Abraham | 8, 10 (demo) y 11 | 3:30 |
| **Total** | 13 diapositivas (la 13 es la de preguntas) | **11:30** |

## Diapositiva por diapositiva

| # | Tiempo | Expone | Diapositiva | Mensaje | Fuente |
|---|---|---|---|---|---|
| 1 | 0:00–0:15 | Jaime | Portada | Detección y segmentación de residuos para una cinta transportadora. | — |
| 2 | 0:15–1:30 | Jaime | El problema | Caso real: AMP ONE en Pitt County (2024) y 80 objetos por minuto en Recyco (2021). Hay que acertar y hacerlo en tiempo real. | `paper/referencias.bib` (`ampone2024rds`, `recyco2021amp`) |
| 3 | 1:30–2:30 | Ailén | Preparación de los datos | En tres pasos que se revelan con clics: lo que trae Roboflow, lo que vimos en el EDA y lo que hicimos. La partición original filtraba información: el test no tenía GLASS y había fotos rotadas repetidas entre particiones. La propia agrupa 141 grupos de casi duplicados y estratifica 70/15/15; cambió de partición el 47 % de las imágenes. | `paper/generated/datos.tex` (generado desde `data/splits.json` y `results/E1/eda.json`) |
| 4 | 2:30–3:30 | Ailén | ¿Cómo rinde el baseline? | yolo11s da 0,647 / 0,459 en test. Con un clic: BIODEGRADABLE tiene el 61 % de las instancias de entrenamiento y es la peor clase. | `results/E2/baseline-yolo11s.json`, `results/E2/ablation-res640-e50-yolo11s.json`, `results/E3/rtdetr-l-b50.json` |
| 5 | 3:30–4:30 | Federico | Análisis de errores | El 96 % de los fallos son objetos sin ver. El recall cae con el tamaño (0,79 → 0,29) y con la densidad (0,85 → 0,46). BIODEGRADABLE tiene menos recall que CARDBOARD (0,52 contra 0,64). | `results/E2/analisis-errores-baseline.json` |
| 6 | 4:30–5:15 | Federico | Lo que no funcionó | Sobre RT-DETR-L, dos cambios por separado: el sobremuestreo, contra el desbalance (0,502), y la escala con mixup, contra los objetos chicos y las escenas cargadas (0,507). Ninguno mejora el 0,513. Entrenar a 640 px multiplica la latencia por 2,1, medida en una misma sesión. | `results/E2/rtdetr-l-rfs.json`, `rtdetr-l-aug.json`, `ablation-res640-e50-yolo11s.json`, `benchmark-baseline-yolo11s-416-t26.json`, `benchmark-res640-e50-yolo11s.json` |
| 7 | 5:15–6:15 | Jaime | Segunda familia | RT-DETR-L suma 5 puntos de mAP50-95 y es 12 veces más lento (252,2 contra 21,2 ms, ambos en el mismo Apple M5 Pro con MPS). Mejora en objetos chicos pero falla en lo mismo. Para tiempo real, yolo11s. | `results/E3/benchmark-yolo11s-baseline.json`, `benchmark-rtdetr-l-b50.json`, `rtdetr-l-b50.json`, `results/E2/analisis-errores-rtdetr-l-b50.json` |
| 8 | 6:15–7:15 | Tomás | Máscaras con SAM | Con las cajas como *prompt*, SAM-B cubre el 99,97 % de las cajas. En la revisión manual: 69 % buenas y 12 % malas (IC del 7 al 19 %). | `results/E3/sam-pilot-*.json`, `sam-masks-sam_b.json`, `validacion-mascaras.json`, `dataset-yolo-seg.json` |
| 9 | 7:15–8:15 | Federico | Detección contra segmentación | Contra cajas derivadas de SAM, yolo11s-seg da 0,527 de mAP50-95 contra 0,462, con un 33 % más de latencia. La comparación favorece al segmentador. | `results/E3/comparacion-a.json`, `benchmark-comparacion-a-yolo11s.json`, `benchmark-comparacion-a-yolo11s-seg.json` |
| 10 | 8:15–10:15 | Tomás | Demo | Demo de T4.7 (1:13), embebida en la diapositiva: yolo11s a la izquierda y yolo11s-seg a la derecha, con el panel de mAP50-95 y FPS. Las escenas 1, 3 y 4 son videos **generados con IA**, que muestran el flujo pero no miden precisión; la escena 2 (0:20–0:38) es el **video real propio** sobre un repasador. La narración en primera persona está en las notas de la diapositiva. | T4.7 (#67), [`guion-demo.md`](../presentacion-demo/guion-demo.md), `results/E3/comparacion-a.json` (panel) |
| 11 | 10:15–10:45 | Tomás | Fuera del dataset | Acierta en 12 de 24 fotos de Pexels. Los fallos se repiten: una caja de PAPER que cubre toda la imagen, caras tomadas como BIODEGRADABLE y plástico transparente confundido. | `results/E4/imagenes-externas.json`, `results/E2/analisis-errores-baseline.json` |
| 12 | 10:45–11:30 | Ailén | Conclusiones y próximos pasos | Dos columnas: cinco conclusiones, cada una con su cifra, y cinco próximos pasos (datos del dominio real, teselado o SAHI, máscaras a mano, una comparación A justa, varias semillas y video anotado). Debajo, los límites del trabajo. | Diapositivas anteriores |
| 13 | 11:30– | Todos | ¿Preguntas? | Cierre. | — |

## La demo dentro de los 12 minutos

- Va de **8:15 a 10:15** y la narra **Tomás**. El video dura **1:13** y arranca con un clic, así que quedan unos 45 segundos para presentarlo. Antes de reproducirlo se aclara qué escenas son generadas con IA y cuál es real.
- Tramos, según [`guion-demo.md`](../presentacion-demo/guion-demo.md): objetos generados con IA (0:00–0:20), video real propio sobre un repasador (0:20–0:38), cinta generada con IA con objetos espaciados (0:38–0:54) y con flujo continuo (0:54–1:13).
- En el video, la columna derecha se titula «Yolo11s + sam-b», pero el modelo es `yolo11s-seg`, como indica su panel.
- Hay que llevar el video descargado, por si la diapositiva no lo carga. Si falla, se muestran capturas y se pasa a la diapositiva 11 sin superar las 10:15.

## Preguntas probables

| Pregunta | Quién responde | Respuesta corta |
|---|---|---|
| ¿Qué mide el mAP50-95 y por qué importa acá? | Ailén | Promedia el AP con umbrales de IoU de 0,50 a 0,95, de a 0,05, así que premia las cajas ajustadas. El mAP50 solo pide un solapamiento del 50 %. |
| ¿Por qué no usaron la partición de Roboflow? | Ailén | El test no tenía GLASS y había fotos duplicadas con otra orientación entre particiones (diapositiva 3). |
| ¿Por qué yolo11s y no n o m? | Jaime | Es un punto intermedio entre precisión y costo que entrena en una computadora personal. Además existe la versión `-seg` de la misma familia, así que la comparación cambia una sola cosa. |
| ¿yolo11s tarda 21 o 37 ms? | Federico | Son mediciones de días y sistemas distintos: 21,2 ms es el par contra RT-DETR, medido en un Apple M5 Pro (macOS 27) el 18 y el 20 de noviembre; 37,6 ms es el par contra 640 px, medido en una misma sesión el 22 de noviembre en macOS 26.5, y el JSON no dice en qué equipo. Cada comparación usa un par medido en la misma máquina con el mismo *benchmark*: lo que vale son las razones (×12 y ×2,1), no los valores absolutos. |
| ¿La latencia de RT-DETR no está inflada? | Jaime | Se midió en MPS con lote 1, que puede sobrestimar al *transformer*. Sirve para comparar en la misma máquina, no como valor absoluto. |
| ¿Cómo saben que las máscaras de SAM sirven? | Tomás | Por la revisión manual de 120 máscaras, estratificada por clase: 12 % malas, con un intervalo de confianza del 95 % de 7 a 19 %. |
| ¿No es injusta la comparación entre detección y segmentación? | Federico | Sí. La referencia sale de las máscaras y el detector aprendió las cajas humanas. El control justo sería entrenar yolo11s con las cajas derivadas de SAM, y no lo hicimos. Por eso la ganancia aparece en el mAP50-95 y casi no en el mAP50. |
| ¿Por qué 0,462 en esa comparación y 0,459 en el baseline? | Federico | Es otro test: el del dataset de segmentación, con 10.268 imágenes y cajas de referencia derivadas de SAM. |
| ¿Por qué no probaron más semillas? | Federico | Por tiempo de cómputo. Con una sola semilla, cambios de alrededor de un punto no se distinguen del ruido. Además, los dos cambios sobre RT-DETR-L (sobremuestreo y escala con mixup) bajaron el mAP50-95, así que no adoptamos ninguno. |
| ¿Por qué no usaron teselado o SAHI para los objetos chicos? | Ailén | Es el siguiente paso natural, porque el análisis de errores apunta justo ahí. No entró en el tiempo del TP y queda como trabajo futuro. |
| ¿Los videos de la demo son reales? | Tomás | Uno sí: la escena del repasador la grabamos nosotros con el celular. Las otras tres son generadas con IA y muestran el comportamiento con un flujo de residuos. La precisión se mide en el test y en las fotos externas, no en el video. |
| ¿Por qué el video dice «Yolo11s + sam-b»? | Tomás | Es un error del título: el modelo de la derecha es `yolo11s-seg`, entrenado con las máscaras de SAM-B, como indica su panel. |
| ¿Qué harían para producción? | Ailén | Usar datos del dominio real (cinta, iluminación, residuos sucios), mejorar la detección de objetos chicos y entrenar con varias semillas. |

## Ensayo (T5.6, #29)

En el ensayo se cronometra cada bloque y se anotan acá los tiempos reales. Si alguien se pasa más de 15 segundos, se recorta el texto de sus notas, no la demo.
