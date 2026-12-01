# Guion de la demo

Duración objetivo: **1:55**. Dejar unos segundos de margen para que la edición final no supere los dos minutos.

| Tiempo | Qué se muestra | Narración |
|---|---|---|
| 0:00–0:20 | `yolo11s` (izquierda) y `yolo11s-seg` (derecha) sobre el **video real propio** (repasador): objetos de las seis clases, uno por vez. | Se muestra el procesamiento de los dos modelos en paralelo sobre una grabación real con celular, en la que aparecen objetos de las categorías del dataset. Abajo de cada video, el mAP50-95 de caja y de máscara en test y los FPS medidos en este mismo video. |
| 0:20–0:40 | Los mismos modelos, otro tramo del **video real propio**: primero de a un objeto y luego varios juntos. | Reemplaza al clip de la cinta con un producto a la vez, que era generado con IA: el video es real. Vemos que el modelo con segmentación baja un poco los FPS pero ajusta la forma del objeto. |
| 0:40–1:00 | Cinta transportadora (video generado con IA), `residuos-cinta-2`: pasan de a dos productos. | Se procesa otro video de cinta, ahora con dos productos a la vez. |
| 1:00–1:20 | Cinta transportadora (video generado con IA), `residuos-cinta-3`: flujo continuo. | Para finalizar, un escenario de operación: residuos pasando por la cinta con un flujo continuo. Los modelos procesan la mayoría con predicciones bastante buenas. |

La edición completa (80 s, 1920x1080, sin audio) se arma con `src/build_demo_video.py` a partir de los videos que genera `src/predict_video.py` (ver el README, secciones 9 y 10). Las cifras del panel salen de `results/E3/comparacion-a.json` (T3.5).
