# Guion de la demo

Duración objetivo: **1:55**. Dejar unos segundos de margen para que la edición final no supere los dos minutos.

| Tiempo | Qué se muestra | Narración |
|---|---|---|
| 0:00–0:20 | «Primera prueba con objetos generados por IA»: `Yolo11s` y `Yolo11s + sam-b` en paralelo. | Se muestra el procesamiento de los dos modelos en paralelo sobre un video generado por IA con diversos objetos de las categorías del dataset. |
| 0:20–0:38 | «Prueba con un video real sobre un repasador» (video propio, T4.2). | Reemplaza al clip de la cinta con un producto a la vez, que era generado con IA: el video es real, grabado con celular, un objeto por vez. Vemos que el modelo con segmentación baja un poco los FPS pero ajusta la forma del objeto. |
| 0:38–0:54 | «Flujo espaciado de varios objetos sobre cinta transportadora» (video generado con IA, `residuos-cinta-2`). | Otro video de cinta, ahora con dos productos a la vez. |
| 0:54–1:13 | «Flujo continuo de objetos sobre cinta transportadora» (video generado con IA, `residuos-cinta-3`). | Para finalizar, un escenario de operación: residuos pasando por la cinta con un flujo continuo. Los modelos procesan la mayoría con predicciones bastante buenas. |

Cada diapositiva lleva abajo de cada video un panel con el mAP50-95 de caja y de máscara en test (de `results/E3/comparacion-a.json`, T3.5) y los FPS medidos en ese video. La edición (72,8 s, 1920x1080, con la música de la demo original) se arma con `src/build_demo_video.py` (README, sección 9). El fondo de la diapositiva es `fondo-diapositiva.png`.
