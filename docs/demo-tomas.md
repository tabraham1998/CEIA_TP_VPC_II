# Tomas para grabar el video propio de la demo

El baseline se entrenó con fotos de 416×416 en las que el residuo ocupa casi toda la imagen, con pocos objetos por foto (mediana: 2). Con escenas completas de internet falla. Por ejemplo, marca como PLASTIC remeras y bolsas, y no ve los objetos chicos que la persona tiene en la mano (ver `notes` en [`data/videos.json`](../data/videos.json)). Para que la demo muestre lo que el modelo sabe hacer, el video propio tiene que parecerse al dataset.

## Cómo grabar

- **Celular en horizontal**, 1080p o 4K, a 30 FPS. Fijo, apoyado o con trípode, a unos 40 a 60 cm de la mesa y mirando un poco hacia abajo.
- **Fondo liso y sin textura**: una mesa clara o una cartulina. Que no se vean personas, salvo las manos.
- **Buena luz**, mejor natural y de costado, sin contraluz ni sombras fuertes.
- **El objeto ocupa un tercio del cuadro o más.** Uno o dos objetos por toma, separados.
- **Movimientos lentos**: dejar el objeto, girarlo despacio y sacarlo. Nada de pasarlo rápido frente a la cámara.

## Tomas (unos 60 a 90 s en total)

| # | Qué | Clase esperada | Duración |
|---|---|---|---|
| 1 | Botella de plástico (sin etiqueta y con etiqueta) | PLASTIC | 8 s |
| 2 | Lata de gaseosa o de conserva | METAL | 8 s |
| 3 | Frasco o botella de vidrio | GLASS | 8 s |
| 4 | Caja de cartón chica, de cereal o de un envío | CARDBOARD | 8 s |
| 5 | Hojas o un diario arrugado | PAPER | 8 s |
| 6 | Cáscaras de banana o de manzana, o restos de verdura | BIODEGRADABLE | 8 s |
| 7 | Botella de plástico y lata juntas, separadas | PLASTIC + METAL | 8 s |
| 8 | Caja de cartón y papel juntos (el par que más se confunde) | CARDBOARD + PAPER | 8 s |
| 9 | Frasco de vidrio y botella de plástico juntos (el otro par que se confunde) | GLASS + PLASTIC | 8 s |
| 10 | Tres o cuatro objetos de clases distintas sobre la mesa, de a uno | varias | 10 s |

Las tomas 8 y 9 están a propósito: el análisis de errores (T2.3) mostró que las confusiones que hay son entre PAPER y CARDBOARD y entre GLASS, PLASTIC y METAL. Si el modelo las confunde en la demo, también es material para la presentación.

## Después de grabar

1. Subir el archivo **original** del celular, sin editar, a la carpeta compartida del grupo en **Google Drive**.
2. Agregarlo a [`data/videos.json`](../data/videos.json) con `url: null`, `source` (el enlace a la carpeta de Drive), `author: "Grupo 12"`, `license` (grabación propia del grupo), el SHA-256 y los metadatos. `python src/download_video.py --verify-only` comprueba el hash.
3. La edición final de la demo, con el video anotado de T4.3 y el corte de menos de 2 minutos, es parte de T4.4.
