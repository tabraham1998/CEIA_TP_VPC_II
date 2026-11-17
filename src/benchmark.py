#!/usr/bin/env python3
"""Benchmark de latencia de inferencia (T2.5).

Mide milisegundos por imagen (preprocesado, inferencia y NMS/postprocesado) con *warm-up* y lote de 1,
sobre imágenes del test del split del proyecto. Calcula la mediana y el percentil 95 de la latencia
total, los FPS, y registra la corrida en `results/` con `utils.log_run`. Sirve para detección y para
segmentación: la tarea se toma del modelo y se puede pisar con `--task`.

Uso (desde la raíz del repo, con el dataset ya armado por `src/build_yolo_split.py`):

    python src/benchmark.py                                        # yolo11s.pt preentrenado, 100 imágenes del test
    python src/benchmark.py --weights <pesos.pt> --run-id <id> --weights-url <enlace>   # un modelo entrenado

Los parámetros del benchmark viven en `configs/benchmark-yolo11s-pretrained.yaml` (o el YAML que se pase
con `--config`); las opciones de línea de comandos pisan a las del YAML. La selección de imágenes es
reproducible: muestreo con semilla 42 sobre la lista ordenada.

Códigos de salida: 0 todo bien, 1 error de configuración o de datos.
"""
from __future__ import annotations

import argparse
import random
import statistics
import sys
from pathlib import Path

import yaml

from utils.log_run import SEED, log_run

DEFAULT_CONFIG = Path("configs/benchmark-yolo11s-pretrained.yaml")
STAGES = ("preprocess", "inference", "postprocess")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_config(path: Path) -> dict:
    """Lee el YAML de configuración del benchmark. Tiene que ser un objeto (clave: valor)."""
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"{path} tiene que ser un YAML de pares clave: valor")
    return config


def select_images(images_dir: Path, n: int, seed: int = SEED) -> list[Path]:
    """Elige `n` imágenes de la carpeta, de forma reproducible: muestreo con semilla sobre la lista ordenada.

    Si la carpeta tiene `n` imágenes o menos, devuelve todas (ordenadas).
    """
    images = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        raise ValueError(f"no hay imágenes en {images_dir}: ¿corriste src/build_yolo_split.py?")
    if len(images) <= n:
        return images
    return sorted(random.Random(seed).sample(images, n))


def percentile(values: list[float], q: float) -> float:
    """Percentil `q` (0 a 100) con interpolación lineal, igual que el método por defecto de numpy."""
    if not values:
        raise ValueError("percentile necesita al menos un valor")
    ordered = sorted(values)
    rank = (len(ordered) - 1) * q / 100.0
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def summarize(per_image: list[dict[str, float]]) -> dict:
    """Resume las mediciones por imagen en las métricas del registro.

    `per_image` trae un dict por imagen con los milisegundos de cada etapa (`preprocess`,
    `inference`, `postprocess`). La latencia total por imagen es la suma de las tres.
    """
    if not per_image:
        raise ValueError("summarize necesita al menos una medición")
    totals = [sum(speed.get(stage) or 0.0 for stage in STAGES) for speed in per_image]
    median_total = statistics.median(totals)
    return {
        "latency_ms": median_total,
        "latency_p95_ms": percentile(totals, 95.0),
        "latency_mean_ms": statistics.fmean(totals),
        "fps": 1000.0 / median_total,
        "stages_ms": {stage: statistics.median(speed.get(stage) or 0.0 for speed in per_image) for stage in STAGES},
        "n_images": len(per_image),
    }


def measure(weights: str, images: list[Path], imgsz: int, warmup: int) -> tuple[list[dict[str, float]], str]:
    """Corre el modelo imagen por imagen (lote de 1) y devuelve los tiempos por etapa y la tarea del modelo.

    Las primeras `warmup` pasadas (sobre la primera imagen) no se miden: calientan cachés y kernels.
    """
    from ultralytics import YOLO  # import tardío: los tests del resto del módulo no necesitan torch

    model = YOLO(weights)
    for _ in range(warmup):
        model.predict(source=str(images[0]), imgsz=imgsz, verbose=False)
    per_image: list[dict[str, float]] = []
    for image in images:
        result = model.predict(source=str(image), imgsz=imgsz, verbose=False)[0]
        per_image.append({stage: float(result.speed[stage]) for stage in STAGES})
    return per_image, str(model.task)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark de latencia de inferencia (mediana y p95, lote de 1).")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help=f"YAML con los parámetros (por defecto {DEFAULT_CONFIG})")
    parser.add_argument("--weights", help="pesos a medir (ruta o nombre de modelo preentrenado, por ejemplo yolo11s.pt)")
    parser.add_argument("--task", choices=("detect", "segment"), help="pisa la tarea detectada del modelo")
    parser.add_argument("--images-dir", type=Path, help="carpeta con las imágenes de prueba")
    parser.add_argument("--n-images", type=int, help="cuántas imágenes medir")
    parser.add_argument("--warmup", type=int, help="pasadas sin medir antes de empezar")
    parser.add_argument("--imgsz", type=int, help="resolución de inferencia")
    parser.add_argument("--run-id", help="run_id del registro en results/")
    parser.add_argument("--epic", help="épica del registro (E2 para el benchmark común)")
    parser.add_argument("--weights-url", help="enlace a los pesos medidos si están fuera de git (null si no)")
    parser.add_argument("--notes", help="comentario libre del registro")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    weights = args.weights or config.get("weights", "yolo11s.pt")
    images_dir = args.images_dir or Path(config.get("images_dir", "data/processed/garbage-resplit/test/images"))
    n_images = args.n_images or int(config.get("n_images", 100))
    warmup = args.warmup if args.warmup is not None else int(config.get("warmup", 10))
    imgsz = args.imgsz or int(config.get("imgsz", 416))
    epic = args.epic or config.get("epic", "E2")
    run_id = args.run_id or config.get("run_id")
    notes = args.notes if args.notes is not None else config.get("notes", "")

    try:
        images = select_images(images_dir, n_images)
        per_image, model_task = measure(weights, images, imgsz=imgsz, warmup=warmup)
    except (OSError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1
    metrics = summarize(per_image)

    path = log_run(
        epic=epic,
        kind="benchmark",
        run_id=run_id,
        model={"name": Path(weights).stem, "task": args.task or model_task, "weights_url": args.weights_url or config.get("weights_url")},
        metrics=metrics,
        config=str(args.config).replace("\\", "/"),
        notes=notes,
        extra={"imgsz": imgsz, "warmup": warmup, "batch": 1, "images_dir": str(images_dir).replace("\\", "/")},
    )
    print(
        f"OK: {metrics['n_images']} imágenes con {Path(weights).name} (imgsz {imgsz}): "
        f"mediana {metrics['latency_ms']:.1f} ms, p95 {metrics['latency_p95_ms']:.1f} ms, {metrics['fps']:.1f} FPS. "
        f"Registro en {path}."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
