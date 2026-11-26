#!/usr/bin/env python3
"""Genera máscaras de segmentación con SAM a partir de las cajas del dataset (T3.1).

Cada caja YOLO de detección se usa como *prompt* de SAM y la máscara resultante se exporta como polígono en
formato YOLO-seg (`clase x1 y1 x2 y2 …`, normalizado). La salida va **fuera del repo** (es un derivado del
dataset) con la misma estructura que el dataset: `<out>/<partición>/labels/<imagen>.txt`.

La lógica sale del piloto de `notebooks/prueba_sam_mascaras.ipynb`, donde se eligió SAM-B.

Uso (desde la raíz del repo):

    python src/sam_masks.py --out ~/ceia_sam_masks/sam_b --device mps            # todo el dataset
    python src/sam_masks.py --out /tmp/prueba --limit 50 --no-log                  # medir el tiempo antes

Es reanudable: si se corta, al volver a correrlo saltea las imágenes que ya tienen su etiqueta. Al terminar
registra la corrida en `results/E3/` con la cobertura (polígonos / cajas) por partición y el tiempo por imagen.
Si SAM devuelve una máscara vacía para una caja (objetos diminutos), se usa el rectángulo de la caja y se
cuenta en `box_fallbacks`. Una imagen cuya cantidad de máscaras no coincide con la de cajas no se escribe a
medias: queda en `failures` con el motivo y su etiqueta no se genera.
"""
from __future__ import annotations

import argparse
import gc
import json
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.log_run import log_run  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = REPO_ROOT / "data" / "processed" / "garbage-resplit"
SPLITS = ("train", "valid", "test")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class Record:
    split: str
    image: Path
    label: Path
    boxes: list[list[float]]  # x1, y1, x2, y2 en píxeles
    classes: list[int]
    size: tuple[int, int]  # ancho, alto


def read_yolo_boxes(label_path: Path, width: int, height: int) -> tuple[list[list[float]], list[int]]:
    """Cajas YOLO normalizadas (`clase xc yc w h`) a píxeles absolutos x1 y1 x2 y2."""
    boxes, classes = [], []
    for number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            raise ValueError(f"{label_path}:{number}: se esperaban 5 columnas, hay {len(parts)}")
        cls, xc, yc, w, h = map(float, parts)
        boxes.append([(xc - w / 2) * width, (yc - h / 2) * height, (xc + w / 2) * width, (yc + h / 2) * height])
        classes.append(int(cls))
    return boxes, classes


def polygon_rows(classes: list[int], polygons: list[np.ndarray],
                 boxes_norm: list[list[float]]) -> tuple[list[str], int] | None:
    """Una fila YOLO-seg por caja y cuántas usaron el rectángulo de la caja.

    Si SAM devuelve una máscara vacía o degenerada (pasa con objetos diminutos), se usa el rectángulo de la
    caja como polígono, para que ningún objeto quede sin etiqueta. Devuelve None si la cantidad de máscaras no
    coincide con la de cajas (ahí no se puede saber qué máscara es de qué caja y la imagen se cuenta como falla).
    """
    if len(polygons) != len(classes):
        return None
    rows, fallbacks = [], 0
    for cls, polygon, (x1, y1, x2, y2) in zip(classes, polygons, boxes_norm):
        points = np.asarray(polygon, dtype=float)
        if points.ndim != 2 or points.shape[0] < 3 or points.shape[1] != 2:
            points = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
            fallbacks += 1
        rows.append(f"{cls} " + " ".join(f"{v:.6f}" for v in np.clip(points, 0, 1).reshape(-1)))
    return rows, fallbacks


def free_memory(torch) -> None:
    """Libera la caché de la GPU entre imágenes: con MPS, sin esto la memoria crece hasta llenar la RAM."""
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()


def resident_gb() -> float:
    """Memoria máxima usada por el proceso, en GB (para ver si crece durante la corrida)."""
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1024**3 if sys.platform == "darwin" else peak / 1024**2


def list_records(dataset: Path) -> list[Record]:
    from PIL import Image

    records = []
    for split in SPLITS:
        images_dir, labels_dir = dataset / split / "images", dataset / split / "labels"
        if not images_dir.is_dir() or not labels_dir.is_dir():
            raise FileNotFoundError(f"falta images/ o labels/ en {dataset / split}")
        for image in sorted(images_dir.iterdir()):
            if image.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            label = labels_dir / f"{image.stem}.txt"
            if not label.is_file():
                raise FileNotFoundError(f"no hay etiqueta para {image.name}")
            with Image.open(image) as im:
                width, height = im.size
            boxes, classes = read_yolo_boxes(label, width, height)
            records.append(Record(split, image, label, boxes, classes, (width, height)))
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Máscaras con SAM desde las cajas del dataset (YOLO-seg).")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="dataset con train/valid/test")
    parser.add_argument("--out", type=Path, required=True, help="carpeta de salida, fuera del repo")
    parser.add_argument("--weights", default="sam_b.pt", help="pesos de SAM (sam_b.pt elegido en el piloto)")
    parser.add_argument("--imgsz", type=int, default=1024, help="resolución de entrada de SAM")
    parser.add_argument("--device", default=None, help="cpu, mps, 0… (Ultralytics no elige MPS solo)")
    parser.add_argument("--chunk", type=int, default=32, help="cajas por llamada a SAM (acota la memoria)")
    parser.add_argument("--limit", type=int, default=None, help="procesar solo las primeras N imágenes pendientes")
    parser.add_argument("--run-id", default=None, help="run_id del registro (por defecto sam-masks-<pesos>)")
    parser.add_argument("--no-log", action="store_true", help="no registrar en results/ (pruebas de tiempo)")
    args = parser.parse_args(argv)

    out = args.out.expanduser().resolve()
    if REPO_ROOT in out.parents or out == REPO_ROOT:
        parser.error("--out tiene que estar fuera del repo: las máscaras son un derivado del dataset")

    import torch
    import ultralytics
    from ultralytics import SAM

    records = list_records(args.dataset)
    pending = [r for r in records if not (out / r.split / "labels" / f"{r.image.stem}.txt").is_file()]
    if args.limit is not None:
        pending = pending[: args.limit]
    print(f"{len(records)} imágenes en el dataset; {len(pending)} por procesar.", flush=True)

    model = SAM(args.weights)
    failures: list[dict] = []
    out.mkdir(parents=True, exist_ok=True)
    fallbacks_log = out / "fallbacks.jsonl"
    seconds: list[float] = []
    started_all = time.perf_counter()
    for i, record in enumerate(pending, 1):
        target = out / record.split / "labels" / f"{record.image.stem}.txt"
        target.parent.mkdir(parents=True, exist_ok=True)
        if not record.boxes:
            target.write_text("", encoding="utf-8")
            continue
        started = time.perf_counter()
        try:
            polygons = []
            for start in range(0, len(record.boxes), args.chunk):  # acota la memoria en imágenes densas
                result = model.predict(source=str(record.image), bboxes=record.boxes[start:start + args.chunk],
                                       imgsz=args.imgsz, device=args.device, verbose=False)[0]
                polygons += list(result.masks.xyn) if result.masks is not None else []
                del result
            width, height = record.size
            boxes_norm = [[x1 / width, y1 / height, x2 / width, y2 / height] for x1, y1, x2, y2 in record.boxes]
            output = polygon_rows(record.classes, polygons, boxes_norm)
        except Exception as error:  # una imagen rota no frena la corrida; queda registrada
            failures.append({"split": record.split, "image": record.image.name, "reason": repr(error)})
            continue
        seconds.append(time.perf_counter() - started)
        free_memory(torch)
        if output is None:
            failures.append({"split": record.split, "image": record.image.name, "boxes": len(record.boxes),
                             "polygons": len(polygons), "reason": "distinta cantidad de máscaras que de cajas"})
            continue
        rows, fallbacks = output
        if fallbacks:  # se guarda aparte para que la cuenta sobreviva si la corrida se reanuda
            with fallbacks_log.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"split": record.split, "image": record.image.name, "boxes": fallbacks}) + "\n")
        target.write_text("\n".join(rows) + "\n", encoding="utf-8")
        if i % 100 == 0 or i == len(pending):
            rate = i / (time.perf_counter() - started_all)
            print(f"{i}/{len(pending)} · {rate:.2f} img/s · faltan ~{(len(pending) - i) / rate / 60:.0f} min"
                  f" · memoria {resident_gb():.1f} GB", flush=True)

    # Cobertura sobre todo el dataset (incluye lo hecho en corridas anteriores si se reanudó).
    coverage = {}
    for split in SPLITS + ("total",):
        subset = [r for r in records if split in ("total", r.split)]
        boxes = sum(len(r.boxes) for r in subset)
        polygons = 0
        for r in subset:
            label = out / r.split / "labels" / f"{r.image.stem}.txt"
            if label.is_file():
                polygons += sum(1 for line in label.read_text(encoding="utf-8").splitlines() if line.strip())
        coverage[split] = {"images": len(subset), "boxes": boxes, "polygons": polygons,
                           "coverage": polygons / boxes if boxes else None}
    failures_path = out / "failures.json"
    failures_path.write_text(json.dumps(failures, indent=2, ensure_ascii=False), encoding="utf-8")

    total = coverage["total"]
    fallback_entries = ([json.loads(line) for line in fallbacks_log.read_text(encoding="utf-8").splitlines()]
                        if fallbacks_log.is_file() else [])
    fallback_boxes = sum(entry["boxes"] for entry in fallback_entries)
    sam_coverage = (total["polygons"] - fallback_boxes) / total["boxes"] if total["boxes"] else None
    print(f"Cobertura: {total['polygons']}/{total['boxes']} cajas ({total['coverage']:.2%}); "
          f"{fallback_boxes} con el rectángulo de la caja porque SAM no dio máscara (máscaras de SAM: "
          f"{sam_coverage:.2%}). Imágenes fallidas en esta corrida: {len(failures)} (detalle en {failures_path}).")
    if seconds:
        print(f"Tiempo por imagen: media {statistics.mean(seconds):.3f} s, p95 {np.percentile(seconds, 95):.3f} s.")
    if args.no_log or not seconds:
        return 0

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    path = log_run(
        epic="E3", kind="analysis",
        run_id=args.run_id or f"sam-masks-{Path(args.weights).stem}",
        model={"name": Path(args.weights).stem, "task": "segment", "weights_url": None},
        hyperparams={"imgsz": args.imgsz, "prompt": "cajas del dataset"},
        metrics={
            "coverage": total["coverage"], "input_boxes": total["boxes"], "output_polygons": total["polygons"],
            "images": total["images"], "failed_images": len(failures),
            "box_fallbacks": fallback_boxes, "sam_coverage": sam_coverage,
            "seconds_per_image_mean": statistics.mean(seconds),
            "seconds_per_image_p50": float(np.percentile(seconds, 50)),
            "seconds_per_image_p95": float(np.percentile(seconds, 95)),
        },
        hardware={"device": str(device)},
        notes=f"Máscaras de todo el dataset con {args.weights} desde las cajas; salida fuera del repo.",
        extra={"coverage_per_split": coverage, "images_processed_this_run": len(seconds),
               "wall_seconds": time.perf_counter() - started_all, "failures": failures,
               "fallback_images": len(fallback_entries),
               "ultralytics_version": ultralytics.__version__},
    )
    print(f"Registro: {path.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
