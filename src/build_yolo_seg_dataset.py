#!/usr/bin/env python3
"""Arma el dataset de segmentación en formato YOLO-seg (T3.3).

Parte del split de T1.3 (`data/processed/garbage-resplit`) y de las máscaras de SAM-B de T3.1 (el zip del release
`masks-t3.1`, descomprimido) y deja, en `--dest`, la estructura que espera Ultralytics:

    <dest>/{train,valid,test}/{images,labels}   y   <dest>/data.yaml

Cada etiqueta es una fila por objeto: `clase x1 y1 x2 y2 …` con coordenadas normalizadas. Las imágenes son
enlaces simbólicos al dataset (o copias con `--copy`).

Se excluyen las máscaras descartadas en T3.2 (`mask_checks.flag_reasons`: vacías, rectángulos de reserva, muy
chicas o grandes respecto de su caja, o repartidas en piezas). Si una imagen se queda sin ninguna máscara, o SAM
no generó su etiqueta (`failures.json`), la imagen se saca del dataset: dejarla con una etiqueta vacía le enseñaría
al modelo que sus objetos son fondo. El conteo de lo excluido queda en `results/E3/dataset-yolo-seg.json`.

Uso:

    python src/build_yolo_seg_dataset.py --masks ~/ceia_sam_masks/sam_b

Es determinista e idempotente: si el destino existe, lo reemplaza.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mask_checks import flag_reasons, image_size, mask_features  # noqa: E402
from mask_review import CLASSES, DEFAULT_DATASET, SPLITS, read_labels  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DEST = REPO_ROOT / "data" / "processed" / "garbage-seg"


def format_row(cls: int, coords: list[float]) -> str:
    return f"{cls} " + " ".join(f"{v:.6f}" for v in coords)


def select_masks(boxes: list, polys: list, size: tuple[int, int]) -> tuple[list[str], Counter]:
    """Filas YOLO-seg que se conservan de una imagen y cuántas máscaras se descartan, por motivo."""
    kept: list[str] = []
    dropped: Counter = Counter()
    for (cls_b, box), (cls_p, poly) in zip(boxes, polys):
        reasons = flag_reasons(mask_features(poly, box, size))
        if cls_b != cls_p:
            reasons = reasons + ["clase distinta entre caja y máscara"]
        if reasons:
            dropped.update(reasons[:1])  # un solo motivo por máscara, el primero
            dropped["total"] += 1
        else:
            kept.append(format_row(cls_p, poly))
    return kept, dropped


def _place(src: Path, dst: Path, copy: bool) -> None:
    if copy:
        shutil.copy2(src, dst)
    else:
        os.symlink(src.resolve(), dst)


def build(dataset: Path, masks: Path, dest: Path, copy: bool = False) -> dict:
    if dest.exists():
        shutil.rmtree(dest)
    failures = {(f["split"], f["image"]) for f in json.loads((masks / "failures.json").read_text(encoding="utf-8"))} \
        if (masks / "failures.json").is_file() else set()
    stats: dict = {"images_in": 0, "images_out": 0, "masks_in": 0, "masks_out": 0, "images_dropped_failure": 0,
                   "images_dropped_no_masks": 0, "images_with_fewer_masks": 0, "dropped_by_reason": Counter(),
                   "per_split": {}, "masks_out_by_class": Counter(), "masks_in_by_class": Counter()}
    for split in SPLITS:
        (dest / split / "images").mkdir(parents=True)
        (dest / split / "labels").mkdir(parents=True)
        s = {"images_in": 0, "images_out": 0, "masks_out": 0}
        for image in sorted((dataset / split / "images").iterdir()):
            label = dataset / split / "labels" / f"{image.stem}.txt"
            mask_label = masks / split / "labels" / f"{image.stem}.txt"
            boxes = read_labels(label)
            s["images_in"] += 1
            stats["images_in"] += 1
            stats["masks_in"] += len(boxes)
            stats["masks_in_by_class"].update(CLASSES[c] for c, _ in boxes)
            if (split, image.name) in failures or not mask_label.is_file():
                stats["images_dropped_failure"] += 1
                continue
            polys = read_labels(mask_label)
            if len(polys) != len(boxes):
                stats["images_dropped_failure"] += 1
                continue
            kept, dropped = select_masks(boxes, polys, image_size(image))
            stats["dropped_by_reason"].update({k: v for k, v in dropped.items() if k != "total"})
            if not kept:
                stats["images_dropped_no_masks"] += 1
                continue
            if len(kept) < len(boxes):
                stats["images_with_fewer_masks"] += 1
            _place(image, dest / split / "images" / image.name, copy)
            (dest / split / "labels" / f"{image.stem}.txt").write_text("\n".join(kept) + "\n", encoding="utf-8")
            s["images_out"] += 1
            s["masks_out"] += len(kept)
            stats["images_out"] += 1
            stats["masks_out"] += len(kept)
            stats["masks_out_by_class"].update(CLASSES[int(r.split()[0])] for r in kept)
        stats["per_split"][split] = s
    names = json.dumps(CLASSES)
    (dest / "data.yaml").write_text(
        "# Generado por src/build_yolo_seg_dataset.py (T3.3). No editar a mano.\n"
        f"path: {dest.resolve()}\ntrain: train/images\nval: valid/images\ntest: test/images\n"
        f"nc: {len(CLASSES)}\nnames: {names}\n", encoding="utf-8")
    stats["masks_dropped"] = stats["masks_in"] - stats["masks_out"]
    return stats


def verify_labels(dest: Path) -> list[str]:
    """Problemas de formato en las etiquetas: columnas impares, menos de 3 puntos o coordenadas fuera de [0, 1]."""
    problems = []
    for label in sorted(dest.glob("*/labels/*.txt")):
        for n, line in enumerate(label.read_text(encoding="utf-8").splitlines(), 1):
            parts = line.split()
            coords = [float(v) for v in parts[1:]]
            if len(parts) < 7 or len(coords) % 2:
                problems.append(f"{label.name}:{n}: fila con {len(parts)} columnas")
            elif any(not 0.0 <= v <= 1.0 for v in coords):
                problems.append(f"{label.name}:{n}: coordenada fuera de [0, 1]")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Arma el dataset YOLO-seg (T3.3).")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--masks", type=Path, default=Path.home() / "ceia_sam_masks" / "sam_b",
                        help="máscaras de SAM-B (el zip del release masks-t3.1 descomprimido)")
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    parser.add_argument("--copy", action="store_true", help="copiar las imágenes en vez de enlazarlas")
    parser.add_argument("--no-log", action="store_true", help="no registrar en results/")
    args = parser.parse_args(argv)

    stats = build(args.dataset, args.masks, args.dest, args.copy)
    problems = verify_labels(args.dest)
    if problems:
        print("\n".join(problems[:20]), file=sys.stderr)
        return 1
    stats["dropped_by_reason"] = dict(stats["dropped_by_reason"])
    stats["masks_in_by_class"] = dict(stats["masks_in_by_class"])
    stats["masks_out_by_class"] = dict(stats["masks_out_by_class"])
    print(json.dumps(stats, indent=1, ensure_ascii=False))
    if not args.no_log:
        from utils.log_run import log_run

        path = log_run("E3", "analysis", run_id="dataset-yolo-seg", model={"name": "sam_b", "task": "segment"},
                       metrics=stats, notes="T3.3: dataset YOLO-seg sin las máscaras descartadas en T3.2.")
        print(f"OK: {path}")
    print(f"OK: dataset en {args.dest}. Usá {args.dest / 'data.yaml'} para entrenar.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
