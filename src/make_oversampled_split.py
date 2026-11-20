#!/usr/bin/env python3
"""Arma una variante del dataset con el train sobremuestreado por clase rara (T2.4).

Uso (desde la raíz del repo, con el split ya armado por `src/build_yolo_split.py`):

    python src/make_oversampled_split.py            # escribe data/processed/garbage-resplit-rfs/

Es *repeat factor sampling* (como en LVIS) calculado con la frecuencia de **instancias** de cada clase en train:
el factor de la clase c es `max(1, sqrt(t / f_c))`, con `f_c` la fracción de instancias de c y `t = 1/6` (el reparto
uniforme entre las seis clases). El factor de una imagen es el mayor de las clases que contiene. Un factor fraccionario
se redondea al azar con la semilla 42, así que el resultado es siempre el mismo.

No copia imágenes: el `data.yaml` nuevo apunta a las carpetas de valid y test originales, y su `train` es una lista de
rutas (`train.txt`) donde cada imagen aparece tantas veces como su factor. Valid, test y `data/splits.json` no cambian:
el `split_hash` de los registros es el mismo, y la comparación contra el baseline sigue siendo válida.

Se usa con `python src/train.py --config <config> --data data/processed/garbage-resplit-rfs/data.yaml`.
Códigos de salida: 0 todo bien, 1 falta el split de entrada.
"""
from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path
from typing import Mapping, Sequence

import yaml

SEED = 42
CLASSES = ["BIODEGRADABLE", "CARDBOARD", "GLASS", "METAL", "PAPER", "PLASTIC"]
DEFAULT_SOURCE = Path("data/processed/garbage-resplit")
DEFAULT_DEST = Path("data/processed/garbage-resplit-rfs")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def read_classes(label_file: Path) -> list[int]:
    """Clases de las etiquetas YOLO de un archivo (una por instancia)."""
    if not label_file.is_file():
        return []
    return [int(line.split()[0]) for line in label_file.read_text().splitlines() if line.strip()]


def class_repeat_factors(instances: Sequence[int], target: float | None = None) -> list[float]:
    """Factor de repetición por clase: max(1, sqrt(t / f_c)) con f_c la fracción de instancias. t por defecto: 1/nc."""
    total = sum(instances)
    t = target if target is not None else 1 / len(instances)
    return [max(1.0, math.sqrt(t / (n / total))) if n else 1.0 for n in instances]


def image_repeat_factor(classes: Sequence[int], factors: Sequence[float]) -> float:
    """Factor de una imagen: el de su clase más rara. Una imagen sin etiquetas vale 1."""
    return max((factors[c] for c in set(classes)), default=1.0)


def copies(factor: float, rng: random.Random) -> int:
    """Copias de una imagen: la parte entera del factor y una más con probabilidad igual a la parte fraccionaria."""
    whole = int(factor)
    return whole + (1 if rng.random() < factor - whole else 0)


def build_list(images: Mapping[str, Sequence[int]], factors: Sequence[float], seed: int = SEED) -> list[str]:
    """Lista de imágenes con repeticiones, en orden estable. `images`: {ruta: clases de sus instancias}."""
    rng = random.Random(seed)
    out: list[str] = []
    for path in sorted(images):
        out.extend([path] * copies(image_repeat_factor(images[path], factors), rng))
    return out


def instance_share(images: Mapping[str, Sequence[int]], listing: Sequence[str], nc: int = len(CLASSES)) -> list[float]:
    """Fracción de instancias de cada clase en la lista (con repeticiones)."""
    counts = [0] * nc
    for path in listing:
        for c in images[path]:
            counts[c] += 1
    total = sum(counts)
    return [n / total for n in counts] if total else counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train sobremuestreado por clase rara (repeat factor sampling).")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help=f"dataset del split (por defecto {DEFAULT_SOURCE})")
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST, help=f"carpeta de salida (por defecto {DEFAULT_DEST})")
    parser.add_argument("--target", type=float, help="frecuencia objetivo t (por defecto 1/6)")
    args = parser.parse_args(argv)

    source = args.source.resolve()
    images_dir, labels_dir = source / "train" / "images", source / "train" / "labels"
    if not images_dir.is_dir():
        print(f"No encuentro {images_dir}. Armá el split con src/build_yolo_split.py.", file=sys.stderr)
        return 1

    images = {str(p): read_classes(labels_dir / f"{p.stem}.txt")
              for p in sorted(images_dir.iterdir()) if p.suffix.lower() in IMAGE_SUFFIXES}
    instances = [sum(c == k for cs in images.values() for c in cs) for k in range(len(CLASSES))]
    factors = class_repeat_factors(instances, args.target)
    listing = build_list(images, factors)

    dest = args.dest.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "train.txt").write_text("\n".join(listing) + "\n")
    (dest / "data.yaml").write_text(
        "# Generado por src/make_oversampled_split.py. No editar a mano.\n"
        + yaml.safe_dump({"path": str(dest), "train": str(dest / "train.txt"),
                          "val": str(source / "valid" / "images"), "test": str(source / "test" / "images"),
                          "nc": len(CLASSES), "names": CLASSES}, sort_keys=False, allow_unicode=True))

    share_before = [n / sum(instances) for n in instances]
    share_after = instance_share(images, listing)
    print(f"Train: {len(images)} imágenes -> {len(listing)} con repeticiones (x{len(listing) / len(images):.2f}). Escrito en {dest}")
    print(f"{'clase':<14}{'factor':>8}{'% instancias antes':>20}{'% después':>12}")
    for k, name in enumerate(CLASSES):
        print(f"{name:<14}{factors[k]:>8.2f}{100 * share_before[k]:>19.1f}%{100 * share_after[k]:>11.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
