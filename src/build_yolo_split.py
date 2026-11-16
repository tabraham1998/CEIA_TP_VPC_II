#!/usr/bin/env python3
"""Arma el dataset en formato YOLO a partir del manifiesto `data/splits.json` (T1.3).

Uso (desde la raíz del repo):

    python src/build_yolo_split.py                 # enlaces simbólicos en data/processed/garbage-resplit
    python src/build_yolo_split.py --copy          # copia los archivos (por ejemplo, para subir a Colab o Drive)

Crea `<dest>/{train,valid,test}/{images,labels}` y un `data.yaml` listo para Ultralytics. Las imágenes se toman
del dataset descargado con `src/download_dataset.py`, sin importar en qué partición original estaban.

Es idempotente: si el destino ya existe, lo reemplaza. Nunca toca `data/raw/`.
Códigos de salida: 0 todo bien, 1 el manifiesto no coincide con el dataset descargado.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

DEFAULT_MANIFEST = Path("data/splits.json")
DEFAULT_SOURCE = Path("data/raw/garbage-classification-3-v2")
DEFAULT_DEST = Path("data/processed/garbage-resplit")
SOURCE_SPLITS = ("train", "valid", "test")


def index_source(source: Path) -> dict[str, tuple[Path, Path]]:
    """nombre de imagen -> (imagen, etiqueta) en el dataset descargado, sin importar la partición original."""
    index: dict[str, tuple[Path, Path]] = {}
    for split in SOURCE_SPLITS:
        images_dir = source / split / "images"
        if not images_dir.is_dir():
            continue
        for image in images_dir.iterdir():
            index[image.name] = (image, source / split / "labels" / f"{image.stem}.txt")
    return index


def check_manifest(manifest: dict, index: dict[str, tuple[Path, Path]]) -> list[str]:
    """Problemas entre el manifiesto y el dataset descargado. Lista vacía = se puede armar."""
    problems: list[str] = []
    seen: dict[str, str] = {}
    for split, names in manifest["splits"].items():
        for name in names:
            if name in seen:
                problems.append(f"{name} está en {seen[name]} y en {split}")
            seen[name] = split
            if name not in index:
                problems.append(f"{name} ({split}) no está en el dataset descargado")
            elif not index[name][1].is_file():
                problems.append(f"{name} ({split}) no tiene etiqueta")
    stats = manifest.get("stats", {})
    for split, names in manifest["splits"].items():
        expected = stats.get(split, {}).get("images")
        if expected is not None and expected != len(names):
            problems.append(f"{split}: el manifiesto lista {len(names)} imágenes pero sus stats dicen {expected}")
    return problems


def _place(src: Path, dst: Path, copy: bool) -> None:
    if copy:
        shutil.copy2(src, dst)
    else:
        os.symlink(src.resolve(), dst)


def build(manifest: dict, source: Path, dest: Path, copy: bool = False) -> dict[str, int]:
    """Arma el dataset en `dest` y devuelve la cantidad de imágenes por partición."""
    index = index_source(source)
    problems = check_manifest(manifest, index)
    if problems:
        raise ValueError("El manifiesto no coincide con el dataset descargado:\n" + "\n".join(f"  - {p}" for p in problems[:20]))

    if dest.exists():
        shutil.rmtree(dest)
    counts: dict[str, int] = {}
    for split, names in manifest["splits"].items():
        (dest / split / "images").mkdir(parents=True)
        (dest / split / "labels").mkdir(parents=True)
        for name in names:
            image, label = index[name]
            _place(image, dest / split / "images" / image.name, copy)
            _place(label, dest / split / "labels" / label.name, copy)
        counts[split] = len(names)

    classes = manifest["dataset"]["classes"]
    data_yaml = (
        "# Generado por src/build_yolo_split.py a partir de data/splits.json. No editar a mano.\n"
        f"path: {dest.resolve()}\n"
        "train: train/images\n"
        "val: valid/images\n"
        "test: test/images\n"
        f"nc: {len(classes)}\n"
        f"names: {json.dumps(classes)}\n"
    )
    (dest / "data.yaml").write_text(data_yaml, encoding="utf-8")
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Arma el dataset YOLO a partir de data/splits.json.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help="dataset descargado")
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST, help=f"carpeta destino (por defecto {DEFAULT_DEST})")
    parser.add_argument("--copy", action="store_true", help="copiar los archivos en vez de crear enlaces simbólicos")
    args = parser.parse_args(argv)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    try:
        counts = build(manifest, args.source, args.dest, args.copy)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1
    summary = ", ".join(f"{split} {n}" for split, n in counts.items())
    print(f"OK: dataset armado en {args.dest} ({summary} imágenes). Usá {args.dest / 'data.yaml'} para entrenar.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
