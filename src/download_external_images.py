#!/usr/bin/env python3
"""Baja las imágenes externas de `data/external_images.json` y verifica su SHA-256 (T4.1).

Son fotos que no vienen del dataset, para ver cómo se comportan los modelos fuera de su dominio. No se versionan:
el manifiesto guarda de dónde sale cada una, su autor, su licencia, la clase esperada y su hash, y este script las
deja en `data/external/`. Las fotos propias del grupo no tienen `url`: se copian a mano desde la carpeta que indica
su campo `source` y el script solo las verifica.

Uso (desde la raíz del repo):

    python src/download_external_images.py                 # baja las que falten y verifica todas
    python src/download_external_images.py --verify-only   # solo verifica, sin descargar

Códigos de salida: 0 todo bien, 1 falta alguna imagen o no coincide su hash.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from download_video import REPO_ROOT, ensure
from utils.log_run import CLASSES

MANIFEST = REPO_ROOT / "data" / "external_images.json"
DEST = REPO_ROOT / "data" / "external"
REQUIRED_KEYS = {"id", "file", "expected_class", "author", "license", "sha256"}


def load_manifest(path: Path = MANIFEST) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    images = data.get("images")
    if not isinstance(images, list) or not images:
        raise ValueError(f"{path}: falta la lista `images`")
    problems = []
    seen: set[str] = set()
    for i, image in enumerate(images):
        missing = REQUIRED_KEYS - set(image)
        if missing:
            problems.append(f"imagen {i}: faltan {sorted(missing)}")
        if image.get("id") in seen:
            problems.append(f"id repetido: {image.get('id')!r}")
        seen.add(image.get("id"))
        if image.get("expected_class") not in CLASSES:
            problems.append(f"{image.get('id')}: expected_class tiene que ser una de {list(CLASSES)}")
        if not image.get("url") and not image.get("source"):
            problems.append(f"{image.get('id')}: necesita `url` o `source` (de dónde se copia)")
    if problems:
        raise ValueError(f"{path}: " + "; ".join(problems))
    return images


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Baja y verifica las imágenes externas (data/external_images.json).")
    parser.add_argument("--verify-only", action="store_true", help="solo verificar, sin descargar")
    parser.add_argument("--dest", type=Path, default=DEST, help=f"carpeta destino (por defecto {DEST.relative_to(REPO_ROOT)})")
    args = parser.parse_args(argv)

    try:
        images = load_manifest()
    except (OSError, ValueError) as exc:
        print(f"Manifiesto inválido: {exc}", file=sys.stderr)
        return 1
    errors = [e for image in images if (e := ensure(image, args.dest, args.verify_only))]
    for error in errors:
        print(error, file=sys.stderr)
    if not errors:
        print(f"{len(images)} imágenes verificadas en {args.dest}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
