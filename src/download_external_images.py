#!/usr/bin/env python3
"""Baja las imágenes externas de `data/external_images.json` y verifica su SHA-256 (T4.1).

Son fotos que no vienen del dataset, para ver cómo se comportan los modelos fuera de su dominio. No se versionan:
el manifiesto guarda de dónde sale cada una, su autor, su licencia, la clase esperada y su hash, y este script las
deja en `data/external/`. Las fotos propias del grupo no tienen `url`: se copian a mano desde la carpeta que indica
su campo `source` y el script solo las verifica.

Cada imagen se verifica primero por el SHA-256 del archivo y, si no coincide, por `content_sha256`: el hash del
JPEG sin los segmentos de metadatos (APPn y COM). Pexels a veces sirve la misma foto con los metadatos en otro
orden (pasó con `pexels-cardboard-03`): los píxeles no cambian, pero el hash del archivo sí. El hash del contenido
cubre las tablas de cuantización y Huffman, el encabezado del cuadro y los datos comprimidos, así que no depende
del decodificador instalado y cualquier cambio en la imagen lo rompe.

Uso (desde la raíz del repo):

    python src/download_external_images.py                 # baja las que falten y verifica todas
    python src/download_external_images.py --verify-only   # solo verifica, sin descargar

Códigos de salida: 0 todo bien, 1 falta alguna imagen o no coincide su hash.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from download_video import REPO_ROOT, ensure, sha256
from utils.log_run import CLASSES

MANIFEST = REPO_ROOT / "data" / "external_images.json"
DEST = REPO_ROOT / "data" / "external"
REQUIRED_KEYS = {"id", "file", "expected_class", "author", "license", "sha256"}


def jpeg_content_sha256(path: Path) -> str | None:
    """SHA-256 del JPEG sin los segmentos APPn (EXIF, XMP, IPTC, ICC) ni COM. None si no es un JPEG válido."""
    data = path.read_bytes()
    if data[:2] != b"\xff\xd8":
        return None
    digest = hashlib.sha256(data[:2])
    pos = 2
    while pos + 4 <= len(data):
        if data[pos] != 0xFF:
            return None
        marker = data[pos + 1]
        if marker == 0xFF:  # relleno entre segmentos
            pos += 1
            continue
        length = int.from_bytes(data[pos + 2:pos + 4], "big")
        end = pos + 2 + length
        if length < 2 or end > len(data):
            return None
        if marker == 0xDA:  # SOS: desde acá van los datos comprimidos hasta el final
            digest.update(data[pos:])
            return digest.hexdigest()
        if not (0xE0 <= marker <= 0xEF or marker == 0xFE):
            digest.update(data[pos:end])
        pos = end
    return None


def matches_image(path: Path, image: dict[str, Any]) -> bool:
    if sha256(path) == image["sha256"]:
        return True
    expected = image.get("content_sha256")
    return expected is not None and jpeg_content_sha256(path) == expected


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
    errors = [e for image in images if (e := ensure(image, args.dest, args.verify_only, matches=matches_image))]
    for error in errors:
        print(error, file=sys.stderr)
    if not errors:
        print(f"{len(images)} imágenes verificadas en {args.dest}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
