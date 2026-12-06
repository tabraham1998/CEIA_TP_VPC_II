#!/usr/bin/env python3
"""Baja los videos fuente de la demo listados en `data/videos.json` y verifica su SHA-256 (T4.2).

Los videos no se versionan (pesan decenas de MB): el manifiesto guarda de dónde sale cada uno, su autor, su
licencia y su hash, y este script deja los archivos en `data/videos/`. Así todo el grupo, y Colab, usan
exactamente los mismos archivos.

Uso (desde la raíz del repo):

    python src/download_video.py                      # baja los que falten y verifica todos
    python src/download_video.py --id man-sorting-9323257
    python src/download_video.py --verify-only        # solo verifica, sin descargar

Un video sin `url` en el manifiesto (por ejemplo, uno grabado por el grupo) no se puede bajar: hay que copiarlo
a mano desde la carpeta que indica su campo `source` y el script solo lo verifica.

Códigos de salida: 0 todo bien, 1 falta algún video o no coincide su hash.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Any, Callable, Mapping

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = REPO_ROOT / "data" / "videos.json"
DEST = REPO_ROOT / "data" / "videos"
REQUIRED_KEYS = {"id", "file", "author", "license", "sha256"}
USER_AGENT = "Mozilla/5.0 (compatible; tp-vpc2-downloader)"  # algunos CDN rechazan el User-Agent por defecto


def load_manifest(path: Path = MANIFEST) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    videos = data.get("videos")
    if not isinstance(videos, list) or not videos:
        raise ValueError(f"{path}: falta la lista `videos`")
    problems = []
    seen: set[str] = set()
    for i, video in enumerate(videos):
        missing = REQUIRED_KEYS - set(video)
        if missing:
            problems.append(f"video {i}: faltan {sorted(missing)}")
        if video.get("id") in seen:
            problems.append(f"id repetido: {video.get('id')!r}")
        seen.add(video.get("id"))
        if not video.get("url") and not video.get("source"):
            problems.append(f"{video.get('id')}: necesita `url` o `source` (de dónde se copia)")
    if problems:
        raise ValueError(f"{path}: " + "; ".join(problems))
    return videos


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def http_download(url: str, target: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response, open(target, "wb") as out:
        shutil.copyfileobj(response, out)


def matches_file_hash(path: Path, entry: Mapping[str, Any]) -> bool:
    return sha256(path) == entry["sha256"]


def ensure(
    video: Mapping[str, Any],
    dest: Path,
    verify_only: bool,
    downloader: Callable[[str, Path], None] = http_download,
    matches: Callable[[Path, Mapping[str, Any]], bool] = matches_file_hash,
) -> str | None:
    """Deja el archivo en `dest` y lo verifica con `matches` (por defecto, el SHA-256 del archivo entero).

    Devuelve un mensaje de error, o None si está bien.
    """
    target = dest / video["file"]
    if target.is_file():
        if matches(target, video):
            return None
        if verify_only or not video.get("url"):
            return f"{video['id']}: el SHA-256 de {target} no coincide con el manifiesto"
        print(f"{video['id']}: el archivo no coincide con el manifiesto, se vuelve a bajar")
    elif verify_only:
        return f"{video['id']}: no está {target}"
    if not video.get("url"):
        return f"{video['id']}: no se descarga; copialo a {target} desde {video['source']}"

    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        partial = Path(tmp) / video["file"]
        print(f"{video['id']}: bajando {video['url']} ...")
        downloader(video["url"], partial)
        if not matches(partial, video):
            got = sha256(partial)
            return f"{video['id']}: el SHA-256 de la descarga ({got[:12]}…) no coincide con el manifiesto"
        partial.replace(target)
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Baja y verifica los videos fuente de la demo (data/videos.json).")
    parser.add_argument("--id", action="append", help="solo este video (se puede repetir)")
    parser.add_argument("--verify-only", action="store_true", help="solo verificar, sin descargar")
    parser.add_argument("--dest", type=Path, default=DEST, help=f"carpeta destino (por defecto {DEST.relative_to(REPO_ROOT)})")
    args = parser.parse_args(argv)

    try:
        videos = load_manifest()
    except (OSError, ValueError) as exc:
        print(f"Manifiesto inválido: {exc}", file=sys.stderr)
        return 1
    if args.id:
        unknown = set(args.id) - {v["id"] for v in videos}
        if unknown:
            print(f"ids desconocidos: {sorted(unknown)}", file=sys.stderr)
            return 1
        videos = [v for v in videos if v["id"] in args.id]

    errors = [e for v in videos if (e := ensure(v, args.dest, args.verify_only))]
    for error in errors:
        print(error, file=sys.stderr)
    if not errors:
        print(f"{len(videos)} videos verificados en {args.dest}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
