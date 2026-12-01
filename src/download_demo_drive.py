#!/usr/bin/env python3
"""Descarga todo el contenido de la carpeta de Drive usada para la demo (T4.4).

Uso desde la raíz del repo:

    python src/download_demo_drive.py
    python src/download_demo_drive.py --dest data/videos/otra-carpeta
    python src/download_demo_drive.py --url <enlace-de-otra-carpeta>

La carpeta debe estar compartida como "Cualquier persona con el enlace". Los archivos quedan
localmente en `data/videos/drive-demo/`, que no se versiona en Git.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DRIVE_FOLDER_URL = "https://drive.google.com/drive/u/0/folders/1aQeC8aQ3Otld2Y-7SdJAtJHygmiaH4HT"
DEFAULT_DEST = REPO_ROOT / "data" / "videos" / "drive-demo"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Descarga los videos de prueba desde Google Drive.")
    parser.add_argument("--url", default=DRIVE_FOLDER_URL, help="enlace compartido de la carpeta")
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST, help="carpeta local de destino")
    args = parser.parse_args(argv)

    try:
        import gdown
    except ImportError:
        print("Falta gdown. Instalalo con `pip install -r requirements.txt`.", file=sys.stderr)
        return 1

    dest = args.dest if args.dest.is_absolute() else REPO_ROOT / args.dest
    dest.mkdir(parents=True, exist_ok=True)
    print(f"Descargando el contenido de Drive en {dest} ...")
    try:
        downloaded = gdown.download_folder(
            url=args.url,
            output=str(dest),
            quiet=False,
            use_cookies=False,
            resume=True,
            retries=3,
        )
    except Exception as exc:  # gdown raises DownloadError for permission and transfer failures
        print(
            f"Falló la descarga desde Drive: {exc}\n"
            "Revisá que la carpeta permita acceso a cualquier persona con el enlace y que el enlace sea válido.",
            file=sys.stderr,
        )
        return 1

    if not downloaded:
        print("Drive no devolvió archivos para descargar; revisá el contenido y los permisos de la carpeta.", file=sys.stderr)
        return 1
    print(f"Descarga completa: {len(downloaded)} archivos en {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
