#!/usr/bin/env python3
"""Descarga y verifica el dataset 'Garbage Classification 3' de Roboflow (versión 2, formato YOLO11).

Uso (desde la raíz del repo):

    python src/download_dataset.py            # descarga en data/raw/garbage-classification-3-v2
    python src/download_dataset.py --verify-only --dest "<carpeta>"   # solo verifica, sin descargar

La clave de la API (Roboflow -> Settings -> API Keys, cuenta gratuita) se toma de:
  1. la variable de entorno ROBOFLOW_API_KEY, si está definida; si no,
  2. el archivo .env de la raíz del repo, con una línea  ROBOFLOW_API_KEY=<tu clave>
     (el .env está en el .gitignore: nunca se versiona; ver .env.example).
La clave nunca se escribe en el repo ni se imprime.

El script es idempotente: si el dataset ya está en el destino y pasa la verificación, no descarga nada.

Códigos de salida: 0 todo bien, 1 la verificación falló, 2 error de configuración (por ejemplo, falta la clave).
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path
from typing import Callable, Mapping

import yaml

# Dataset: https://universe.roboflow.com/material-identification/garbage-classification-3/dataset/2
WORKSPACE = "material-identification"
PROJECT = "garbage-classification-3"
VERSION = 2
EXPORT_FORMAT = "yolov11"

DEFAULT_DEST = Path("data/raw/garbage-classification-3-v2")

# Conteos del dataset original (imágenes y etiquetas por partición).
EXPECTED_COUNTS: Mapping[str, int] = {"train": 7324, "valid": 2098, "test": 1042}
EXPECTED_CLASSES = ["BIODEGRADABLE", "CARDBOARD", "GLASS", "METAL", "PAPER", "PLASTIC"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

API_KEY_ENV = "ROBOFLOW_API_KEY"
ENV_FILE = Path(__file__).resolve().parents[1] / ".env"  # raíz del repo


def read_env_file(path: Path) -> dict[str, str]:
    """Lee un .env simple: líneas CLAVE=valor, con comentarios (#), `export` opcional y comillas opcionales.

    Se implementa a mano para no sumar una dependencia. Si el archivo no existe, devuelve {}.
    """
    if not path.is_file():
        return {}
    values: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        key, sep, value = line.partition("=")
        if not sep or not key.strip():
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key.strip()] = value
    return values


def get_api_key(env: Mapping[str, str] = os.environ, env_file: Path = ENV_FILE) -> str | None:
    """La variable de entorno tiene prioridad sobre el .env. Devuelve None si no hay clave en ninguno."""
    return env.get(API_KEY_ENV) or read_env_file(env_file).get(API_KEY_ENV) or None


def verify_dataset(
    dest: Path,
    expected_counts: Mapping[str, int] = EXPECTED_COUNTS,
    expected_classes: list[str] = EXPECTED_CLASSES,
) -> list[str]:
    """Devuelve la lista de problemas encontrados. Lista vacía = el dataset está completo y es el esperado."""
    problems: list[str] = []
    if not dest.is_dir():
        return [f"no existe la carpeta {dest}"]

    data_yaml = dest / "data.yaml"
    if not data_yaml.is_file():
        problems.append("falta data.yaml")
    else:
        config = yaml.safe_load(data_yaml.read_text()) or {}
        if config.get("names") != expected_classes:
            problems.append(f"las clases de data.yaml no son las esperadas: {config.get('names')}")
        if config.get("nc") != len(expected_classes):
            problems.append(f"nc de data.yaml es {config.get('nc')}, se esperaba {len(expected_classes)}")

    for split, expected in expected_counts.items():
        images_dir, labels_dir = dest / split / "images", dest / split / "labels"
        if not images_dir.is_dir() or not labels_dir.is_dir():
            problems.append(f"{split}: faltan las carpetas images/ o labels/")
            continue
        images = [p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS]
        labels = list(labels_dir.glob("*.txt"))
        if len(images) != expected:
            problems.append(f"{split}: {len(images)} imágenes, se esperaban {expected}")
        if len(labels) != len(images):
            problems.append(f"{split}: {len(labels)} etiquetas para {len(images)} imágenes")
        missing = {p.stem for p in images} - {p.stem for p in labels}
        if missing:
            problems.append(f"{split}: {len(missing)} imágenes sin etiqueta")
    return problems


def download(api_key: str, target: Path) -> None:
    """Baja el dataset de Roboflow a `target`. Importa roboflow acá para que verificar no lo requiera."""
    from roboflow import Roboflow

    project = Roboflow(api_key=api_key).workspace(WORKSPACE).project(PROJECT)
    project.version(VERSION).download(EXPORT_FORMAT, location=str(target))


def _summary(dest: Path, expected_counts: Mapping[str, int]) -> str:
    return ", ".join(f"{split} {n}" for split, n in expected_counts.items())


def main(
    argv: list[str] | None = None,
    downloader: Callable[[str, Path], None] = download,
    expected_counts: Mapping[str, int] = EXPECTED_COUNTS,
    env_file: Path = ENV_FILE,
) -> int:
    parser = argparse.ArgumentParser(description="Descarga y verifica el dataset Garbage Classification 3.")
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST, help=f"carpeta destino (por defecto {DEFAULT_DEST})")
    parser.add_argument("--force", action="store_true", help="volver a descargar aunque ya exista y esté bien")
    parser.add_argument("--verify-only", action="store_true", help="solo verificar la carpeta, sin descargar")
    args = parser.parse_args(argv)
    dest: Path = args.dest

    if args.verify_only or (dest.exists() and not args.force):
        problems = verify_dataset(dest, expected_counts)
        if not problems:
            print(f"OK: {dest} ya está completo ({_summary(dest, expected_counts)} imágenes). No se descarga nada.")
            return 0
        print(f"La carpeta {dest} no pasa la verificación:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        if not args.verify_only:
            print("Usá --force para descargarlo de nuevo (reemplaza la carpeta solo si la descarga nueva verifica).", file=sys.stderr)
        return 1

    api_key = get_api_key(os.environ, env_file)
    if not api_key:
        print(
            f"No encontré la clave de Roboflow ({API_KEY_ENV}).\n"
            "Creá una cuenta gratuita en Roboflow y copiá tu clave (Settings -> API Keys). Después, una de dos:\n"
            f"  - copiá .env.example a .env y completá la línea  {API_KEY_ENV}=<tu clave>\n"
            f'  - o definila en la terminal:  export {API_KEY_ENV}="<tu clave>"',
            file=sys.stderr,
        )
        return 2

    # Se descarga a una carpeta temporal y recién se instala si verifica: nunca se pierde un dataset bueno.
    tmp = dest.with_name(dest.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Descargando {PROJECT} v{VERSION} ({EXPORT_FORMAT}) en {dest} ...")
    downloader(api_key, tmp)

    problems = verify_dataset(tmp, expected_counts)
    if problems:
        print("La descarga no pasa la verificación; no se instala:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        shutil.rmtree(tmp, ignore_errors=True)
        return 1

    if dest.exists():
        shutil.rmtree(dest)
    tmp.rename(dest)
    print(f"OK: dataset descargado y verificado en {dest} ({_summary(dest, expected_counts)} imágenes).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
