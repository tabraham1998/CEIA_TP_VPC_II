#!/usr/bin/env python3
"""Genera `paper/generated/datos.tex`: las cifras del paper como macros de LaTeX (T5.2).

Ningún número del informe se escribe a mano (AGENTS.md, reglas 2.7 y 9): el texto usa macros como
`\\NumImagenes` y este script las calcula desde los archivos versionados del repo (el manifiesto del split,
los YAML de `configs/` y los JSON de `results/`).

Uso (desde la raíz del repo):

    python src/paper_numbers.py          # regenera paper/generated/datos.tex
    python src/paper_numbers.py --check  # falla si el archivo versionado no coincide con lo que se generaría

Para sumar una cifra nueva (por ejemplo, en T5.3), agregala en `macros()` con su fuente.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Mapping

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SPLITS = REPO_ROOT / "data" / "splits.json"
BASELINE_CONFIG = REPO_ROOT / "configs" / "baseline-yolo11s.yaml"
BENCHMARK_CONFIG = REPO_ROOT / "configs" / "benchmark-yolo11s-pretrained.yaml"
OUTPUT = REPO_ROOT / "paper" / "generated" / "datos.tex"

MACRO_NAME_RE = re.compile(r"^[A-Za-z]+$")  # LaTeX: los nombres de macro solo llevan letras


def fmt_int(n: int) -> str:
    """Entero con punto de miles, como se escribe en español: 10464 -> 10.464 (con {.} para LaTeX)."""
    return f"{n:,}".replace(",", "{.}")


def fmt_dec(x: float, digits: int = 2) -> str:
    """Decimal con coma: 0.95 -> 0{,}95."""
    return f"{x:.{digits}f}".replace(".", "{,}")


def fmt_pct(x: float, digits: int = 0) -> str:
    """Porcentaje de una proporción: 0.613 -> 61\\,\\% (con coma decimal si hay dígitos)."""
    return fmt_dec(100 * x, digits) + r"\,\%"


def macros(splits: Mapping[str, Any], baseline: Mapping[str, Any], benchmark: Mapping[str, Any]) -> dict[str, str]:
    """Nombre de macro -> valor ya formateado. Cada grupo indica de dónde sale."""
    method, stats = splits["method"], splits["stats"]
    parts = list(method["ratios"])
    images = {s: stats[s]["images"] for s in parts}
    total_images = sum(images.values())
    train_instances = stats["train"]["instances_per_class"]
    total_train_instances = sum(train_instances.values())
    train_images_per_class = stats["train"]["images_per_class"]
    groups = splits["near_duplicate_groups"]
    moved = sum(n for new, origin in splits["moved_from_original"].items() for old, n in origin.items() if old != new)
    train = baseline["train"]

    values: dict[str, str] = {
        # data/splits.json: dataset y split del proyecto (T1.3)
        "NumImagenes": fmt_int(total_images),
        "NumClases": str(len(splits["dataset"]["classes"])),
        "NumInstancias": fmt_int(sum(sum(stats[s]["instances_per_class"].values()) for s in parts)),
        "NumImagenesTrain": fmt_int(images["train"]),
        "NumImagenesValid": fmt_int(images["valid"]),
        "NumImagenesTest": fmt_int(images["test"]),
        "PctTrain": fmt_pct(method["ratios"]["train"]),
        "PctValid": fmt_pct(method["ratios"]["valid"]),
        "PctTest": fmt_pct(method["ratios"]["test"]),
        "Semilla": str(method["seed"]),
        "UmbralHamming": str(method["hamming_threshold"]),
        "UmbralCorrelacion": fmt_dec(method["min_ncc"]),
        "NumGruposDuplicados": fmt_int(len(groups)),
        "NumImagenesDuplicadas": fmt_int(sum(len(g) for g in groups)),
        "NumImagenesMovidas": fmt_int(moved),
        "PctImagenesMovidas": fmt_pct(moved / total_images),
        "PctInstanciasBiodegradable": fmt_pct(train_instances["BIODEGRADABLE"] / total_train_instances),
        "PctImagenesBiodegradable": fmt_pct(train_images_per_class["BIODEGRADABLE"] / images["train"]),
        # configs/baseline-yolo11s.yaml: entrenamiento del baseline (T2.2)
        "Epocas": str(train["epochs"]),
        "Resolucion": str(train["imgsz"]),
        "Lote": str(train["batch"]),
        # configs/benchmark-yolo11s-pretrained.yaml: protocolo del benchmark de latencia (T2.5)
        "BenchImagenes": str(benchmark["n_images"]),
        "BenchWarmup": str(benchmark["warmup"]),
    }
    bad = [name for name in values if not MACRO_NAME_RE.match(name)]
    if bad:
        raise ValueError(f"nombres de macro inválidos (solo letras): {bad}")
    return values


def render(values: Mapping[str, str]) -> str:
    lines = [
        "% Archivo generado por src/paper_numbers.py: no editar a mano.",
        "% Regenerar con `make paper-data` (o `python src/paper_numbers.py`).",
    ]
    lines += [f"\\newcommand{{\\{name}}}{{{value}}}" for name, value in values.items()]
    return "\n".join(lines) + "\n"


def build() -> str:
    splits = json.loads(SPLITS.read_text(encoding="utf-8"))
    baseline = yaml.safe_load(BASELINE_CONFIG.read_text(encoding="utf-8"))
    benchmark = yaml.safe_load(BENCHMARK_CONFIG.read_text(encoding="utf-8"))
    return render(macros(splits, baseline, benchmark))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Genera las cifras del paper como macros de LaTeX.")
    parser.add_argument("--check", action="store_true", help="solo verificar que el archivo versionado está al día")
    args = parser.parse_args(argv)

    content = build()
    if args.check:
        current = OUTPUT.read_text(encoding="utf-8") if OUTPUT.is_file() else None
        if current != content:
            print(f"{OUTPUT.relative_to(REPO_ROOT)} no está al día: corré `make paper-data`.", file=sys.stderr)
            return 1
        print(f"{OUTPUT.relative_to(REPO_ROOT)} está al día.")
        return 0
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(content, encoding="utf-8")
    print(f"Escribí {OUTPUT.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
