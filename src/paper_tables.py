#!/usr/bin/env python3
"""Genera las tablas del paper en `paper/generated/` desde los JSON de `results/` (T5.3).

Igual que las cifras del texto (`src/paper_numbers.py`), ninguna celda se escribe a mano: cada tabla se arma con
las corridas registradas y el archivo `.tex` resultante se versiona para que el paper compile sin correr nada.

Uso (desde la raíz del repo):

    python src/paper_tables.py          # regenera paper/generated/tabla_*.tex
    python src/paper_tables.py --check  # falla si algún archivo versionado no coincide con lo que se generaría

`make report` corre este script y `src/paper_numbers.py`.
"""
from __future__ import annotations

import argparse
import sys
from typing import Any, Callable, Mapping, Sequence

from paper_numbers import REPO_ROOT, fmt_dec, fmt_int, load_results

OUTPUT_DIR = REPO_ROOT / "paper" / "generated"
CLASSES = ("BIODEGRADABLE", "CARDBOARD", "GLASS", "METAL", "PAPER", "PLASTIC")
CLASS_ABBR = {"BIODEGRADABLE": "BIO", "CARDBOARD": "CARD", "GLASS": "GLASS", "METAL": "METAL", "PAPER": "PAPER", "PLASTIC": "PLAST"}

# Filas de la tabla de detección: (clave en paper_numbers.RESULTS, etiqueta en el paper).
DETECTION_ROWS = (
    ("base", r"\texttt{yolo11s}, 416 px (baseline)"),
    ("res640", r"\texttt{yolo11s}, 640 px"),
    ("rtdetr", "RT-DETR-L, 416 px"),
    ("rfs", "RT-DETR-L + sobremuestreo"),
    ("aug", "RT-DETR-L + escala y \\emph{mixup}"),
)
SIZE_ROWS = (("chico", r"Chicos ($<32^2$ px)"), ("mediano", r"Medianos"), ("grande", r"Grandes ($\ge 96^2$ px)"))
DENSITY_ROWS = (("1-3", "1 a 3 objetos"), ("4-8", "4 a 8"), ("9-15", "9 a 15"), ("16+", "16 o más"))


def bold_max(values: Sequence[float], fmt: Callable[[float], str]) -> list[str]:
    """Formatea cada valor y pone en negrita el máximo de la columna."""
    top = max(values)
    return [rf"\textbf{{{fmt(v)}}}" if v == top else fmt(v) for v in values]


def detection_table(r: Mapping[str, Mapping[str, Any]]) -> str:
    """Tabla I: mAP en test de todos los detectores entrenados con el mismo presupuesto (50 épocas)."""
    tests = [r[key]["metrics"]["test"] for key, _ in DETECTION_ROWS]
    columns = [[t["map50"] for t in tests], [t["map50_95"] for t in tests]]
    columns += [[t["per_class"][c]["map50_95"] for t in tests] for c in CLASSES]
    cells = [bold_max(col, lambda v: fmt_dec(v, 3)) for col in columns]
    header = " & ".join(["Modelo", "mAP50", "mAP50-95"] + [CLASS_ABBR[c] for c in CLASSES])
    body = [" & ".join([label] + [col[i] for col in cells]) + r" \\" for i, (_, label) in enumerate(DETECTION_ROWS)]
    return "\n".join([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Detección en test, 50 épocas por modelo. mAP50 y mAP50-95 globales y mAP50-95 por clase; "
        r"en negrita, el mejor de cada columna.}",
        r"\label{tab:deteccion}",
        r"\small",
        r"\begin{tabular}{l" + "c" * (2 + len(CLASSES)) + "}",
        r"\toprule",
        header + r" \\",
        r"\midrule",
        *body,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ]) + "\n"


def errors_table(r: Mapping[str, Mapping[str, Any]]) -> str:
    """Tabla II: recall en valid por tamaño de objeto y por cantidad de objetos en la imagen, para los dos modelos."""
    eb, er = r["err_base"]["metrics"], r["err_rtdetr"]["metrics"]

    def rows(metric: str, labels_key: str, spec: Sequence[tuple[str, str]]) -> list[str]:
        return [
            rf"{label} & {fmt_int(eb[labels_key][key])} & {fmt_dec(eb[metric][key]['todas'])} & {fmt_dec(er[metric][key]['todas'])} \\"
            for key, label in spec
        ]

    return "\n".join([
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Recall en validación (IoU $\ge 0{,}5$) por tamaño del objeto y por cantidad de objetos en la imagen. "
        rf"Umbral de confianza de mejor F1 de cada modelo: {fmt_dec(eb['conf_threshold'])} para \texttt{{yolo11s}} y "
        rf"{fmt_dec(er['conf_threshold'])} para RT-DETR-L.}}",
        r"\label{tab:errores}",
        r"\small",
        r"\begin{tabular}{lrcc}",
        r"\toprule",
        r"Grupo & Etiquetas & \texttt{yolo11s} & RT-DETR-L \\",
        r"\midrule",
        *rows("recall_by_size", "labels_by_size", SIZE_ROWS),
        r"\midrule",
        *rows("recall_by_density", "labels_by_density", DENSITY_ROWS),
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]) + "\n"


TABLES: dict[str, Callable[[Mapping[str, Mapping[str, Any]]], str]] = {
    "tabla_deteccion.tex": detection_table,
    "tabla_errores.tex": errors_table,
}
HEADER = "% Archivo generado por src/paper_tables.py: no editar a mano. Regenerar con `make report`.\n"


def build() -> dict[str, str]:
    results = load_results()
    return {name: HEADER + make(results) for name, make in TABLES.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Genera las tablas del paper desde results/.")
    parser.add_argument("--check", action="store_true", help="solo verificar que los archivos versionados están al día")
    args = parser.parse_args(argv)

    stale = []
    for name, content in build().items():
        path = OUTPUT_DIR / name
        if args.check:
            if not path.is_file() or path.read_text(encoding="utf-8") != content:
                stale.append(name)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        print(f"Escribí {path.relative_to(REPO_ROOT)}")
    if stale:
        print(f"No están al día: {', '.join(stale)}. Corré `make report`.", file=sys.stderr)
        return 1
    if args.check:
        print("Las tablas del paper están al día.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
