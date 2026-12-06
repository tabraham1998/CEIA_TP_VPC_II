#!/usr/bin/env python3
"""Genera la tabla de FPS desde results/E4 y compone los videos de T4.6 en una grilla 2x2."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results" / "E4"
OUTPUT_DIR = REPO_ROOT / "runs" / "video"
RUNS = {
    "yolo11s": "video-demo-yolo11s",
    "RT-DETR-L": "video-demo-rtdetr-l",
    "yolo11s + SAM-B": "video-demo-yolo11s-sam_b",
    "yolo11s-seg": "video-demo-yolo11s-seg",
}


def load_runs(results_dir: Path = RESULTS_DIR) -> dict[str, dict]:
    records = {}
    for label, run_id in RUNS.items():
        path = results_dir / f"{run_id}.json"
        if not path.is_file():
            raise FileNotFoundError(f"Falta la corrida de {label}: {path}")
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("status") != "ok":
            raise ValueError(f"La corrida de {label} no terminó correctamente: {record.get('status')}")
        records[label] = record
    reference = next(iter(records.values()))
    hardware_keys = ("platform", "machine", "processor", "device")
    for label, record in list(records.items())[1:]:
        if any(record.get("hardware", {}).get(key) != reference.get("hardware", {}).get(key)
               for key in hardware_keys):
            raise ValueError(f"La corrida de {label} no se midió en el mismo hardware.")
        if record.get("extra", {}).get("video_sha256") != reference.get("extra", {}).get("video_sha256"):
            raise ValueError(f"La corrida de {label} no usó el mismo archivo de video.")
    return records


def make_table(records: dict[str, dict]) -> str:
    lines = [
        "| Modelo | FPS promedio | Latencia media (ms/cuadro) | Cuadros | Dispositivo |",
        "|---|---:|---:|---:|---|",
    ]
    for label, record in records.items():
        metrics = record["metrics"]
        device = record.get("hardware", {}).get("device", "desconocido")
        lines.append(
            f"| {label} | {metrics['fps']:.2f} | {metrics['latency_ms']:.2f} "
            f"| {metrics['frames']} | {device} |"
        )
    return "\n".join(lines) + "\n"


def report(args: argparse.Namespace) -> int:
    table = make_table(load_runs(args.results_dir))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(table, encoding="utf-8")
    print(table, end="")
    print(f"Tabla guardada en {args.out}")
    return 0


def compose(args: argparse.Namespace) -> int:
    import cv2
    import numpy as np

    clips = [Path(value) for value in args.clips]
    missing = [str(path) for path in clips if not path.is_file()]
    if missing:
        raise FileNotFoundError("No encuentro los videos anotados: " + ", ".join(missing))
    captures = [cv2.VideoCapture(str(path)) for path in clips]
    if not all(capture.isOpened() for capture in captures):
        for capture in captures:
            capture.release()
        raise RuntimeError("No pude abrir todos los videos anotados.")

    fps = [capture.get(cv2.CAP_PROP_FPS) or 30.0 for capture in captures]
    if max(fps) - min(fps) > 0.01:
        for capture in captures:
            capture.release()
        raise ValueError("Los cuatro videos deben tener la misma tasa de cuadros de salida.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.out), cv2.VideoWriter_fourcc(*"mp4v"), fps[0], (1280, 720))
    if not writer.isOpened():
        raise RuntimeError(f"No pude crear {args.out}")
    labels = list(RUNS)
    try:
        while True:
            frames = [capture.read() for capture in captures]
            if not all(ok for ok, _ in frames):
                break
            tiles = []
            for (_, frame), label in zip(frames, labels):
                tile = cv2.resize(frame, (640, 360))
                cv2.rectangle(tile, (0, 0), (640, 36), (0, 0, 0), -1)
                cv2.putText(tile, label, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                tiles.append(tile)
            writer.write(np.vstack((np.hstack(tiles[:2]), np.hstack(tiles[2:]))))
    finally:
        for capture in captures:
            capture.release()
        writer.release()
    print(f"Video comparativo guardado en {args.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tabla y video comparativo de T4.6.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    report_parser = subparsers.add_parser("report", help="genera la tabla desde los JSON de results/E4")
    report_parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    report_parser.add_argument("--out", type=Path, default=REPO_ROOT / "docs" / "figuras" / "comparacion-demo.md")
    report_parser.set_defaults(func=report)
    compose_parser = subparsers.add_parser("compose", help="compone cuatro videos anotados en una grilla 2x2")
    compose_parser.add_argument("--clips", nargs=4, required=True, metavar="VIDEO")
    compose_parser.add_argument("--out", type=Path, default=OUTPUT_DIR / "comparacion-demo.mp4")
    compose_parser.set_defaults(func=compose)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
