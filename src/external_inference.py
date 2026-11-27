#!/usr/bin/env python3
"""Corre el detector y el segmentador sobre las imágenes externas y resume los aciertos por imagen (T4.1).

Las imágenes vienen de `data/external_images.json` (se bajan con `src/download_external_images.py`). Cada una tiene
una clase esperada: la del residuo principal de la foto. Por cada modelo y cada imagen se guarda:

- la imagen con las predicciones dibujadas (`<out>/<modelo>/`) y las dos lado a lado (`<out>/comparacion/`);
- las predicciones (clase, confianza, caja normalizada) y un resultado:
  - `acierto`: la predicción de mayor confianza es de la clase esperada;
  - `detectada`: la clase esperada aparece, pero no es la de mayor confianza;
  - `otra_clase`: hay predicciones, ninguna de la clase esperada;
  - `nada`: ninguna predicción supera el umbral.

  El resultado se calcula dos veces: con todas las predicciones y sin las cajas que cubren más de `--max-box-area`
  de la imagen (`outcome_filtrado`), el mismo filtro que usa la demo de video (`src/predict_video.py`). El dataset
  tiene etiquetas que cubren la imagen entera, y los modelos aprendieron a predecirlas.

Es un análisis cualitativo: con dos o tres imágenes por clase, los conteos describen la muestra y no estiman una
precisión. Se registra en `results/E4/<run_id>.json` (salvo `--no-log`).

Uso (desde la raíz del repo):

    python src/external_inference.py
    python src/external_inference.py --det-weights <det.pt> --seg-weights <seg.pt> --out /tmp/externas
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import yaml

from download_external_images import DEST, load_manifest
from utils.log_run import CLASSES, REPO_ROOT, log_run

OUTCOMES = ("acierto", "detectada", "otra_clase", "nada")
MODELS = {
    # nombre -> (pesos locales por defecto, YAML del que sale el enlace a los pesos)
    "yolo11s": (REPO_ROOT / "runs/E2/baseline-yolo11s/weights/best.pt", REPO_ROOT / "configs/baseline-yolo11s.yaml"),
    "yolo11s-seg": (REPO_ROOT / "runs/E3/yolo11s-seg/weights/yolo11s-seg.pt", REPO_ROOT / "configs/yolo11s-seg.yaml"),
}
DEFAULT_CONF = 0.25  # umbral de mejor F1 del baseline en valid (T2.3); el mismo para los dos modelos
DEFAULT_OUT = DEST / "predicciones"
DEFAULT_MAX_BOX_AREA = 0.6  # el mismo de src/predict_video.py


def box_area(box_xyxyn: Sequence[float]) -> float:
    x1, y1, x2, y2 = box_xyxyn
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def without_large(predictions: Sequence[Mapping[str, Any]], max_area: float) -> list[Mapping[str, Any]]:
    """Las predicciones cuya caja ocupa a lo sumo `max_area` de la imagen (fracción entre 0 y 1)."""
    return [p for p in predictions if box_area(p["box_xyxyn"]) <= max_area]


def outcome(predictions: Sequence[Mapping[str, Any]], expected: str) -> str:
    """Clasifica las predicciones de una imagen respecto de su clase esperada (ver docstring del módulo)."""
    if not predictions:
        return "nada"
    top = max(predictions, key=lambda p: p["conf"])
    if top["class"] == expected:
        return "acierto"
    if any(p["class"] == expected for p in predictions):
        return "detectada"
    return "otra_clase"


def summarize(records: Iterable[Mapping[str, Any]], models: Sequence[str]) -> dict[str, Any]:
    """Conteo de resultados por modelo, global y por clase esperada, y las clases que más predice cada modelo."""
    records = list(records)
    summary: dict[str, Any] = {"images": len(records)}
    for model in models:
        by_class: dict[str, Counter] = {c: Counter() for c in CLASSES}
        filtered: Counter = Counter()
        predicted: Counter = Counter()
        for r in records:
            by_class[r["expected_class"]][r[model]["outcome"]] += 1
            filtered[r[model]["outcome_filtrado"]] += 1
            predicted.update(p["class"] for p in r[model]["predictions"])
        total = sum(by_class.values(), Counter())
        summary[model] = {
            "outcomes": {o: total[o] for o in OUTCOMES},
            "hit_rate": total["acierto"] / len(records) if records else 0.0,
            "outcomes_filtrado": {o: filtered[o] for o in OUTCOMES},
            "hit_rate_filtrado": filtered["acierto"] / len(records) if records else 0.0,
            "outcomes_by_class": {c: {o: n[o] for o in OUTCOMES} for c, n in by_class.items() if sum(n.values())},
            "predicted_classes": dict(predicted.most_common()),
            "predictions_per_image": sum(len(r[model]["predictions"]) for r in records) / len(records) if records else 0.0,
        }
    return summary


def to_predictions(result: Any) -> list[dict[str, Any]]:
    boxes = result.boxes
    names = result.names
    return [
        {"class": names[int(c)], "conf": round(float(p), 4), "box_xyxyn": [round(float(v), 4) for v in xyxyn]}
        for c, p, xyxyn in zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxyn.tolist())
    ]


def side_by_side(left: Any, right: Any, labels: Sequence[str]) -> Any:
    import cv2
    import numpy as np

    height = max(left.shape[0], right.shape[0])
    pad = [cv2.copyMakeBorder(img, 0, height - img.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30)) for img in (left, right)]
    for img, label in zip(pad, labels):
        cv2.putText(img, label, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3, cv2.LINE_AA)
    return np.hstack([pad[0], np.full((height, 8, 3), 30, dtype=pad[0].dtype), pad[1]])


def weights_url(config: Path) -> str | None:
    return yaml.safe_load(config.read_text(encoding="utf-8")).get("weights_url")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Detector y segmentador sobre las imágenes externas (T4.1).")
    parser.add_argument("--det-weights", type=Path, default=MODELS["yolo11s"][0])
    parser.add_argument("--seg-weights", type=Path, default=MODELS["yolo11s-seg"][0])
    parser.add_argument("--images", type=Path, default=DEST, help="carpeta con las imágenes del manifiesto")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="carpeta para las imágenes con predicciones")
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--max-box-area", type=float, default=DEFAULT_MAX_BOX_AREA,
                        help="para outcome_filtrado: descarta las cajas que cubren más de esta fracción de la imagen")
    parser.add_argument("--device", default=None)
    parser.add_argument("--run-id", default="imagenes-externas")
    parser.add_argument("--no-log", action="store_true", help="no registrar en results/")
    args = parser.parse_args(argv)

    images = load_manifest()
    missing = [i["file"] for i in images if not (args.images / i["file"]).is_file()]
    weights = {"yolo11s": args.det_weights, "yolo11s-seg": args.seg_weights}
    missing += [str(w) for w in weights.values() if not w.is_file()]
    if missing:
        print("Faltan archivos (bajá las imágenes con src/download_external_images.py):\n  " + "\n  ".join(missing), file=sys.stderr)
        return 1

    import cv2
    from ultralytics import YOLO

    models = {name: YOLO(str(path)) for name, path in weights.items()}
    for name in [*models, "comparacion"]:
        (args.out / name).mkdir(parents=True, exist_ok=True)

    records = []
    for image in images:
        path = args.images / image["file"]
        record: dict[str, Any] = {"id": image["id"], "file": image["file"], "expected_class": image["expected_class"]}
        plots = []
        for name, model in models.items():
            result = model.predict(str(path), imgsz=args.imgsz, conf=args.conf, device=args.device, verbose=False)[0]
            predictions = to_predictions(result)
            record[name] = {
                "outcome": outcome(predictions, image["expected_class"]),
                "outcome_filtrado": outcome(without_large(predictions, args.max_box_area), image["expected_class"]),
                "predictions": predictions,
            }
            plot = result.plot()
            cv2.imwrite(str(args.out / name / image["file"]), plot)
            plots.append(plot)
        labels = [f"{n}: {record[n]['outcome']} / filtrado: {record[n]['outcome_filtrado']}" for n in models]
        cv2.imwrite(str(args.out / "comparacion" / image["file"]), side_by_side(*plots, labels))
        records.append(record)
        print(f"{image['id']:<28} esperada {image['expected_class']:<13} " + "  ".join(labels))

    summary = summarize(records, list(models))
    print(json.dumps({m: {"crudo": summary[m]["outcomes"], "filtrado": summary[m]["outcomes_filtrado"]} for m in models},
                     ensure_ascii=False))
    print(f"Imágenes con predicciones en {args.out}")
    if args.no_log:
        return 0
    path = log_run(
        "E4", "analysis", run_id=args.run_id,
        model={"name": "yolo11s+yolo11s-seg", "task": "segment", "weights_url": weights_url(MODELS["yolo11s-seg"][1])},
        hyperparams={"conf": args.conf, "imgsz": args.imgsz, "max_box_area": args.max_box_area},
        metrics=summary,
        notes="T4.1: detector (yolo11s, T2.2) y segmentador (yolo11s-seg, T3.4) sobre imágenes externas al dataset. "
              "Análisis cualitativo: los conteos describen la muestra, no estiman precisión.",
        extra={
            "manifest": "data/external_images.json",
            "weights": {name: {"file": path.name, "url": weights_url(MODELS[name][1])} for name, path in weights.items()},
            "per_image": records,
        },
    )
    print(f"Registrado en {path.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
