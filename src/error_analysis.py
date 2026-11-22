"""Análisis de errores de un detector sobre un split del proyecto (T2.3).

Funciones puras (sin red ni GPU) para cruzar predicciones con etiquetas: matriz de confusión con fondo,
curvas precisión-recall por clase, los peores falsos positivos y negativos, y el recall según el tamaño
del objeto y la densidad de la imagen. Solo `predict` necesita `ultralytics`.

Convenciones:
  * Las cajas van como `xyxy` normalizadas (0 a 1); las etiquetas YOLO (`cls cx cy w h`) se convierten al leerlas.
  * El emparejamiento es voraz, por confianza decreciente, con IoU >= 0.5 (el umbral del mAP50).
  * Un **falso positivo** es una detección sin etiqueta con la que emparejar. Un **falso negativo** es una
    etiqueta a la que no se le emparejó ninguna detección de su misma clase.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

CLASSES = ["BIODEGRADABLE", "CARDBOARD", "GLASS", "METAL", "PAPER", "PLASTIC"]
IOU_THR = 0.5
IMAGE_SIZE = 416  # las imágenes del dataset son de 416x416; sirve para pasar áreas relativas a píxeles
# Tamaño por área en píxeles a 416 px (cortes de COCO: 32² y 96²).
SIZE_BINS = ("chico", "mediano", "grande")
SIZE_EDGES = (32**2, 96**2)


# --------------------------------------------------------------------------- lectura


def read_labels(label_file: Path) -> np.ndarray:
    """Etiquetas YOLO de un archivo como array (n, 5): clase, x1, y1, x2, y2 (normalizadas)."""
    rows = []
    if label_file.is_file():
        for line in label_file.read_text().splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            c, cx, cy, w, h = int(parts[0]), *map(float, parts[1:5])
            rows.append([c, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
    return np.array(rows, dtype=float).reshape(-1, 5)


def read_split(images_dir: Path, labels_dir: Path) -> dict[str, np.ndarray]:
    """{nombre de imagen (con extensión): etiquetas} para todas las imágenes de la carpeta, ordenado."""
    images = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    return {p.name: read_labels(labels_dir / f"{p.stem}.txt") for p in images}


def predict(weights: str, images_dir: Path, conf: float = 0.001, imgsz: int = IMAGE_SIZE,
            device: str | None = None) -> dict[str, np.ndarray]:
    """Detecciones por imagen como array (n, 6): clase, confianza, x1, y1, x2, y2 (normalizadas).

    Se usa una confianza mínima muy baja para poder trazar las curvas P-R; el umbral de operación
    se aplica después, en `match_image`.
    """
    from ultralytics import YOLO

    model = YOLO(weights)
    out: dict[str, np.ndarray] = {}
    for path in sorted(p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}):
        res = model.predict(str(path), conf=conf, imgsz=imgsz, device=device, verbose=False)[0]
        b = res.boxes
        if len(b) == 0:
            out[path.name] = np.zeros((0, 6))
            continue
        xyxyn = b.xyxyn.cpu().numpy()
        out[path.name] = np.column_stack([b.cls.cpu().numpy(), b.conf.cpu().numpy(), xyxyn])
    return out


# --------------------------------------------------------------------------- emparejamiento


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU entre dos conjuntos de cajas xyxy: (len(a), len(b))."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


@dataclass
class Match:
    """Resultado de emparejar una imagen. Los índices apuntan a las filas de `gt` y `pred` recibidas."""

    pairs: list[tuple[int, int]]      # (gt, pred) emparejados, sin mirar la clase
    fp: list[int]                     # detecciones sin etiqueta
    fn: list[int]                     # etiquetas sin ninguna detección de su clase


def match_image(gt: np.ndarray, pred: np.ndarray, conf_thr: float, iou_thr: float = IOU_THR) -> Match:
    """Empareja detecciones (confianza >= conf_thr) con etiquetas por IoU, sin mirar la clase.

    Una detección emparejada con una etiqueta de otra clase es una confusión: cuenta como falso positivo
    de la clase predicha y como falso negativo de la clase real.
    """
    keep = np.flatnonzero(pred[:, 1] >= conf_thr) if len(pred) else np.array([], dtype=int)
    order = keep[np.argsort(-pred[keep, 1], kind="stable")] if len(keep) else keep
    ious = iou_matrix(gt[:, 1:5], pred[order, 2:6]) if len(order) and len(gt) else np.zeros((len(gt), len(order)))
    used_gt: set[int] = set()
    pairs: list[tuple[int, int]] = []
    fp: list[int] = []
    for col, p in enumerate(order):
        cand = [(ious[g, col], g) for g in range(len(gt)) if g not in used_gt and ious[g, col] >= iou_thr]
        if not cand:
            fp.append(int(p))
            continue
        # entre las etiquetas posibles, se prefiere la de la misma clase y, si no, la de mayor IoU
        same = [c for c in cand if int(gt[c[1], 0]) == int(pred[p, 0])]
        _, g = max(same or cand)
        used_gt.add(g)
        pairs.append((g, int(p)))
        if int(gt[g, 0]) != int(pred[p, 0]):
            fp.append(int(p))
    fn = [g for g in range(len(gt)) if g not in {g2 for g2, p in pairs if int(gt[g2, 0]) == int(pred[p, 0])}]
    return Match(pairs=pairs, fp=fp, fn=fn)


def confusion_matrix(gts: Mapping[str, np.ndarray], preds: Mapping[str, np.ndarray], conf_thr: float,
                     nc: int = len(CLASSES)) -> np.ndarray:
    """Matriz (nc+1, nc+1): filas = clase real, columnas = clase predicha, y el último índice es «fondo».

    La fila de fondo cuenta detecciones sin etiqueta (falsos positivos puros); la columna de fondo, etiquetas
    sin detección (falsos negativos puros).
    """
    m = np.zeros((nc + 1, nc + 1), dtype=int)
    for name, gt in gts.items():
        pred = preds.get(name, np.zeros((0, 6)))
        res = match_image(gt, pred, conf_thr)
        matched_gt = {g for g, _ in res.pairs}
        matched_pred = {p for _, p in res.pairs}
        for g, p in res.pairs:
            m[int(gt[g, 0]), int(pred[p, 0])] += 1
        for g in range(len(gt)):
            if g not in matched_gt:
                m[int(gt[g, 0]), nc] += 1
        kept = [int(i) for i in np.flatnonzero(pred[:, 1] >= conf_thr)] if len(pred) else []
        for p in kept:
            if p not in matched_pred:
                m[nc, int(pred[p, 0])] += 1
    return m


# --------------------------------------------------------------------------- curvas P-R


def pr_curve(gts: Mapping[str, np.ndarray], preds: Mapping[str, np.ndarray], cls: int,
             iou_thr: float = IOU_THR) -> dict[str, np.ndarray | float]:
    """Curva precisión-recall de una clase con emparejamiento por clase, y su AP50 (área con interpolación)."""
    records: list[tuple[float, bool]] = []
    n_gt = 0
    for name, gt in gts.items():
        pred = preds.get(name, np.zeros((0, 6)))
        g_idx = np.flatnonzero(gt[:, 0] == cls) if len(gt) else np.array([], dtype=int)
        p_idx = np.flatnonzero(pred[:, 0] == cls) if len(pred) else np.array([], dtype=int)
        n_gt += len(g_idx)
        if not len(p_idx):
            continue
        order = p_idx[np.argsort(-pred[p_idx, 1], kind="stable")]
        ious = iou_matrix(pred[order, 2:6], gt[g_idx, 1:5]) if len(g_idx) else np.zeros((len(order), 0))
        used: set[int] = set()
        for row, p in enumerate(order):
            best, best_iou = -1, iou_thr
            for col in range(len(g_idx)):
                if col not in used and ious[row, col] >= best_iou:
                    best, best_iou = col, ious[row, col]
            if best >= 0:
                used.add(best)
            records.append((float(pred[p, 1]), best >= 0))
    if not records or n_gt == 0:
        return {"precision": np.array([]), "recall": np.array([]), "confidence": np.array([]), "ap50": 0.0, "n_gt": n_gt}
    records.sort(key=lambda r: -r[0])
    tp = np.cumsum([r[1] for r in records])
    fp = np.cumsum([not r[1] for r in records])
    recall, precision = tp / n_gt, tp / (tp + fp)
    return {"precision": precision, "recall": recall, "confidence": np.array([r[0] for r in records]),
            "ap50": average_precision(recall, precision), "n_gt": n_gt}


def average_precision(recall: np.ndarray, precision: np.ndarray) -> float:
    """Área bajo la curva P-R con la envolvente monótona (interpolación de todos los puntos)."""
    r = np.concatenate([[0.0], recall, [1.0]])
    p = np.concatenate([[1.0], precision, [0.0]])
    p = np.flip(np.maximum.accumulate(np.flip(p)))
    idx = np.flatnonzero(r[1:] != r[:-1])
    return float(np.sum((r[idx + 1] - r[idx]) * p[idx + 1]))


# --------------------------------------------------------------------------- tamaño y densidad


def size_bin(box: Sequence[float], image_size: int = IMAGE_SIZE) -> str:
    """Tamaño de una caja xyxy normalizada según su área en píxeles."""
    area = (box[2] - box[0]) * (box[3] - box[1]) * image_size**2
    return SIZE_BINS[int(area >= SIZE_EDGES[0]) + int(area >= SIZE_EDGES[1])]


def density_bin(n_objects: int) -> str:
    """Densidad de la imagen según su cantidad de objetos etiquetados."""
    if n_objects <= 3:
        return "1-3"
    if n_objects <= 8:
        return "4-8"
    if n_objects <= 15:
        return "9-15"
    return "16+"


DENSITY_BINS = ("1-3", "4-8", "9-15", "16+")


def recall_by(gts: Mapping[str, np.ndarray], preds: Mapping[str, np.ndarray], conf_thr: float, by: str) -> dict:
    """Recall por clase (y global, con la clave «todas») agrupado por `by` = «tamaño» o «densidad».

    Devuelve {grupo: {clase: (encontrados, total)}}. Un objeto está «encontrado» si le tocó una detección de
    su clase (no un falso negativo en el sentido de `match_image`).
    """
    bins = SIZE_BINS if by == "tamaño" else DENSITY_BINS
    out = {b: {c: [0, 0] for c in [*CLASSES, "todas"]} for b in bins}
    for name, gt in gts.items():
        res = match_image(gt, preds.get(name, np.zeros((0, 6))), conf_thr)
        missed = set(res.fn)
        for g in range(len(gt)):
            b = size_bin(gt[g, 1:5]) if by == "tamaño" else density_bin(len(gt))
            for key in (CLASSES[int(gt[g, 0])], "todas"):
                out[b][key][1] += 1
                out[b][key][0] += g not in missed
    return {b: {c: tuple(v) for c, v in d.items()} for b, d in out.items()}


def precision_by_density(gts: Mapping[str, np.ndarray], preds: Mapping[str, np.ndarray], conf_thr: float) -> dict:
    """{grupo de densidad: (detecciones correctas, detecciones totales)} con detecciones >= conf_thr."""
    out = {b: [0, 0] for b in DENSITY_BINS}
    for name, gt in gts.items():
        pred = preds.get(name, np.zeros((0, 6)))
        res = match_image(gt, pred, conf_thr)
        wrong = set(res.fp)
        kept = [int(i) for i in np.flatnonzero(pred[:, 1] >= conf_thr)] if len(pred) else []
        b = density_bin(len(gt))
        out[b][1] += len(kept)
        out[b][0] += sum(1 for p in kept if p not in wrong)
    return {b: tuple(v) for b, v in out.items()}


# --------------------------------------------------------------------------- peores errores


@dataclass
class ErrorCase:
    image: str
    cls: int                      # clase del error: la predicha en un FP, la real en un FN
    box: tuple[float, float, float, float]
    score: float                  # confianza de la detección (FP) o área relativa de la etiqueta (FN)
    other_cls: int | None         # clase con la que se confundió (la real en un FP, la predicha en un FN); None = fondo


def worst_errors(gts: Mapping[str, np.ndarray], preds: Mapping[str, np.ndarray], conf_thr: float,
                 k: int = 10) -> dict[str, dict[int, list[ErrorCase]]]:
    """Los `k` peores falsos positivos y falsos negativos de cada clase.

    * Peores FP: las detecciones erróneas con mayor confianza (el modelo estaba «seguro» y se equivocó).
    * Peores FN: las etiquetas no encontradas de mayor área (un objeto grande que se escapó es el error más claro).
    """
    fps: dict[int, list[ErrorCase]] = {c: [] for c in range(len(CLASSES))}
    fns: dict[int, list[ErrorCase]] = {c: [] for c in range(len(CLASSES))}
    for name, gt in gts.items():
        pred = preds.get(name, np.zeros((0, 6)))
        res = match_image(gt, pred, conf_thr)
        pair_of_pred = {p: g for g, p in res.pairs}
        pair_of_gt = {g: p for g, p in res.pairs}
        for p in res.fp:
            other = int(gt[pair_of_pred[p], 0]) if p in pair_of_pred else None
            fps[int(pred[p, 0])].append(ErrorCase(name, int(pred[p, 0]), tuple(pred[p, 2:6]), float(pred[p, 1]), other))
        for g in res.fn:
            other = int(pred[pair_of_gt[g], 0]) if g in pair_of_gt else None
            box = tuple(gt[g, 1:5])
            area = float((box[2] - box[0]) * (box[3] - box[1]))
            fns[int(gt[g, 0])].append(ErrorCase(name, int(gt[g, 0]), box, area, other))
    for c in fps:
        fps[c] = sorted(fps[c], key=lambda e: -e.score)[:k]
        fns[c] = sorted(fns[c], key=lambda e: -e.score)[:k]
    return {"fp": fps, "fn": fns}


def per_class_counts(confusion: np.ndarray) -> list[dict]:
    """Por clase: etiquetas, TP, FP, FN, precisión y recall a partir de la matriz de confusión con fondo."""
    nc = confusion.shape[0] - 1
    rows = []
    for c in range(nc):
        tp = int(confusion[c, c])
        n_gt = int(confusion[c].sum())
        n_pred = int(confusion[:, c].sum())
        rows.append({"clase": CLASSES[c], "etiquetas": n_gt, "tp": tp, "fp": n_pred - tp, "fn": n_gt - tp,
                     "precision": tp / n_pred if n_pred else 0.0, "recall": tp / n_gt if n_gt else 0.0})
    return rows


# --------------------------------------------------------------------------- resumen y registro


def best_f1_threshold(gts: Mapping[str, np.ndarray], preds: Mapping[str, np.ndarray],
                      grid: Sequence[float] = tuple(round(x, 2) for x in np.arange(0.10, 0.65, 0.05))) -> tuple[float, dict]:
    """Umbral de confianza que maximiza el F1 global (suma de TP, FP y FN de las seis clases). Devuelve (umbral, {umbral: F1})."""
    scores = {}
    for thr in grid:
        rows = per_class_counts(confusion_matrix(gts, preds, thr))
        tp, fp, fn = (sum(r[k] for r in rows) for k in ("tp", "fp", "fn"))
        scores[thr] = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    return max(scores, key=scores.get), scores


def _ratio(pair: tuple[int, int]) -> float | None:
    return round(pair[0] / pair[1], 4) if pair[1] else None


def _median(arrays: list[np.ndarray]) -> float | None:
    return round(float(np.median(np.concatenate(arrays))), 1) if arrays else None


def summarize(gts: Mapping[str, np.ndarray], preds: Mapping[str, np.ndarray], conf_thr: float) -> dict:
    """Métricas del análisis en un dict serializable a JSON (lo que se registra en `results/`)."""
    conf = confusion_matrix(gts, preds, conf_thr)
    counts = per_class_counts(conf)
    by_size = recall_by(gts, preds, conf_thr, "tamaño")
    by_density = recall_by(gts, preds, conf_thr, "densidad")
    images_by_density = {b: sum(1 for g in gts.values() if density_bin(len(g)) == b) for b in DENSITY_BINS}
    prec_density = precision_by_density(gts, preds, conf_thr)
    area = lambda g: (g[:, 3] - g[:, 1]) * (g[:, 4] - g[:, 2]) * IMAGE_SIZE**2  # noqa: E731
    dense = [area(g) for g in gts.values() if density_bin(len(g)) == "16+" and len(g)]
    rest = [area(g) for g in gts.values() if density_bin(len(g)) != "16+" and len(g)]
    return {
        "conf_threshold": conf_thr,
        "iou_threshold": IOU_THR,
        "n_images": len(gts),
        "n_labels": int(sum(len(g) for g in gts.values())),
        "ap50": {CLASSES[c]: round(float(pr_curve(gts, preds, c)["ap50"]), 4) for c in range(len(CLASSES))},
        "confusion_matrix": {"order": [*CLASSES, "FONDO"], "rows_true_cols_pred": conf.tolist()},
        "per_class": {r["clase"]: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "clase"}
                      for r in counts},
        "recall_by_size": {b: {c: _ratio(v) for c, v in d.items()} for b, d in by_size.items()},
        "labels_by_size": {b: d["todas"][1] for b, d in by_size.items()},
        "recall_by_density": {b: {c: _ratio(v) for c, v in d.items()} for b, d in by_density.items()},
        "labels_by_density": {b: d["todas"][1] for b, d in by_density.items()},
        "images_by_density": images_by_density,
        "precision_by_density": {b: _ratio(v) for b, v in prec_density.items()},
        "median_label_area_px2": {"imagenes_16+": _median(dense), "resto": _median(rest)},
        "labels_covering_90pct_of_image": int(sum(((g[:, 3] - g[:, 1]) * (g[:, 4] - g[:, 2]) > 0.9).sum() for g in gts.values())),
    }


def main(argv: list[str] | None = None) -> int:
    """Corre el análisis sobre un split y lo registra en `results/E2/<run-id>.json` (kind `analysis`)."""
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Análisis de errores de un detector (T2.3).")
    parser.add_argument("--weights", required=True, help="pesos del modelo a analizar (.pt)")
    parser.add_argument("--weights-url", help="enlace a los pesos fuera de git, para el registro")
    parser.add_argument("--model-name", default="yolo11s", help="nombre del modelo, para el registro")
    parser.add_argument("--run-id", default="analisis-errores-baseline")
    parser.add_argument("--split", default="valid", choices=("valid", "test"), help="partición a analizar (por defecto valid)")
    parser.add_argument("--data-root", type=Path, default=Path("data/processed/garbage-resplit"))
    parser.add_argument("--conf", type=float, help="umbral de confianza; por defecto el que maximiza el F1 global")
    parser.add_argument("--device", help="dispositivo de Ultralytics (por defecto el que elija)")
    parser.add_argument("--imgsz", type=int, default=IMAGE_SIZE,
                        help=f"resolución de inferencia (por defecto {IMAGE_SIZE}; usar la de entrenamiento del modelo)")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    from utils.log_run import log_run

    root = args.data_root / args.split
    if not (root / "images").is_dir():
        print(f"No encuentro {root}/images. Armá el dataset con src/build_yolo_split.py.", file=sys.stderr)
        return 1
    gts = read_split(root / "images", root / "labels")
    preds = predict(args.weights, root / "images", imgsz=args.imgsz, device=args.device)
    conf_thr = args.conf if args.conf is not None else best_f1_threshold(gts, preds)[0]
    metrics = summarize(gts, preds, conf_thr)
    path = log_run(
        epic="E2", kind="analysis", run_id=args.run_id,
        model={"name": args.model_name, "task": "detect", "weights_url": args.weights_url},
        metrics=metrics, overwrite=args.overwrite,
        notes=(f"Análisis de errores sobre {args.split} con confianza >= {conf_thr} e IoU >= {IOU_THR}. "
               "Figuras y lectura en notebooks/analisis_errores_baseline.ipynb."),
        extra={"split_analizado": args.split, "imgsz": args.imgsz},
    )
    print(f"OK: análisis registrado en {path}")
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
