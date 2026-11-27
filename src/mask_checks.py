"""Chequeos automáticos de las máscaras de SAM y resumen de la revisión manual (T3.2).

Para cada máscara (un polígono YOLO-seg por caja) mide, rasterizada en la resolución de la imagen:

- `empty`: el polígono no cubre ningún píxel;
- `ratio`: área de la máscara / área de su caja;
- `components`: piezas sueltas de la máscara (componentes conexos de al menos el 5 % del área, después de una
  apertura de 3×3: los polígonos de SAM unen sus partes con tramos de un píxel que, sin la apertura, hacen que todo
  parezca una sola pieza);
- `main_share`: fracción del área que está en la pieza más grande;
- `rect`: el polígono tiene 4 puntos (el rectángulo de reserva que usa `sam_masks.py` si SAM no dio máscara).

Uso:

    python src/mask_checks.py --masks ~/ceia_sam_masks/sam_b --review data/mask_review/revision-feche.json

Recorre todas las máscaras del dataset (unas 74.000), las cruza con la revisión manual y registra el resultado
en `results/E3/` con `log_run`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mask_review import CLASSES, DEFAULT_DATASET, DEFAULT_SAMPLE, SPLITS, read_labels  # noqa: E402
from utils.log_run import log_run  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
LABELS = ("buena", "parcial", "mala")
MIN_PIECE = 0.05  # una pieza cuenta si tiene al menos esta fracción del área de la máscara


def rasterize(poly_n: list[float], size: tuple[int, int]) -> np.ndarray:
    import cv2

    width, height = size
    points = np.asarray(poly_n, dtype=float).reshape(-1, 2)
    pixels = np.round(points * [width, height]).astype(np.int32)
    mask = np.zeros((height, width), dtype=np.uint8)
    if len(pixels) >= 3:
        cv2.fillPoly(mask, [pixels], 1)
    return mask


def mask_features(poly_n: list[float], box_n: list[float], size: tuple[int, int]) -> dict:
    """Medidas de una máscara contra su caja. `box_n` es `xc yc w h` normalizado."""
    import cv2

    width, height = size
    mask = rasterize(poly_n, size)
    area = int(mask.sum())
    box_area = box_n[2] * width * box_n[3] * height
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    total = int(opened.sum())
    count, _, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    areas = sorted((int(a) for a in stats[1:, cv2.CC_STAT_AREA]), reverse=True) if count > 1 else []
    pieces = [a for a in areas if a >= MIN_PIECE * total]
    return {
        "empty": area == 0,
        "area": area,
        "ratio": area / box_area if box_area > 0 else 0.0,
        "components": len(pieces),
        "main_share": areas[0] / total if total else 0.0,
        "rect": len(poly_n) == 8,
    }


def image_size(image: Path) -> tuple[int, int]:
    from PIL import Image

    with Image.open(image) as im:
        return im.size


def all_features(dataset: Path, masks: Path) -> list[dict]:
    rows = []
    for split in SPLITS:
        for label in sorted((masks / split / "labels").glob("*.txt")):
            source = dataset / split / "labels" / label.name
            image = next(iter(sorted((dataset / split / "images").glob(f"{label.stem}.*"))), None)
            if image is None or not source.is_file():
                continue
            boxes, polys = read_labels(source), read_labels(label)
            if len(boxes) != len(polys):
                continue
            size = image_size(image)
            for index, ((cls, box), (_, poly)) in enumerate(zip(boxes, polys)):
                rows.append({"split": split, "image": image.name, "index": index, "class": CLASSES[cls],
                             **mask_features(poly, box, size)})
    return rows


def share(counter: dict[str, int], total: int) -> dict[str, float]:
    return {k: (counter.get(k, 0) / total if total else 0.0) for k in LABELS}


def summarize_review(answers: list[dict]) -> dict:
    """Porcentajes de buenas, parciales y malas, globales y por clase."""
    total = len(answers)
    counts = {k: sum(1 for a in answers if a["label"] == k) for k in LABELS}
    by_class = {}
    for name in CLASSES:
        sub = [a for a in answers if a["class"] == name]
        c = {k: sum(1 for a in sub if a["label"] == k) for k in LABELS}
        by_class[name] = {"n": len(sub), "counts": c, "share": share(c, len(sub))}
    return {"n": total, "counts": counts, "share": share(counts, total), "by_class": by_class}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Intervalo de Wilson al 95 % de una proporción."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / denom
    return center - half, center + half


# Umbral de descarte: solo los casos extremos. La muestra revisada no permite calibrar uno más fino (ver
# `rule_report` y la bitácora): el área respecto de la caja casi no separa las malas de las buenas.
RATIO_MIN = 0.20   # la máscara cubre menos de un quinto de su caja
RATIO_MAX = 1.30   # la máscara es mucho más grande que su caja
MAIN_MIN = 0.60    # la pieza más grande tiene menos del 60 % del área (máscara repartida en pedazos)


def flag_reasons(f: dict) -> list[str]:
    """Por qué una máscara es sospechosa (lista vacía si no lo es)."""
    reasons = []
    if f["empty"]:
        reasons.append("vacía")
    if f["rect"]:
        reasons.append("rectángulo de reserva")
    if not f["empty"] and f["components"] == 0:
        reasons.append("sin piezas tras la apertura")
    if f["ratio"] < RATIO_MIN:
        reasons.append("área menor al mínimo respecto de la caja")
    if f["ratio"] > RATIO_MAX:
        reasons.append("área mayor al máximo respecto de la caja")
    if f["main_share"] < MAIN_MIN and f["components"] > 0:
        reasons.append("repartida en piezas")
    return reasons


def flagged(f: dict) -> bool:
    """Máscara sospechosa: vacía, rectángulo de reserva, muy chica o muy grande respecto de la caja, o partida."""
    return bool(flag_reasons(f))


def rule_report(joined: list[dict]) -> dict:
    """Cómo cae la regla de descarte sobre la muestra revisada, por etiqueta humana."""
    hit = [j for j in joined if flagged(j)]
    return {"flagged": len(hit), "by_label": {k: sum(1 for j in hit if j["label"] == k) for k in LABELS},
            "totals": {k: sum(1 for j in joined if j["label"] == k) for k in LABELS}}


def feature_means(joined: list[dict]) -> dict:
    """Mediana del área respecto de la caja y de las piezas por etiqueta humana (qué tanto separan los chequeos)."""
    out = {}
    for k in LABELS:
        sub = [j for j in joined if j["label"] == k]
        ratios = sorted(j["ratio"] for j in sub)
        out[k] = {"n": len(sub), "ratio_median": float(np.median(ratios)) if ratios else None,
                  "ratio_p10": float(np.percentile(ratios, 10)) if ratios else None,
                  "ratio_p90": float(np.percentile(ratios, 90)) if ratios else None,
                  "with_several_pieces": sum(1 for j in sub if j["components"] > 1)}
    return out


def auto_summary(rows: list[dict]) -> dict:
    n = len(rows)
    hit = [r for r in rows if flagged(r)]
    return {"masks": n, "empty": sum(1 for r in rows if r["empty"]), "rect": sum(1 for r in rows if r["rect"]),
            "no_pieces_after_opening": sum(1 for r in rows if r["components"] == 0),
            "ratio_below_min": sum(1 for r in rows if r["ratio"] < RATIO_MIN),
            "ratio_above_max": sum(1 for r in rows if r["ratio"] > RATIO_MAX),
            "several_pieces": sum(1 for r in rows if r["components"] > 1),
            "main_share_below_min": sum(1 for r in rows if r["main_share"] < MAIN_MIN),
            "flagged": len(hit), "flagged_share": len(hit) / n if n else 0.0,
            "ratio_median": float(np.median([r["ratio"] for r in rows])) if rows else None}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Chequeos automáticos de máscaras y resumen de la revisión (T3.2).")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--masks", type=Path, default=Path.home() / "ceia_sam_masks" / "sam_b")
    parser.add_argument("--sample", type=Path, default=DEFAULT_SAMPLE)
    parser.add_argument("--review", type=Path, nargs="+", required=True, help="JSON exportados por revisor")
    parser.add_argument("--dump", type=Path, help="guarda las medidas de todas las máscaras (para explorar)")
    parser.add_argument("--no-log", action="store_true")
    args = parser.parse_args(argv)

    sample = {i["id"]: i for i in json.loads(args.sample.read_text(encoding="utf-8"))["items"]}
    reviews = [json.loads(p.read_text(encoding="utf-8")) for p in args.review]
    answers = reviews[0]["answers"]
    rows = all_features(args.dataset, args.masks)
    if args.dump:
        args.dump.write_text(json.dumps(rows), encoding="utf-8")
    index = {(r["split"], r["image"], r["index"]): r for r in rows}
    joined = []
    for a in answers:
        s = sample[a["id"]]
        feat = index[(s["split"], s["image"], s["index"])]
        joined.append({**feat, "label": a["label"], "class": a["class"]})
    review = summarize_review(answers)
    for k in LABELS:
        lo, hi = wilson(review["counts"][k], review["n"])
        review["share"][f"{k}_ic95"] = [lo, hi]
    metrics = {"review": review, "auto_all": auto_summary(rows), "auto_sample": auto_summary(joined),
               "rule_on_sample": rule_report(joined), "features_by_label": feature_means(joined),
               "thresholds": {"ratio_min": RATIO_MIN, "ratio_max": RATIO_MAX, "main_min": MAIN_MIN,
                              "min_piece": MIN_PIECE},
               "reviewers": [r["reviewer"] for r in reviews]}
    print(json.dumps(metrics, indent=1, ensure_ascii=False))
    if not args.no_log:
        path = log_run("E3", "analysis", run_id="validacion-mascaras", model={"name": "sam_b", "task": "segment"},
                       metrics=metrics, notes="T3.2: revisión manual de 120 máscaras y chequeos automáticos.",
                       extra={"sample": "data/mask_review_sample.json",
                              "reviews": [str(p.resolve().relative_to(REPO)) for p in args.review]})
        print(f"OK: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
