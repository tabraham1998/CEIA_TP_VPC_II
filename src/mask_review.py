"""Revisión manual de máscaras (T3.2): sorteo estratificado y página de revisión.

Dos pasos:

    python src/mask_review.py sample                    # escribe data/mask_review_sample.json (semilla 42)
    python src/mask_review.py build --masks ~/ceia_sam_masks/sam_b --out ~/ceia_mask_review/revision.html

`sample` elige, por clase, `--per-class` máscaras al azar (a lo sumo una por imagen) entre las que generó SAM:
quedan afuera las imágenes que figuran en `failures.json` y `fallbacks.jsonl`, porque ahí no se sabe qué
máscara es el rectángulo de reserva. El sorteo es reproducible y queda versionado (solo ids, sin imágenes).

`build` recorta cada objeto (con margen) y arma **un único HTML** con las imágenes embebidas: se abre con doble
clic, sin servidor, y se le puede pasar a cada revisor. Las imágenes del dataset no van a git; el HTML se
guarda fuera del repo.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = REPO_ROOT / "data" / "processed" / "garbage-resplit"
DEFAULT_SAMPLE = REPO_ROOT / "data" / "mask_review_sample.json"
TEMPLATE = Path(__file__).resolve().parent / "mask_review_template.html"
CLASSES = ["BIODEGRADABLE", "CARDBOARD", "GLASS", "METAL", "PAPER", "PLASTIC"]
SPLITS = ("train", "valid", "test")
SEED = 42
CROP_MARGIN = 0.5  # margen alrededor de la caja, como fracción de su lado mayor
CROP_MIN_SIDE = 64  # px del recorte mínimo (en la imagen original) para no ampliar demasiado un objeto diminuto
PANEL_SIDE = 520


def read_labels(path: Path) -> list[tuple[int, list[float]]]:
    """Filas de una etiqueta YOLO (caja o polígono): `(clase, [números normalizados])`."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if parts:
            rows.append((int(float(parts[0])), [float(v) for v in parts[1:]]))
    return rows


def excluded_images(masks: Path) -> set[tuple[str, str]]:
    """`(partición, imagen)` con falla o con alguna caja de reserva: no se muestrean."""
    out: set[tuple[str, str]] = set()
    failures = masks / "failures.json"
    if failures.is_file():
        out |= {(f["split"], f["image"]) for f in json.loads(failures.read_text(encoding="utf-8"))}
    fallbacks = masks / "fallbacks.jsonl"
    if fallbacks.is_file():
        for line in fallbacks.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                out.add((row["split"], row["image"]))
    return out


def draw_sample(candidates: dict[int, list[dict]], per_class: int, seed: int = SEED) -> list[dict]:
    """Sortea `per_class` candidatos por clase (a lo sumo uno por imagen) y mezcla el orden de revisión."""
    rng = random.Random(seed)
    chosen: list[dict] = []
    for cls in sorted(candidates):
        pool = sorted(candidates[cls], key=lambda c: (c["split"], c["image"], c["index"]))
        rng.shuffle(pool)
        seen: set[tuple[str, str]] = set()
        picked = []
        for item in pool:
            key = (item["split"], item["image"])
            if key in seen:
                continue
            seen.add(key)
            picked.append(item)
            if len(picked) == per_class:
                break
        if len(picked) < per_class:
            raise ValueError(f"la clase {cls} solo tiene {len(picked)} máscaras muestreables")
        chosen += picked
    rng.shuffle(chosen)  # el revisor ve las clases mezcladas, no en bloques
    for number, item in enumerate(chosen, 1):
        item["id"] = f"m{number:03d}"
    return chosen


def collect_candidates(dataset: Path, masks: Path) -> dict[int, list[dict]]:
    skip = excluded_images(masks)
    candidates: dict[int, list[dict]] = {i: [] for i in range(len(CLASSES))}
    for split in SPLITS:
        for label in sorted((masks / split / "labels").glob("*.txt")):
            source = dataset / split / "labels" / label.name
            image = next((p.name for p in sorted((dataset / split / "images").glob(f"{label.stem}.*"))), None)
            if image is None or (split, image) in skip or not source.is_file():
                continue
            boxes, polys = read_labels(source), read_labels(label)
            if len(boxes) != len(polys):
                continue
            for index, ((cls, _), (cls_p, _)) in enumerate(zip(boxes, polys)):
                if cls == cls_p:
                    candidates[cls].append({"split": split, "image": image, "index": index, "class": CLASSES[cls]})
    return candidates


def cmd_sample(args: argparse.Namespace) -> int:
    candidates = collect_candidates(args.dataset, args.masks)
    sample = draw_sample(candidates, args.per_class, args.seed)
    payload = {"seed": args.seed, "per_class": args.per_class, "total": len(sample),
               "pool": {CLASSES[c]: len(v) for c, v in candidates.items()}, "items": sample}
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"OK: {len(sample)} máscaras en {args.out}")
    return 0


def crop_box(box: tuple[float, float, float, float], size: tuple[int, int]) -> tuple[int, int, int, int]:
    """Recorte cuadrado alrededor de la caja, con margen y dentro de la imagen."""
    x1, y1, x2, y2 = box
    width, height = size
    side = max(x2 - x1, y2 - y1) * (1 + 2 * CROP_MARGIN)
    side = min(max(side, CROP_MIN_SIDE), min(width, height))
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    left = min(max(cx - side / 2, 0), width - side)
    top = min(max(cy - side / 2, 0), height - side)
    return round(left), round(top), round(left + side), round(top + side)


def render_item(item: dict, dataset: Path, masks: Path, side: int = PANEL_SIDE) -> dict:
    from PIL import Image, ImageDraw

    image_path = dataset / item["split"] / "images" / item["image"]
    stem = Path(item["image"]).stem
    boxes = read_labels(dataset / item["split"] / "labels" / f"{stem}.txt")
    polys = read_labels(masks / item["split"] / "labels" / f"{stem}.txt")
    _, box_n = boxes[item["index"]]
    _, poly_n = polys[item["index"]]
    with Image.open(image_path) as im:
        base = im.convert("RGB")
    width, height = base.size
    xc, yc, bw, bh = box_n
    box = ((xc - bw / 2) * width, (yc - bh / 2) * height, (xc + bw / 2) * width, (yc + bh / 2) * height)
    region = crop_box(box, base.size)
    scale = side / (region[2] - region[0])
    plain = base.crop(region).resize((side, round((region[3] - region[1]) * scale)), Image.LANCZOS)

    def to_panel(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
        return [((x - region[0]) * scale, (y - region[1]) * scale) for x, y in points]

    polygon = to_panel([(poly_n[i] * width, poly_n[i + 1] * height) for i in range(0, len(poly_n) - 1, 2)])
    rect = to_panel([(box[0], box[1]), (box[2], box[1]), (box[2], box[3]), (box[0], box[3])])
    over = plain.convert("RGBA")
    layer = Image.new("RGBA", over.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    # Solo relleno: es lo que rasteriza el entrenamiento; el contorno mostraría los tramos que unen partes sueltas.
    draw.polygon(polygon, fill=(255, 40, 80, 120))
    over = Image.alpha_composite(over, layer).convert("RGB")
    ImageDraw.Draw(over).polygon(rect, outline=(255, 255, 0))
    # Un segundo recorte sin nada dibujado: sirve para juzgar el objeto real sin que el color lo tape.
    return {"id": item["id"], "class": item["class"], "with_mask": _jpeg_b64(over), "plain": _jpeg_b64(plain)}


def _jpeg_b64(image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def cmd_build(args: argparse.Namespace) -> int:
    sample = json.loads(args.sample.read_text(encoding="utf-8"))
    items = [render_item(item, args.dataset, args.masks) for item in sample["items"]]
    data = {"seed": sample["seed"], "total": len(items), "items": items}
    html = TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", json.dumps(data, ensure_ascii=False))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")
    print(f"OK: {len(items)} máscaras en {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Revisión manual de máscaras (T3.2).")
    sub = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    common.add_argument("--masks", type=Path, default=Path.home() / "ceia_sam_masks" / "sam_b",
                        help="carpeta con las máscaras de SAM (el zip del release masks-t3.1 descomprimido)")
    s = sub.add_parser("sample", parents=[common], help="sortea las máscaras a revisar")
    s.add_argument("--per-class", type=int, default=20)
    s.add_argument("--seed", type=int, default=SEED)
    s.add_argument("--out", type=Path, default=DEFAULT_SAMPLE)
    s.set_defaults(func=cmd_sample)
    b = sub.add_parser("build", parents=[common], help="arma el HTML de revisión")
    b.add_argument("--sample", type=Path, default=DEFAULT_SAMPLE)
    b.add_argument("--out", type=Path, required=True, help="HTML de salida, fuera del repo")
    b.set_defaults(func=cmd_build)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
