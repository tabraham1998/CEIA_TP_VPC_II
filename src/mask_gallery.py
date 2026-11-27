#!/usr/bin/env python3
"""Galería de las máscaras que el umbral de T3.2 descarta (para mirarlas a ojo antes de entrenar, T3.3).

    python src/mask_gallery.py --out ~/ceia_mask_review/descartadas.html [--per-reason 40]

Mide todas las máscaras del dataset, agrupa las descartadas por motivo (`mask_checks.flag_reasons`, el primero de
cada máscara) y muestra una muestra al azar (semilla 42) de cada grupo, con el total real. Cada tarjeta enseña el
recorte con la máscara en rojo y la caja en amarillo; un clic muestra el mismo recorte sin dibujar.
El HTML lleva las imágenes embebidas y se guarda fuera del repo.
"""
from __future__ import annotations

import argparse
import html
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mask_checks import all_features, flag_reasons  # noqa: E402
from mask_review import DEFAULT_DATASET, SEED, render_item  # noqa: E402

THUMB = 300


def group_by_reason(rows: list[dict]) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        reasons = flag_reasons(row)
        if reasons:
            groups[reasons[0]].append(row)
    return groups


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Galería de máscaras descartadas (T3.3).")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--masks", type=Path, default=Path.home() / "ceia_sam_masks" / "sam_b")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-reason", type=int, default=40)
    args = parser.parse_args(argv)

    groups = group_by_reason(all_features(args.dataset, args.masks))
    rng = random.Random(SEED)
    sections = []
    for reason in sorted(groups, key=lambda r: -len(groups[r])):
        pool = sorted(groups[reason], key=lambda r: (r["split"], r["image"], r["index"]))
        pick = rng.sample(pool, min(args.per_reason, len(pool)))
        cards = []
        for number, row in enumerate(pick):
            item = {"id": f"g{number}", **{k: row[k] for k in ("split", "image", "index", "class")}}
            img = render_item(item, args.dataset, args.masks, side=THUMB)
            cap = f'{html.escape(row["class"])} · área/caja {row["ratio"]:.2f} · piezas {row["components"]}'
            cards.append(f'<figure><img src="{img["with_mask"]}" data-a="{img["with_mask"]}" data-b="{img["plain"]}">'
                         f'<figcaption>{cap}</figcaption></figure>')
        sections.append(f'<h2>{html.escape(reason)} <small>({len(groups[reason])} máscaras; se muestran '
                        f'{len(pick)})</small></h2><div class="grid">{"".join(cards)}</div>')
    total = sum(len(v) for v in groups.values())
    page = f"""<!doctype html><html lang="es"><head><meta charset="utf-8"><title>Máscaras descartadas</title>
<style>body{{margin:0;background:#14161a;color:#e8eaed;font:15px system-ui,sans-serif;padding:16px}}
h2{{margin:28px 0 8px}}small{{color:#9aa0a6;font-weight:400}}.grid{{display:grid;gap:8px;
grid-template-columns:repeat(auto-fill,minmax({THUMB // 2 + 40}px,1fr))}}
figure{{margin:0;background:#1d2026;border:1px solid #2c3038;border-radius:6px;padding:6px}}
img{{width:100%;display:block;border-radius:4px;cursor:pointer}}figcaption{{font-size:12px;color:#9aa0a6;margin-top:3px}}
</style></head><body><h1>Máscaras descartadas por el umbral de T3.2</h1>
<p>{total} máscaras en total. Rojo = máscara, amarillo = caja. <b>Clic en una imagen</b> para ver el recorte sin dibujar.
Muestra al azar (semilla {SEED}) por motivo.</p>{"".join(sections)}
<script>document.querySelectorAll("img").forEach(i=>i.onclick=()=>{{i.src=i.src===i.dataset.a?i.dataset.b:i.dataset.a}})</script>
</body></html>"""
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(page, encoding="utf-8")
    print(f"OK: {total} descartadas, galería en {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")
    print(json.dumps({k: len(v) for k, v in groups.items()}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
