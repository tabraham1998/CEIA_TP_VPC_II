#!/usr/bin/env python3
"""Re-split estratificado y reproducible del dataset (T1.3). Escribe el manifiesto `data/splits.json`.

El split original de Roboflow agrupa por carpeta de origen: el test no tiene ninguna instancia de GLASS
y el valid casi no tiene PAPER. Este script:

1. Une las 10.464 imágenes de train, valid y test.
2. Agrupa los casi-duplicados en dos pasos, invariantes a volteos y rotaciones de 90° (Roboflow aplicó esas
   transformaciones al azar al exportar): un hash perceptual (pHash) propone candidatos y la correlación de
   píxeles (NCC) en la mejor orientación los confirma. El pHash solo no alcanza: con objetos sueltos sobre
   fondo blanco confunde botellas distintas. Un grupo nunca se reparte entre particiones: así no se filtran
   imágenes parecidas de train a test.
3. Parte 70 / 15 / 15 con estratificación iterativa multietiqueta (Sechidis et al., 2011) sobre los grupos,
   usando las clases presentes en cada imagen, con semilla 42.

Uso (desde la raíz del repo):

    python src/make_splits.py              # escribe data/splits.json
    python src/make_splits.py --check      # recalcula y verifica que coincide con el manifiesto versionado

El manifiesto no guarda fechas ni rutas absolutas: re-ejecutar el script da exactamente el mismo archivo.
Las carpetas en formato YOLO se arman a partir del manifiesto con `src/build_yolo_split.py`.

Códigos de salida: 0 todo bien, 1 el manifiesto no cumple el criterio o (--check) no coincide.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

SEED = 42
RATIOS: Mapping[str, float] = {"train": 0.70, "valid": 0.15, "test": 0.15}
CLASSES = ["BIODEGRADABLE", "CARDBOARD", "GLASS", "METAL", "PAPER", "PLASTIC"]
SOURCE_SPLITS = ("train", "valid", "test")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

DEFAULT_SOURCE = Path("data/raw/garbage-classification-3-v2")
DEFAULT_OUT = Path("data/splits.json")

HASH_SIZE = 8  # 8x8 coeficientes DCT -> hash de 64 bits
HASH_IMG = 32  # la imagen se reduce a 32x32 en escala de grises antes de la DCT
# Umbrales elegidos inspeccionando pares de muestra (ver el PR de T1.3): con pHash <= 8 y NCC >= 0,95 todos los
# pares mirados eran la misma foto (espejada, rotada o recortada); entre 0,90 y 0,95 aparecen objetos distintos.
DEFAULT_THRESHOLD = 8  # distancia de Hamming máxima (de 64 bits) para que un par sea candidato
DEFAULT_NCC = 0.95  # correlación mínima de píxeles (64x64, mejor orientación) para confirmar el candidato
NCC_IMG = 64

# Criterio de aceptación del issue #3.
MIN_INSTANCES = 100
MAX_RATIO_DEVIATION = 0.02


# --------------------------------------------------------------------------- lectura del dataset


def load_items(source: Path) -> list[dict]:
    """Lista las imágenes de las tres particiones originales con sus etiquetas.

    Cada ítem: {"name", "source_split", "classes" (conjunto de índices), "instances" (Counter por índice)}.
    Ordenado por nombre, para que el resultado no dependa del orden del sistema de archivos.
    """
    items: list[dict] = []
    seen: set[str] = set()
    for split in SOURCE_SPLITS:
        images_dir, labels_dir = source / split / "images", source / split / "labels"
        if not images_dir.is_dir():
            raise FileNotFoundError(f"no existe {images_dir}: corré primero  python src/download_dataset.py")
        for image in images_dir.iterdir():
            if image.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            if image.name in seen:
                raise ValueError(f"nombre repetido entre particiones: {image.name}")
            seen.add(image.name)
            label = labels_dir / f"{image.stem}.txt"
            instances = Counter(int(line.split()[0]) for line in label.read_text().splitlines() if line.strip())
            items.append({"name": image.name, "source_split": split, "path": image,
                          "classes": set(instances), "instances": instances})
    items.sort(key=lambda it: it["name"])
    return items


# --------------------------------------------------------------------------- hash perceptual


def _dct_matrix(n: int) -> np.ndarray:
    """Matriz de la DCT-II ortonormal de tamaño n (se implementa a mano para no sumar scipy)."""
    k = np.arange(n)[:, None]
    x = np.arange(n)[None, :]
    m = np.cos(np.pi * (2 * x + 1) * k / (2 * n)) * np.sqrt(2 / n)
    m[0] /= np.sqrt(2)
    return m


_DCT = _dct_matrix(HASH_IMG)
_BIT_WEIGHTS = (1 << np.arange(HASH_SIZE * HASH_SIZE, dtype=np.uint64)).astype(np.uint64)


def phash_bits(gray: np.ndarray) -> np.uint64:
    """pHash de una imagen en escala de grises de HASH_IMG x HASH_IMG: bits = coeficientes DCT bajos > mediana."""
    coeffs = (_DCT @ gray @ _DCT.T)[:HASH_SIZE, :HASH_SIZE].ravel()
    bits = coeffs > np.median(coeffs)
    return np.uint64(np.sum(_BIT_WEIGHTS[bits], dtype=np.uint64))


def dihedral_hashes(gray: np.ndarray) -> np.ndarray:
    """Los 8 pHash de la imagen bajo las rotaciones de 90° y sus versiones volteadas."""
    out = []
    for flipped in (gray, gray[:, ::-1]):
        for k in range(4):
            out.append(phash_bits(np.rot90(flipped, k)))
    return np.array(out, dtype=np.uint64)


def image_to_gray(path: Path) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as img:
        small = img.convert("L").resize((HASH_IMG, HASH_IMG), Image.Resampling.LANCZOS)
    return np.asarray(small, dtype=np.float64)


def compute_hashes(paths: Sequence[Path]) -> np.ndarray:
    """Matriz (n, 8) con los hashes diédricos de cada imagen."""
    return np.stack([dihedral_hashes(image_to_gray(p)) for p in paths])


def min_dihedral_distance(hashes: np.ndarray, chunk: int = 256) -> Iterable[tuple[int, np.ndarray]]:
    """Para cada fila i, la distancia mínima (sobre las 8 orientaciones) entre la imagen i y cada j > i.

    Devuelve pares (i, distancias a i+1..n-1) por bloques para no armar la matriz n x n de una vez.
    """
    n = len(hashes)
    base = hashes[:, 0]
    for start in range(0, n, chunk):
        block = hashes[start:start + chunk]  # (b, 8)
        # distancia de cada orientación de la imagen i al hash original de j; mínimo sobre las 8
        dist = np.bitwise_count(block[:, :, None] ^ base[None, None, :]).min(axis=1)  # (b, n)
        for offset, row in enumerate(dist):
            i = start + offset
            yield i, row[i + 1:]


def image_to_thumb(path: Path) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as img:
        small = img.convert("L").resize((NCC_IMG, NCC_IMG), Image.Resampling.BILINEAR)
    return np.asarray(small, dtype=np.float64)


def max_dihedral_ncc(a: np.ndarray, b: np.ndarray) -> float:
    """Correlación normalizada máxima entre `a` y las 8 orientaciones de `b`. 1 = idénticas salvo brillo/contraste."""
    x = a - a.mean()
    best = -1.0
    for flipped in (b, b[:, ::-1]):
        for k in range(4):
            y = np.rot90(flipped, k)
            y = y - y.mean()
            denom = np.sqrt((x * x).sum() * (y * y).sum())
            best = max(best, float((x * y).sum() / denom) if denom else 0.0)
    return best


def near_duplicate_groups(
    hashes: np.ndarray,
    threshold: int,
    verify: Callable[[int, int], bool] | None = None,
) -> list[list[int]]:
    """Agrupa (componentes conexas) los pares a distancia de Hamming <= threshold que además pasan `verify`.

    Devuelve los grupos ordenados por su primer índice: el resultado es determinista.
    """
    parent = list(range(len(hashes)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, row in min_dihedral_distance(hashes):
        for j in np.nonzero(row <= threshold)[0]:
            other = i + 1 + int(j)
            if verify is not None and not verify(i, other):
                continue
            a, b = find(i), find(other)
            if a != b:
                parent[max(a, b)] = min(a, b)

    groups: dict[int, list[int]] = {}
    for i in range(len(hashes)):
        groups.setdefault(find(i), []).append(i)
    return sorted(groups.values(), key=lambda g: g[0])


# --------------------------------------------------------------------------- estratificación


def iterative_stratification(
    group_labels: Sequence[Counter],
    group_sizes: Sequence[int],
    ratios: Mapping[str, float] = RATIOS,
    seed: int = SEED,
) -> list[str]:
    """Estratificación iterativa multietiqueta (Sechidis et al., 2011) a nivel de grupo.

    `group_labels[g]` cuenta, para cada clase, cuántas imágenes del grupo g la contienen.
    Devuelve la partición asignada a cada grupo. Determinista para una semilla dada.
    """
    rng = random.Random(seed)
    splits = list(ratios)
    n_images = sum(group_sizes)
    totals: Counter = Counter()
    for labels in group_labels:
        totals.update(labels)

    want_size = {s: ratios[s] * n_images for s in splits}
    want_label = {s: {c: ratios[s] * totals[c] for c in totals} for s in splits}
    assignment: list[str | None] = [None] * len(group_labels)
    remaining = set(range(len(group_labels)))

    # Orden aleatorio pero fijo de los grupos: desempata sin depender del orden de entrada.
    order = list(range(len(group_labels)))
    rng.shuffle(order)
    position = {g: k for k, g in enumerate(order)}

    def assign(g: int, split: str) -> None:
        assignment[g] = split
        remaining.discard(g)
        want_size[split] -= group_sizes[g]
        for c, n in group_labels[g].items():
            want_label[split][c] -= n

    while remaining:
        left: Counter = Counter()
        for g in remaining:
            left.update(group_labels[g])
        left = Counter({c: n for c, n in left.items() if n > 0})
        if not left:  # grupos sin etiquetas: por tamaño restante
            for g in sorted(remaining, key=position.get):
                assign(g, max(splits, key=lambda s: (want_size[s], -splits.index(s))))
            break
        # La clase con menos imágenes sin asignar se reparte primero: es la más difícil de balancear.
        label = min(left, key=lambda c: (left[c], c))
        for g in sorted((g for g in remaining if group_labels[g].get(label)), key=position.get):
            split = max(splits, key=lambda s: (want_label[s][label], want_size[s], -splits.index(s)))
            assign(g, split)
    return [a for a in assignment]  # type: ignore[misc]


# --------------------------------------------------------------------------- manifiesto


def split_stats(items: Sequence[dict], assignment: Mapping[str, str]) -> dict:
    """Imágenes, imágenes con cada clase e instancias de cada clase, por partición."""
    stats = {s: {"images": 0, "images_per_class": Counter(), "instances_per_class": Counter()} for s in RATIOS}
    for it in items:
        s = stats[assignment[it["name"]]]
        s["images"] += 1
        s["images_per_class"].update(CLASSES[c] for c in it["classes"])
        s["instances_per_class"].update({CLASSES[c]: n for c, n in it["instances"].items()})
    return {
        split: {
            "images": s["images"],
            "images_per_class": {c: s["images_per_class"][c] for c in CLASSES},
            "instances_per_class": {c: s["instances_per_class"][c] for c in CLASSES},
        }
        for split, s in stats.items()
    }


def check_criteria(stats: Mapping[str, dict], ratios: Mapping[str, float] = RATIOS) -> list[str]:
    """Problemas respecto del criterio de aceptación del issue #3. Lista vacía = se cumple."""
    problems = []
    total = sum(s["images"] for s in stats.values())
    for split, s in stats.items():
        share = s["images"] / total
        if abs(share - ratios[split]) > MAX_RATIO_DEVIATION:
            problems.append(f"{split}: {share:.1%} de las imágenes, se pidió {ratios[split]:.0%} ± 2 %")
        for cls in CLASSES:
            if s["instances_per_class"][cls] < MIN_INSTANCES:
                problems.append(f"{split}: {cls} tiene {s['instances_per_class'][cls]} instancias (mínimo {MIN_INSTANCES})")
    return problems


def build_manifest(source: Path, threshold: int = DEFAULT_THRESHOLD, min_ncc: float = DEFAULT_NCC, seed: int = SEED) -> dict:
    items = load_items(source)
    hashes = compute_hashes([it["path"] for it in items])

    thumbs: dict[int, np.ndarray] = {}  # solo se calculan para los candidatos

    def thumb(i: int) -> np.ndarray:
        if i not in thumbs:
            thumbs[i] = image_to_thumb(items[i]["path"])
        return thumbs[i]

    groups = near_duplicate_groups(hashes, threshold, lambda i, j: max_dihedral_ncc(thumb(i), thumb(j)) >= min_ncc)

    group_labels = [Counter(c for i in g for c in items[i]["classes"]) for g in groups]
    group_sizes = [len(g) for g in groups]
    group_split = iterative_stratification(group_labels, group_sizes, RATIOS, seed)

    assignment = {items[i]["name"]: split for g, split in zip(groups, group_split) for i in g}
    stats = split_stats(items, assignment)
    duplicates = [sorted(items[i]["name"] for i in g) for g in groups if len(g) > 1]
    original = {it["name"]: it["source_split"] for it in items}

    return {
        "version": 1,
        "dataset": {"roboflow": "material-identification/garbage-classification-3", "version": 2,
                    "images": len(items), "classes": CLASSES},
        "method": {
            "seed": seed,
            "ratios": dict(RATIOS),
            "stratification": "iterativa multietiqueta (Sechidis et al., 2011) por grupos, "
                              "con las clases presentes en cada imagen",
            "near_duplicates": f"candidatos con pHash DCT de {HASH_SIZE * HASH_SIZE} bits a distancia de Hamming <= {threshold}, "
                               f"confirmados con correlación de píxeles {NCC_IMG}x{NCC_IMG} >= {min_ncc}; "
                               "ambos invariantes a volteos y rotaciones de 90°",
            "hamming_threshold": threshold,
            "min_ncc": min_ncc,
            "generated_by": "src/make_splits.py",
        },
        "stats": stats,
        "moved_from_original": {
            split: dict(sorted(Counter(original[n] for n, s in assignment.items() if s == split).items()))
            for split in RATIOS
        },
        "near_duplicate_groups": duplicates,
        "splits": {split: sorted(n for n, s in assignment.items() if s == split) for split in RATIOS},
    }


def dumps(manifest: Mapping) -> str:
    return json.dumps(manifest, indent=1, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Re-split estratificado y reproducible del dataset.")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help=f"dataset descargado (por defecto {DEFAULT_SOURCE})")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"manifiesto a escribir (por defecto {DEFAULT_OUT})")
    parser.add_argument("--threshold", type=int, default=DEFAULT_THRESHOLD, help="distancia de Hamming máxima de los candidatos")
    parser.add_argument("--min-ncc", type=float, default=DEFAULT_NCC, help="correlación mínima para confirmar un casi-duplicado")
    parser.add_argument("--check", action="store_true", help="no escribe: verifica que el manifiesto existente sea idéntico")
    args = parser.parse_args(argv)

    manifest = build_manifest(args.source, args.threshold, args.min_ncc)
    text = dumps(manifest)

    for split, s in manifest["stats"].items():
        print(f"{split:5s} {s['images']:5d} imágenes | " + " ".join(f"{c[:4]} {s['instances_per_class'][c]}" for c in CLASSES))
    print(f"grupos de casi-duplicados: {len(manifest['near_duplicate_groups'])} "
          f"({sum(len(g) for g in manifest['near_duplicate_groups'])} imágenes)")

    problems = check_criteria(manifest["stats"])
    for problem in problems:
        print(f"  ✗ {problem}", file=sys.stderr)

    if args.check:
        if not args.out.is_file() or args.out.read_text(encoding="utf-8") != text:
            print(f"✗ {args.out} no coincide con lo que genera el script", file=sys.stderr)
            return 1
        print(f"OK: {args.out} coincide exactamente con lo que genera el script.")
        return 1 if problems else 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(f"Escrito {args.out}.")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
