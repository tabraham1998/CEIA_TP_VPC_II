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
from typing import Any, Mapping, Sequence

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SPLITS = REPO_ROOT / "data" / "splits.json"
BASELINE_CONFIG = REPO_ROOT / "configs" / "baseline-yolo11s.yaml"
BENCHMARK_CONFIG = REPO_ROOT / "configs" / "benchmark-yolo11s-pretrained.yaml"
AUG_CONFIG = REPO_ROOT / "configs" / "rtdetr-l-aug.yaml"
OUTPUT = REPO_ROOT / "paper" / "generated" / "datos.tex"

# Corridas de results/ que alimentan el texto (T5.3). La clave es el nombre corto que usa `result_macros`.
RESULTS = {
    "base": "results/E2/baseline-yolo11s.json",
    "res640": "results/E2/ablation-res640-e50-yolo11s.json",
    "rtdetr": "results/E3/rtdetr-l-b50.json",
    "rfs": "results/E2/rtdetr-l-rfs.json",
    "aug": "results/E2/rtdetr-l-aug.json",
    "err_base": "results/E2/analisis-errores-baseline.json",
    "err_rtdetr": "results/E2/analisis-errores-rtdetr-l-b50.json",
    "bench_yolo": "results/E3/benchmark-yolo11s-baseline.json",
    "bench_rtdetr": "results/E3/benchmark-rtdetr-l-b50.json",
    "bench_416": "results/E2/benchmark-baseline-yolo11s-416-t26.json",
    "bench_640": "results/E2/benchmark-res640-e50-yolo11s.json",
    "sam": "results/E3/sam-masks-sam_b.json",
    "mask_review": "results/E3/validacion-mascaras.json",
    "seg_dataset": "results/E3/dataset-yolo-seg.json",
    "comp_a": "results/E3/comparacion-a.json",
    "bench_a_det": "results/E3/benchmark-comparacion-a-yolo11s.json",
    "bench_a_seg": "results/E3/benchmark-comparacion-a-yolo11s-seg.json",
    "externas": "results/E4/imagenes-externas.json",
    "video_yolo": "results/E4/video-demo-yolo11s.json",
    "video_seg": "results/E4/video-demo-yolo11s-seg.json",
    "video_rtdetr": "results/E4/video-demo-rtdetr-l.json",
    "video_sam": "results/E4/video-demo-yolo11s-sam_b.json",
}
VIDEO_RUNS = ("video_yolo", "video_seg", "video_rtdetr", "video_sam")
SAM_PILOT_GLOB = "results/E3/sam-pilot-sam_{model}-*.json"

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


def median(values: list[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    return ordered[mid] if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2


def errors_summary(err: Mapping[str, Any]) -> dict[str, float]:
    """Etiquetas no acertadas, cuántas no tienen ninguna detección y cuántas se confunden de clase.

    Sale de la matriz de confusión del análisis de errores (filas: clase real; la última columna es «fondo»).
    """
    matrix = err["confusion_matrix"]
    order, rows = matrix["order"], matrix["rows_true_cols_pred"]
    background = order.index("FONDO")
    missed = sum(row[background] for i, row in enumerate(rows) if i != background)
    confused = sum(v for i, row in enumerate(rows) if i != background for j, v in enumerate(row) if j not in (i, background))
    return {"missed": missed, "confused": confused, "wrong": missed + confused}


def full_image_boxes(per_image: Sequence[Mapping[str, Any]], model: str, cls: str = "PAPER", min_area: float = 0.6) -> int:
    """Imágenes externas con alguna caja de `cls` que cubre más de `min_area` de la imagen (T4.1)."""
    def area(b: Sequence[float]) -> float:
        return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return sum(any(p["class"] == cls and area(p["box_xyxyn"]) > min_area for p in r[model]["predictions"]) for r in per_image)


def check_same_video(r: Mapping[str, Mapping[str, Any]]) -> None:
    """Las corridas de la demo (T4.6) solo se comparan si usaron el mismo video, los mismos cuadros y la misma máquina."""
    keys = {
        (r[k]["extra"]["video_sha256"], r[k]["metrics"]["frames"], r[k]["hardware"]["processor"], r[k]["hardware"]["device"])
        for k in VIDEO_RUNS
    }
    if len(keys) != 1:
        raise ValueError(f"las corridas de la demo no son comparables (video, cuadros, procesador, dispositivo): {keys}")


def result_macros(r: Mapping[str, Mapping[str, Any]], aug_config: Mapping[str, Any], sam_pilot: Mapping[str, Any]) -> dict[str, str]:
    """Cifras de los resultados (T5.3) y de las máscaras (T3.1 a T3.3), leídas de los JSON de `RESULTS`."""
    m = {key: run["metrics"] for key, run in r.items()}
    check_same_video(r)
    base_test, rt_test = m["base"]["test"], m["rtdetr"]["test"]
    base_classes = {c: v["map50_95"] for c, v in base_test["per_class"].items()}
    best, worst = max(base_classes, key=base_classes.get), min(base_classes, key=base_classes.get)
    eb, er = m["err_base"], m["err_rtdetr"]
    sb, sr = errors_summary(eb), errors_summary(er)
    dense_labels = eb["labels_by_density"]["16+"]
    review = m["mask_review"]["review"]["share"]
    seg = m["seg_dataset"]
    lat_yolo, lat_rt = m["bench_yolo"]["latency_ms"], m["bench_rtdetr"]["latency_ms"]
    sizes = {c["n"] for c in m["mask_review"]["review"]["by_class"].values()}
    if len(sizes) != 1:
        raise ValueError(f"la revisión de máscaras no tiene la misma cantidad por clase: {sizes}")
    per_class_n = sizes.pop()
    sam_pilot_images = sam_pilot["images"]
    det_a, seg_a = m["comp_a"]["models"]["yolo11s"]["test"], m["comp_a"]["models"]["yolo11s-seg"]["test"]
    lat_a_det, lat_a_seg = m["bench_a_det"]["latency_ms"], m["bench_a_seg"]["latency_ms"]
    ext, ext_images = m["externas"], r["externas"]["extra"]["per_image"]
    return {
        # Baseline yolo11s a 416 px (T2.2)
        "BaseMapTest": fmt_dec(base_test["map50_95"], 3),
        "BaseMapCincuentaTest": fmt_dec(base_test["map50"], 3),
        "BaseMejorClase": best,
        "BaseMejorClaseMap": fmt_dec(base_classes[best], 3),
        "BasePeorClase": worst,
        "BasePeorClaseMap": fmt_dec(base_classes[worst], 3),
        # Análisis de errores del baseline en valid (T2.3)
        "ErrUmbralBase": fmt_dec(eb["conf_threshold"]),
        "ErrNoAcertadas": fmt_int(sb["wrong"]),
        "ErrNoDetectadas": fmt_int(sb["missed"]),
        "ErrNoDetectadasPct": fmt_pct(sb["missed"] / sb["wrong"]),
        "ErrConfusiones": fmt_int(sb["confused"]),
        "ErrRecallChicos": fmt_dec(eb["recall_by_size"]["chico"]["todas"]),
        "ErrRecallGrandes": fmt_dec(eb["recall_by_size"]["grande"]["todas"]),
        "ErrRecallPocos": fmt_dec(eb["recall_by_density"]["1-3"]["todas"]),
        "ErrRecallDensas": fmt_dec(eb["recall_by_density"]["16+"]["todas"]),
        "ErrImagenesDensas": fmt_int(eb["images_by_density"]["16+"]),
        "ErrImagenesValid": fmt_int(eb["n_images"]),
        "ErrPctEtiquetasDensas": fmt_pct(dense_labels / eb["n_labels"]),
        "ErrAreaDensas": fmt_int(round(eb["median_label_area_px2"]["imagenes_16+"])),
        "ErrAreaResto": fmt_int(round(eb["median_label_area_px2"]["resto"])),
        "ErrRecallPaperDensas": fmt_dec(eb["recall_by_density"]["16+"]["PAPER"]),
        "ErrRecallCardboardDensas": fmt_dec(eb["recall_by_density"]["16+"]["CARDBOARD"]),
        "ErrEtiquetasBio": fmt_int(eb["per_class"]["BIODEGRADABLE"]["etiquetas"]),
        "ErrEtiquetasCardboard": fmt_int(eb["per_class"]["CARDBOARD"]["etiquetas"]),
        "ErrRecallBio": fmt_dec(eb["per_class"]["BIODEGRADABLE"]["recall"]),
        "ErrRecallCardboard": fmt_dec(eb["per_class"]["CARDBOARD"]["recall"]),
        "ErrCajasImagen": fmt_int(eb["labels_covering_90pct_of_image"]),
        # Comparación B: RT-DETR-L (T3.6) y sus errores en valid (T2.3)
        "RtMapTest": fmt_dec(rt_test["map50_95"], 3),
        "RtMapCincuentaTest": fmt_dec(rt_test["map50"], 3),
        "ErrUmbralRt": fmt_dec(er["conf_threshold"]),
        "RtNoDetectadasPct": fmt_pct(sr["missed"] / sr["wrong"]),
        "RtConfusiones": fmt_int(sr["confused"]),
        "RtRecallChicos": fmt_dec(er["recall_by_size"]["chico"]["todas"]),
        "RtRecallDensas": fmt_dec(er["recall_by_density"]["16+"]["todas"]),
        "RtRecallPaperDensas": fmt_dec(er["recall_by_density"]["16+"]["PAPER"]),
        "LatYolo": fmt_dec(lat_yolo, 1),
        "FpsYolo": fmt_dec(m["bench_yolo"]["fps"], 1),
        "LatRt": fmt_dec(lat_rt, 1),
        "FpsRt": fmt_dec(m["bench_rtdetr"]["fps"], 1),
        "LatRazonRt": str(round(lat_rt / lat_yolo)),
        # Desbalance sobre RT-DETR-L (T2.4)
        "RfsMapTest": fmt_dec(m["rfs"]["test"]["map50_95"], 3),
        "AugMapTest": fmt_dec(m["aug"]["test"]["map50_95"], 3),
        "AugEscala": fmt_dec(aug_config["train"]["scale"], 1),
        "AugMixup": fmt_dec(aug_config["train"]["mixup"]),
        # Ablación de resolución a 50 épocas (T2.6), latencia medida en otra máquina que la de T3.6
        "ResMapTest": fmt_dec(m["res640"]["test"]["map50_95"], 3),
        "ResMapCincuentaTest": fmt_dec(m["res640"]["test"]["map50"], 3),
        "LatCuatro": fmt_dec(m["bench_416"]["latency_ms"], 1),
        "FpsCuatro": fmt_dec(m["bench_416"]["fps"], 1),
        "LatSeis": fmt_dec(m["bench_640"]["latency_ms"], 1),
        "FpsSeis": fmt_dec(m["bench_640"]["fps"], 1),
        # Máscaras con SAM: piloto y generación (T3.1), revisión (T3.2) y dataset YOLO-seg (T3.3)
        "SamPilotoB": fmt_dec(median(sam_pilot["b"]), 1),
        "SamPilotoL": fmt_dec(median(sam_pilot["l"]), 1),
        "SamPilotoImagenes": fmt_int(sam_pilot_images),
        "SamCajas": fmt_int(m["sam"]["input_boxes"]),
        "SamPoligonos": fmt_int(m["sam"]["output_polygons"]),
        "SamCobertura": fmt_pct(m["sam"]["coverage"], 2),
        "RevMascaras": fmt_int(m["mask_review"]["review"]["n"]),
        "RevPorClase": fmt_int(per_class_n),
        "RevBuenasPct": fmt_pct(review["buena"]),
        "RevParcialesPct": fmt_pct(review["parcial"]),
        "RevMalasPct": fmt_pct(review["mala"]),
        "RevMalasMin": fmt_pct(review["mala_ic95"][0]),
        "RevMalasMax": fmt_pct(review["mala_ic95"][1]),
        "SegDescartadasPct": fmt_pct(seg["masks_dropped"] / seg["masks_in"], 1),
        "SegMascaras": fmt_int(seg["masks_out"]),
        "SegImagenes": fmt_int(seg["images_out"]),
        # Comparación A: yolo11s contra yolo11s-seg sobre el test del dataset de segmentación (T3.5)
        "CompDetMapTest": fmt_dec(det_a["map50_95"], 3),
        "CompDetMapCincuentaTest": fmt_dec(det_a["map50"], 3),
        "CompSegMapTest": fmt_dec(seg_a["map50_95"], 3),
        "CompSegMapCincuentaTest": fmt_dec(seg_a["map50"], 3),
        "CompMascaraMapTest": fmt_dec(seg_a["mask"]["map50_95"], 3),
        "CompMascaraMapCincuentaTest": fmt_dec(seg_a["mask"]["map50"], 3),
        "CompSegCardboard": fmt_dec(seg_a["per_class"]["CARDBOARD"]["map50_95"], 3),
        "CompDetCardboard": fmt_dec(det_a["per_class"]["CARDBOARD"]["map50_95"], 3),
        "CompSegBio": fmt_dec(seg_a["per_class"]["BIODEGRADABLE"]["map50_95"], 3),
        "CompDetBio": fmt_dec(det_a["per_class"]["BIODEGRADABLE"]["map50_95"], 3),
        "LatCompDet": fmt_dec(lat_a_det, 1),
        "FpsCompDet": fmt_dec(m["bench_a_det"]["fps"], 1),
        "LatCompSeg": fmt_dec(lat_a_seg, 1),
        "FpsCompSeg": fmt_dec(m["bench_a_seg"]["fps"], 1),
        "LatCompExtraPct": fmt_pct(lat_a_seg / lat_a_det - 1),
        # Imágenes externas al dataset (T4.1)
        "ExtImagenes": fmt_int(ext["images"]),
        "ExtPorClase": fmt_int(ext["images"] // len(ext["yolo11s"]["outcomes_by_class"])),
        "ExtAciertosDet": fmt_int(ext["yolo11s"]["outcomes"]["acierto"]),
        "ExtAciertosSeg": fmt_int(ext["yolo11s-seg"]["outcomes"]["acierto"]),
        "ExtCajaEnteraDet": fmt_int(full_image_boxes(ext_images, "yolo11s")),
        "ExtCajaEnteraSeg": fmt_int(full_image_boxes(ext_images, "yolo11s-seg")),
        "ExtBioDet": fmt_int(ext["yolo11s"]["predicted_classes"].get("BIODEGRADABLE", 0)),
        "ExtBioSeg": fmt_int(ext["yolo11s-seg"]["predicted_classes"].get("BIODEGRADABLE", 0)),
        # Demo en video: FPS de inferencia de cada modelo sobre el mismo clip, en CPU (T4.6)
        "VidCuadros": fmt_int(m["video_yolo"]["frames"]),
        "VidFpsYolo": fmt_dec(m["video_yolo"]["fps"], 1),
        "VidFpsSeg": fmt_dec(m["video_seg"]["fps"], 1),
        "VidFpsRt": fmt_dec(m["video_rtdetr"]["fps"], 1),
        "VidFpsSam": fmt_dec(m["video_sam"]["fps"], 2),
        "VidSegSamSeg": fmt_int(round(m["video_sam"]["latency_ms"] / 1000)),
        "VidRazonSam": fmt_int(round(m["video_sam"]["latency_ms"] / m["video_seg"]["latency_ms"])),
    }


def render(values: Mapping[str, str]) -> str:
    lines = [
        "% Archivo generado por src/paper_numbers.py: no editar a mano.",
        "% Regenerar con `make paper-data` (o `python src/paper_numbers.py`).",
    ]
    lines += [f"\\newcommand{{\\{name}}}{{{value}}}" for name, value in values.items()]
    return "\n".join(lines) + "\n"


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_results() -> dict[str, Any]:
    return {key: load_json(REPO_ROOT / rel) for key, rel in RESULTS.items()}


def load_sam_pilot() -> dict[str, Any]:
    """Piloto de T3.1: segundos por imagen (mediana de cada corrida) por variante de SAM, e imágenes de la muestra."""
    runs = {model: [load_json(p)["metrics"] for p in sorted(REPO_ROOT.glob(SAM_PILOT_GLOB.format(model=model)))] for model in ("b", "l")}
    images = {run["images_inferred"] for model_runs in runs.values() for run in model_runs}
    if len(images) != 1:
        raise ValueError(f"las corridas del piloto de SAM no usaron la misma muestra: {images}")
    pilot: dict[str, Any] = {model: [run["latency_ms"] / 1000 for run in model_runs] for model, model_runs in runs.items()}
    pilot["images"] = images.pop()
    return pilot


def build() -> str:
    splits = load_json(SPLITS)
    baseline = yaml.safe_load(BASELINE_CONFIG.read_text(encoding="utf-8"))
    benchmark = yaml.safe_load(BENCHMARK_CONFIG.read_text(encoding="utf-8"))
    aug = yaml.safe_load(AUG_CONFIG.read_text(encoding="utf-8"))
    values = macros(splits, baseline, benchmark)
    values.update(result_macros(load_results(), aug, load_sam_pilot()))
    bad = [name for name in values if not MACRO_NAME_RE.match(name)]
    if bad:
        raise ValueError(f"nombres de macro inválidos (solo letras): {bad}")
    return render(values)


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
