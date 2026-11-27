"""Comparación A (T3.5): detección (`yolo11s`) contra segmentación (`yolo11s-seg`).

Dos pasos, los dos desde la raíz del repo:

    python src/compare_det_seg.py measure --baseline <pesos yolo11s> --seg <pesos yolo11s-seg>
    python src/compare_det_seg.py report

`measure` evalúa los dos modelos sobre **el mismo** valid y test (el dataset `garbage-seg` de T3.3, donde las
cajas salen de los polígonos), para que el mAP de caja se compare punto a punto, y registra con `log_run` el mAP
de caja y de máscara, los parámetros y el tamaño de los pesos. La latencia se mide aparte con `src/benchmark.py`.

`report` no calcula nada: arma la tabla (Markdown) y la figura solo desde los JSON de `results/E3/`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.log_run import CLASSES, REPO_ROOT, log_run  # noqa: E402

RESULTS = REPO_ROOT / "results" / "E3"
OUT_DIR = REPO_ROOT / "docs" / "figuras"
DEFAULT_DATA = REPO_ROOT / "data" / "processed" / "garbage-seg" / "data.yaml"
RUN_ID = "comparacion-a"
BENCH = {"yolo11s": "benchmark-comparacion-a-yolo11s", "yolo11s-seg": "benchmark-comparacion-a-yolo11s-seg"}
LABELS = {"yolo11s": "yolo11s (detección)", "yolo11s-seg": "yolo11s-seg (segmentación)"}
COLORS = {"yolo11s": "#4C78A8", "yolo11s-seg": "#E4572E"}


def model_size(weights: Path) -> dict:
    from ultralytics import YOLO

    model = YOLO(str(weights))
    params = sum(p.numel() for p in model.model.parameters())
    return {"params_m": params / 1e6, "weights_mb": weights.stat().st_size / 1e6}


def cmd_measure(args: argparse.Namespace) -> int:
    from train import default_device, evaluate

    device = default_device()
    models = {}
    for name, weights in (("yolo11s", args.baseline), ("yolo11s-seg", args.seg)):
        entry = {"valid": evaluate(weights, args.data, "val", args.imgsz, device),
                 "test": evaluate(weights, args.data, "test", args.imgsz, device)}
        for part in ("valid", "test"):
            entry[part].pop("speed_ms", None)
        models[name] = {**entry, **model_size(weights)}
        print(f"{name}: test caja mAP50-95 {entry['test']['map50_95']:.4f}")
    path = log_run(
        "E3", "analysis", run_id=RUN_ID, model={"name": "yolo11s-vs-yolo11s-seg", "task": "segment"},
        metrics={"models": models, "evaluated_on": "garbage-seg"}, notes=(
            "T3.5: los dos modelos evaluados sobre el mismo valid y test del dataset de segmentación (T3.3), "
            "con las cajas derivadas de los polígonos."),
        extra={"imgsz": args.imgsz, "data": "data/processed/garbage-seg/data.yaml",
               "baseline_weights": "release weights-t2.2", "seg_weights": "release weights-t3.4"})
    print(f"OK: {path}")
    return 0


def load(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def collect(results_dir: Path = RESULTS) -> dict:
    """Reúne, por modelo, las cifras de la comparación desde los JSON ya registrados."""
    def read(name: str) -> dict:
        return json.loads((results_dir / f"{name}.json").read_text(encoding="utf-8"))

    measured = read(RUN_ID)["metrics"]["models"]
    out = {}
    for name, bench_id in BENCH.items():
        bench = read(bench_id)["metrics"]
        m = measured[name]
        out[name] = {
            "box_valid": m["valid"], "box_test": m["test"], "mask_valid": m["valid"].get("mask"),
            "mask_test": m["test"].get("mask"), "params_m": m["params_m"], "weights_mb": m["weights_mb"],
            "latency_ms": bench["latency_ms"], "latency_p95_ms": bench["latency_p95_ms"], "fps": bench["fps"],
            "postprocess_ms": bench["stages_ms"]["postprocess"],
        }
    return out


def f3(x: float | None) -> str:
    return "—" if x is None else f"{x:.3f}".replace(".", ",")


def table(data: dict) -> str:
    b, s = data["yolo11s"], data["yolo11s-seg"]
    rows = [
        ("mAP50 de caja, valid", f3(b["box_valid"]["map50"]), f3(s["box_valid"]["map50"])),
        ("mAP50-95 de caja, valid", f3(b["box_valid"]["map50_95"]), f3(s["box_valid"]["map50_95"])),
        ("mAP50 de caja, test", f3(b["box_test"]["map50"]), f3(s["box_test"]["map50"])),
        ("mAP50-95 de caja, test", f3(b["box_test"]["map50_95"]), f3(s["box_test"]["map50_95"])),
        ("mAP50 de máscara, test", "—", f3(s["mask_test"]["map50"])),
        ("mAP50-95 de máscara, test", "—", f3(s["mask_test"]["map50_95"])),
        ("Latencia mediana (ms)", f"{b['latency_ms']:.1f}".replace(".", ","), f"{s['latency_ms']:.1f}".replace(".", ",")),
        ("Latencia p95 (ms)", f"{b['latency_p95_ms']:.1f}".replace(".", ","), f"{s['latency_p95_ms']:.1f}".replace(".", ",")),
        ("FPS", f"{b['fps']:.1f}".replace(".", ","), f"{s['fps']:.1f}".replace(".", ",")),
        ("Parámetros (M)", f"{b['params_m']:.1f}".replace(".", ","), f"{s['params_m']:.1f}".replace(".", ",")),
        ("Tamaño de los pesos (MB)", f"{b['weights_mb']:.1f}".replace(".", ","), f"{s['weights_mb']:.1f}".replace(".", ",")),
    ]
    lines = ["| Métrica | yolo11s (detección) | yolo11s-seg (segmentación) |", "|---|---|---|"]
    lines += [f"| {a} | {x} | {y} |" for a, x, y in rows]
    return "\n".join(lines) + "\n"


def figure(data: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), gridspec_kw={"width_ratios": [1.1, 0.8, 1.6]})
    names = list(data)
    ax = axes[0]
    labels = ["mAP50\ncaja", "mAP50-95\ncaja", "mAP50\nmáscara", "mAP50-95\nmáscara"]
    for i, name in enumerate(names):
        d = data[name]
        vals = [d["box_test"]["map50"], d["box_test"]["map50_95"],
                d["mask_test"]["map50"] if d["mask_test"] else 0, d["mask_test"]["map50_95"] if d["mask_test"] else 0]
        xs = [k + (i - 0.5) * 0.38 for k in range(4)]
        ax.bar(xs, vals, 0.36, color=COLORS[name], label=LABELS[name])
        for x, v in zip(xs, vals):
            if v:
                ax.text(x, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(range(4), labels)
    ax.set_ylim(0, 0.85)
    ax.set_title("Precisión en test")
    ax.legend(fontsize=8, loc="upper right")
    ax = axes[1]
    for i, name in enumerate(names):
        d = data[name]
        ax.bar(i, d["latency_ms"], 0.6, color=COLORS[name], yerr=[[0], [d["latency_p95_ms"] - d["latency_ms"]]],
               capsize=4)
        ax.text(i, d["latency_p95_ms"] + 0.6, f"{d['latency_ms']:.1f} ms\n{d['fps']:.0f} FPS", ha="center", fontsize=8)
    ax.set_xticks(range(2), ["yolo11s", "yolo11s-seg"])
    ax.set_ylim(0, max(d["latency_p95_ms"] for d in data.values()) * 1.3)
    ax.set_title("Latencia (mediana y p95)")
    ax = axes[2]
    for i, name in enumerate(names):
        pc = data[name]["box_test"]["per_class"]
        xs = [k + (i - 0.5) * 0.38 for k in range(len(CLASSES))]
        ax.bar(xs, [pc[c]["map50_95"] for c in CLASSES], 0.36, color=COLORS[name])
    ax.set_xticks(range(len(CLASSES)), [c.title() for c in CLASSES], rotation=20, fontsize=8)
    ax.set_title("mAP50-95 de caja por clase (test)")
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)


def cmd_report(args: argparse.Namespace) -> int:
    data = collect()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "comparacion-a.md").write_text(table(data), encoding="utf-8")
    figure(data, OUT_DIR / "comparacion-a.png")
    print(table(data))
    print(f"OK: {OUT_DIR / 'comparacion-a.md'} y comparacion-a.png")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Comparación A: detección contra segmentación (T3.5).")
    sub = parser.add_subparsers(dest="command", required=True)
    m = sub.add_parser("measure", help="evalúa los dos modelos sobre el mismo valid y test")
    m.add_argument("--baseline", type=Path, required=True, help="pesos de yolo11s (release weights-t2.2)")
    m.add_argument("--seg", type=Path, required=True, help="pesos de yolo11s-seg (release weights-t3.4)")
    m.add_argument("--data", type=Path, default=DEFAULT_DATA)
    m.add_argument("--imgsz", type=int, default=416)
    m.set_defaults(func=cmd_measure)
    r = sub.add_parser("report", help="arma la tabla y la figura desde results/E3/")
    r.set_defaults(func=cmd_report)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
