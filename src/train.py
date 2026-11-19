#!/usr/bin/env python3
"""Entrena y evalúa un modelo YOLO con un solo comando a partir de un YAML de `configs/` (T2.1).

Uso (desde la raíz del repo, después de `python src/build_yolo_split.py`):

    python src/train.py --config configs/smoke-yolo11n.yaml
    python src/train.py --config configs/smoke-yolo11n.yaml --run-id smoke-yolo11n-b   # otra corrida, mismo YAML
    python src/train.py --config configs/x.yaml --data /content/garbage-resplit/data.yaml  # por ejemplo, en Colab

Entrena sobre el split del proyecto (`data/splits.json`) con la semilla 42 y operaciones deterministas, evalúa
el mejor checkpoint en valid y en test y registra la corrida con `log_run` en `results/<épica>/<run_id>.json`.
Las métricas principales del JSON son las de valid; las de test quedan en `metrics.test`.
Si el entrenamiento falla, la corrida se registra igual con `status: failed`.

Las salidas de Ultralytics (pesos, curvas) quedan en `runs/<épica>/<run_id>/`, fuera de git.
Códigos de salida: 0 todo bien, 1 configuración inválida, 2 falló el entrenamiento o la evaluación.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any, Mapping

import yaml

from utils.log_run import CLASSES, EPICS, REPO_ROOT, RUN_ID_RE, SEED, TASKS, log_run

DEFAULT_DATA = Path("data/processed/garbage-resplit/data.yaml")
RUNS_DIR = Path("runs")

# Claves que fija el pipeline: no se pueden pisar desde el YAML para no romper la reproducibilidad.
RESERVED_TRAIN_KEYS = {"seed", "deterministic", "data", "project", "name", "exist_ok"}
CONFIG_KEYS = {"epic", "run_id", "model", "task", "data", "weights_url", "notes", "train"}


class ConfigError(ValueError):
    pass


def load_config(path: Path) -> dict[str, Any]:
    """Lee y valida el YAML de un experimento. Devuelve la configuración con los valores por defecto completos."""
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: el YAML tiene que ser un diccionario")

    problems: list[str] = []
    unknown = set(raw) - CONFIG_KEYS
    if unknown:
        problems.append(f"claves desconocidas: {sorted(unknown)} (válidas: {sorted(CONFIG_KEYS)})")
    if raw.get("epic") not in EPICS:
        problems.append(f"epic tiene que ser uno de {EPICS}")
    if not isinstance(raw.get("model"), str) or not raw["model"]:
        problems.append("model es obligatorio (por ejemplo, yolo11n.pt)")
    task = raw.get("task", "detect")
    if task not in TASKS:
        problems.append(f"task tiene que ser uno de {TASKS}")
    train = raw.get("train", {})
    if not isinstance(train, dict) or not train.get("epochs"):
        problems.append("train.epochs es obligatorio")
    elif RESERVED_TRAIN_KEYS & set(train):
        problems.append(f"train no puede definir {sorted(RESERVED_TRAIN_KEYS & set(train))}: los fija el pipeline")
    run_id = raw.get("run_id", path.stem)
    if not RUN_ID_RE.match(str(run_id)):
        problems.append(f"run_id inválido: {run_id!r}")
    if problems:
        raise ConfigError(f"{path}: " + "; ".join(problems))

    return {
        "epic": raw["epic"],
        "run_id": str(run_id),
        "model": raw["model"],
        "task": task,
        "data": raw.get("data", str(DEFAULT_DATA)),
        "weights_url": raw.get("weights_url"),
        "notes": raw.get("notes", ""),
        "train": dict(train),
    }


def default_device() -> str:
    """CUDA si hay GPU (Colab), si no MPS (Mac con Apple Silicon), si no CPU. Ultralytics no elige MPS solo."""
    import torch

    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def train_args(config: Mapping[str, Any], data: Path, run_id: str, device: str | None = None) -> dict[str, Any]:
    """Argumentos para `YOLO.train`: los del YAML más los que fija el pipeline. `train.device` del YAML tiene prioridad."""
    return {
        "device": device or default_device(),
        **config["train"],
        "data": str(data),
        "seed": SEED,
        "deterministic": True,
        "project": str((REPO_ROOT / RUNS_DIR / config["epic"]).resolve()),
        "name": run_id,
        "exist_ok": False,
    }


def metrics_from_results(results: Any, names: Mapping[int, str]) -> dict[str, Any]:
    """Convierte las métricas de `YOLO.val` (DetMetrics o SegmentMetrics) al formato de `log_run`.

    Usa las métricas de cajas. Una clase sin instancias en el conjunto evaluado queda con 0.
    """
    box = results.box
    per_class = {name: {"map50": 0.0, "map50_95": 0.0} for name in CLASSES}
    for i, cls in enumerate(results.ap_class_index):
        name = names[int(cls)]
        if name not in per_class:
            raise ValueError(f"clase desconocida en el modelo: {name!r} (esperadas: {CLASSES})")
        per_class[name] = {"map50": float(box.ap50[i]), "map50_95": float(box.ap[i])}
    return {
        "map50": float(box.map50),
        "map50_95": float(box.map),
        "precision": float(box.mp),
        "recall": float(box.mr),
        "per_class": per_class,
    }


def read_curves(results_csv: Path) -> dict[str, list[float]]:
    """Curvas de entrenamiento por época desde el `results.csv` de Ultralytics: columna -> lista de valores."""
    if not results_csv.is_file():
        return {}
    with open(results_csv, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    curves: dict[str, list[float]] = {}
    for row in rows:
        for key, value in row.items():
            key = key.strip()
            if key and value not in (None, ""):
                curves.setdefault(key, []).append(float(value))
    return curves


def evaluate(weights: Path, data: Path, split: str, imgsz: int, device: Any) -> dict[str, Any]:
    from ultralytics import YOLO

    model = YOLO(str(weights))
    results = model.val(data=str(data), split=split, imgsz=imgsz, batch=16, device=device, plots=False, verbose=False)
    metrics = metrics_from_results(results, model.names)
    metrics["speed_ms"] = {k: float(v) for k, v in results.speed.items()}
    return metrics


def last_checkpoint(epic: str, run_id: str) -> Path:
    """Checkpoint de la última época de una corrida, desde el que se reanuda con --resume."""
    return REPO_ROOT / RUNS_DIR / epic / run_id / "weights" / "last.pt"


def run(config: Mapping[str, Any], data: Path, run_id: str, config_path: str, resume: bool = False) -> Path:
    from ultralytics import YOLO

    args = train_args(config, data, run_id)
    model_info = {"name": Path(config["model"]).stem, "task": config["task"], "weights_url": config["weights_url"]}
    common = {"epic": config["epic"], "kind": "train", "run_id": run_id, "model": model_info, "config": config_path}
    try:
        if resume:  # Ultralytics retoma con los argumentos guardados en el checkpoint (semilla, épocas, resolución)
            model = YOLO(str(last_checkpoint(config["epic"], run_id)))
            model.train(resume=True)
        else:
            model = YOLO(config["model"], task=config["task"])
            model.train(**args)
        trainer = model.trainer
        best = Path(trainer.best)
        imgsz = int(trainer.args.imgsz)
        device = trainer.args.device
        valid = evaluate(best, data, "val", imgsz, device)
        test = evaluate(best, data, "test", imgsz, device)
    except Exception as exc:  # se registra la corrida fallida y se propaga el error
        log_run(**common, status="failed", hyperparams=args, notes=f"{config['notes']} Falló: {exc!r}".strip())
        raise

    hyperparams = {**config["train"], "seed": SEED, "deterministic": True, "imgsz": imgsz, "device": str(device)}
    metrics = {**valid, "evaluated_on": "valid", "test": test}
    extra = {
        "best_weights": str(best.relative_to(REPO_ROOT) if best.is_relative_to(REPO_ROOT) else best),
        "data": str(data),
        "curves": read_curves(Path(trainer.save_dir) / "results.csv"),
    }
    if resume:
        extra["resumed"] = True  # la corrida se interrumpió y se reanudó desde last.pt
    return log_run(**common, hyperparams=hyperparams, metrics=metrics, notes=config["notes"], extra=extra)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Entrena y evalúa un modelo YOLO a partir de un YAML de configs/.")
    parser.add_argument("--config", type=Path, required=True, help="YAML del experimento")
    parser.add_argument("--run-id", help="identificador de la corrida (por defecto, el run_id del YAML o su nombre)")
    parser.add_argument("--data", type=Path, help="data.yaml del split (por defecto, el del YAML o el split del proyecto)")
    parser.add_argument("--resume", action="store_true", help="reanudar una corrida interrumpida desde su last.pt")
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config)
    except (ConfigError, OSError) as exc:
        print(f"Configuración inválida: {exc}", file=sys.stderr)
        return 1
    run_id = args.run_id or config["run_id"]
    if not RUN_ID_RE.match(run_id):
        print(f"run_id inválido: {run_id!r}", file=sys.stderr)
        return 1
    data = (args.data or Path(config["data"])).resolve()
    if not data.is_file():
        print(f"No existe {data}. Armá el split con `python src/build_yolo_split.py`.", file=sys.stderr)
        return 1
    target = REPO_ROOT / "results" / config["epic"] / f"{run_id}.json"
    if target.exists():
        print(f"{target} ya existe: usá otro --run-id.", file=sys.stderr)
        return 1

    if args.resume and not last_checkpoint(config["epic"], run_id).is_file():
        print(f"No hay checkpoint para reanudar en {last_checkpoint(config['epic'], run_id)}.", file=sys.stderr)
        return 1

    try:
        path = run(config, data, run_id, args.config.as_posix(), resume=args.resume)
    except Exception as exc:
        print(f"La corrida falló y quedó registrada con status failed: {exc!r}", file=sys.stderr)
        return 2
    print(f"Corrida registrada en {path.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
