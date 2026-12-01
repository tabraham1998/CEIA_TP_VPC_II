#!/usr/bin/env python3
"""Entrena y evalúa un modelo YOLO con un solo comando a partir de un YAML de `configs/` (T2.1).

Uso (desde la raíz del repo, después de `python src/build_yolo_split.py`):

    python src/train.py --config configs/smoke-yolo11n.yaml
    python src/train.py --config configs/smoke-yolo11n.yaml --run-id smoke-yolo11n-b   # otra corrida, mismo YAML
    python src/train.py --config configs/x.yaml --data /content/garbage-resplit/data.yaml  # por ejemplo, en Colab

Corridas largas en varias sesiones (Colab se corta): guardá la salida fuera de la sesión y retomá con el mismo comando.

    python src/train.py --config configs/x.yaml --run-id mi-corrida --project-dir /content/drive/MyDrive/vpc2/runs --resume

Con `--resume`, si en `<project-dir>/<épica>/<run-id>/weights/last.pt` hay un entrenamiento a medias, sigue desde la
última época completa (con el optimizador y el scheduler como estaban); si no hay nada, arranca de cero. Al final
queda un solo JSON por corrida, con las sesiones usadas en `sessions`. Mientras entrena, imprime una línea por
época (`--log-every N` para espaciarlas) con el avance, el mAP50 y cuánto falta. Una corrida retomada puede no dar
exactamente los mismos números que una corrida sin cortes: aclaralo en la bitácora.

Entrena sobre el split del proyecto (`data/splits.json`) con la semilla 42 y operaciones deterministas, evalúa
el mejor checkpoint en valid y en test y registra la corrida con `log_run` en `results/<épica>/<run_id>.json`.
Las métricas principales del JSON son las de valid; las de test quedan en `metrics.test`.
Si el entrenamiento falla, la corrida se registra igual con `status: failed`.

Las salidas de Ultralytics (pesos, curvas) quedan en `runs/<épica>/<run_id>/`, fuera de git.
Códigos de salida: 0 todo bien, 1 configuración inválida, 2 falló el entrenamiento o la evaluación,
130 interrumpido a mano (no se registra como fallida: se retoma con --resume).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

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


def train_args(
    config: Mapping[str, Any], data: Path, run_id: str, device: str | None = None, project_dir: Path | None = None
) -> dict[str, Any]:
    """Argumentos para `YOLO.train`: los del YAML más los que fija el pipeline. `train.device` del YAML tiene prioridad.

    `project_dir` reemplaza a `runs/` como carpeta de salida (por ejemplo, una carpeta de Drive en Colab).
    """
    return {
        "device": device or default_device(),
        **config["train"],
        "data": str(data),
        "seed": SEED,
        "deterministic": True,
        "project": str(((project_dir or REPO_ROOT / RUNS_DIR) / config["epic"]).resolve()),
        "name": run_id,
        "exist_ok": False,
    }


# --- Corridas en varias sesiones y avance legible ---------------------------------------------------------------

SESSIONS_FILE = "sessions.json"


def say(message: str) -> None:
    """Mensaje de avance del pipeline: sale enseguida aunque la salida esté redirigida (Colab, nohup)."""
    print(f"[train] {message}", flush=True)


def fmt_duration(seconds: float) -> str:
    """`3720` -> `1 h 02 min`; `95` -> `1 min 35 s`; `40` -> `40 s`."""
    seconds = max(0, int(round(seconds)))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours} h {minutes:02d} min"
    if minutes:
        return f"{minutes} min {secs:02d} s"
    return f"{secs} s"


def completed_epochs(run_dir: Path) -> int:
    """Épocas completas de una corrida: filas de datos de `results.csv`. 0 si no existe."""
    csv_path = run_dir / "results.csv"
    if not csv_path.is_file():
        return 0
    with open(csv_path, newline="", encoding="utf-8") as fh:
        return max(0, sum(1 for _ in csv.reader(fh)) - 1)  # menos el encabezado


def find_resume_point(run_dir: Path) -> tuple[Path, int] | None:
    """`(last.pt, épocas completas)` si en `run_dir` hay un entrenamiento que se puede retomar; si no, None."""
    last = run_dir / "weights" / "last.pt"
    if not last.is_file():
        return None
    return last, completed_epochs(run_dir)


def resume_message(done: int, total: int, run_id: str) -> str:
    if done >= total:
        return f"La corrida {run_id} ya completó sus {total} épocas: no hay nada que retomar, sigo con la evaluación."
    return (
        f"Retomando {run_id} desde la época {done + 1} de {total}: ya hay {done} completas "
        f"({done / total:.0%}), faltan {total - done}."
    )


def format_progress(
    epoch: int, total: int, first_epoch: int, session_seconds: float, last_epoch_seconds: float,
    map50: float | None, now: datetime,
) -> str:
    """Línea de avance al terminar la época `epoch` (1 a `total`).

    `first_epoch` es la primera época de esta sesión (1 si la corrida es nueva, 15 si se retomó tras 14);
    `session_seconds` es lo que lleva entrenando esta sesión. El tiempo restante se estima con el promedio por época
    de esta sesión, y sirve solo de orientación: la primera época suele ser más lenta.
    """
    done_in_session = epoch - first_epoch + 1
    average = session_seconds / done_in_session
    left = total - epoch
    metric = f" · mAP50 valid {map50:.3f}" if map50 is not None else ""
    parts = [
        f"Época {epoch}/{total} ({epoch / total:.0%}){metric}",
        f"esta época {fmt_duration(last_epoch_seconds)} (promedio {fmt_duration(average)})",
    ]
    if left:
        eta = now + timedelta(seconds=left * average)
        plural = "época" if left == 1 else "épocas"
        parts.append(f"falta{'n' if left > 1 else ''} {left} {plural} ≈ {fmt_duration(left * average)} (terminaría hacia las {eta:%H:%M})")
    else:
        parts.append("era la última época, sigo con la evaluación final")
    parts.append(f"esta sesión: {fmt_duration(session_seconds)}")
    return " · ".join(parts)


class ProgressLogger:
    """Callback `on_fit_epoch_end` de Ultralytics: imprime el avance cada `every` épocas y siempre en la última."""

    def __init__(self, every: int = 1, first_epoch: int = 1, clock: Callable[[], float] = time.monotonic):
        self.every = max(1, every)
        self.first_epoch = first_epoch
        self.clock = clock
        self.started = clock()
        self.last_tick = self.started

    def __call__(self, trainer: Any) -> None:
        now = self.clock()
        epoch, total = int(trainer.epoch) + 1, int(trainer.epochs)
        if epoch > total:  # Ultralytics vuelve a llamar al callback en la validación final: no es una época nueva
            return
        last_epoch_seconds, self.last_tick = now - self.last_tick, now
        if epoch % self.every and epoch != total:
            return
        map50 = (getattr(trainer, "metrics", None) or {}).get("metrics/mAP50(B)")
        say(format_progress(epoch, total, self.first_epoch, now - self.started, last_epoch_seconds,
                            None if map50 is None else float(map50), datetime.now()))


def record_session(run_dir: Path, started_at_epoch: int) -> list[dict[str, Any]]:
    """Agrega esta sesión a `sessions.json` (junto a los pesos) y devuelve la lista completa."""
    path = run_dir / SESSIONS_FILE
    sessions = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []
    sessions.append({"started_at_epoch": started_at_epoch, "at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    run_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sessions, indent=2), encoding="utf-8")
    return sessions


def _scores(part: Any, results: Any, names: Mapping[int, str]) -> dict[str, Any]:
    """mAP50, mAP50-95, precisión, recall y mAP por clase de una parte de las métricas (`results.box` o `.seg`)."""
    per_class = {name: {"map50": 0.0, "map50_95": 0.0} for name in CLASSES}
    for i, cls in enumerate(results.ap_class_index):
        name = names[int(cls)]
        if name not in per_class:
            raise ValueError(f"clase desconocida en el modelo: {name!r} (esperadas: {CLASSES})")
        per_class[name] = {"map50": float(part.ap50[i]), "map50_95": float(part.ap[i])}
    return {
        "map50": float(part.map50),
        "map50_95": float(part.map),
        "precision": float(part.mp),
        "recall": float(part.mr),
        "per_class": per_class,
    }


def metrics_from_results(results: Any, names: Mapping[int, str]) -> dict[str, Any]:
    """Convierte las métricas de `YOLO.val` (DetMetrics o SegmentMetrics) al formato de `log_run`.

    Las métricas de primer nivel son las de cajas. Si el modelo es de segmentación, las de máscara quedan en
    `metrics["mask"]` con la misma estructura. Una clase sin instancias en el conjunto evaluado queda con 0.
    """
    metrics = _scores(results.box, results, names)
    seg = getattr(results, "seg", None)
    if seg is not None and len(getattr(seg, "ap50", [])):
        metrics["mask"] = _scores(seg, results, names)
    return metrics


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


def run(
    config: Mapping[str, Any], data: Path, run_id: str, config_path: str,
    project_dir: Path | None = None, resume: bool = False, log_every: int = 1, overwrite: bool = False,
) -> Path:
    from ultralytics import YOLO

    args = train_args(config, data, run_id, project_dir=project_dir)
    run_dir = Path(args["project"]) / run_id
    total = int(config["train"]["epochs"])
    point = find_resume_point(run_dir) if resume else None
    done = point[1] if point else 0
    model_info = {"name": Path(config["model"]).stem, "task": config["task"], "weights_url": config["weights_url"]}
    common = {"epic": config["epic"], "kind": "train", "run_id": run_id, "model": model_info, "config": config_path}

    if resume and not point:
        say(f"No hay un entrenamiento previo de {run_id} en {run_dir}: arranco de cero.")
    elif not resume:
        say(f"Corrida nueva {run_id}: {total} épocas, salida en {run_dir}.")
    try:
        if point and done >= total:
            say(resume_message(done, total, run_id))
            best, imgsz, device = run_dir / "weights" / "best.pt", int(config["train"].get("imgsz", 640)), args["device"]
        else:
            if point:
                say(resume_message(done, total, run_id))
                say(f"Los pesos, el optimizador y el scheduler se cargan de {point[0]}.")
                model = YOLO(str(point[0]))
                # Al retomar, Ultralytics usa los argumentos del checkpoint; solo acepta cambiar estos.
                keep = {k: v for k, v in config["train"].items() if k in {"batch", "workers", "plots", "imgsz"}}
                train_kwargs = {**keep, "resume": True, "data": str(data), "device": args["device"], "save_dir": str(run_dir)}
            else:
                model = YOLO(config["model"], task=config["task"])
                train_kwargs = args
            model.add_callback("on_train_start", lambda trainer: record_session(Path(trainer.save_dir), done))
            model.add_callback("on_fit_epoch_end", ProgressLogger(log_every, first_epoch=done + 1))
            model.train(**train_kwargs)
            trainer = model.trainer
            best, imgsz, device = Path(trainer.best), int(trainer.args.imgsz), trainer.args.device
        say("Entrenamiento terminado: evalúo el mejor checkpoint en valid y en test.")
        valid = evaluate(best, data, "val", imgsz, device)
        test = evaluate(best, data, "test", imgsz, device)
    except KeyboardInterrupt:
        say(
            f"Interrumpido a mano con {completed_epochs(run_dir)} de {total} épocas completas. No se registra como fallida: "
            "retomá con el mismo comando y --resume."
        )
        raise
    except Exception as exc:  # se registra la corrida fallida y se propaga el error
        log_run(**common, status="failed", hyperparams=args, overwrite=overwrite,
                notes=f"{config['notes']} Falló: {exc!r}".strip())
        say(f"Falló: {exc!r}. Si hay last.pt, se puede retomar con --resume.")
        raise

    sessions = json.loads((run_dir / SESSIONS_FILE).read_text(encoding="utf-8")) if (run_dir / SESSIONS_FILE).is_file() else []
    hyperparams = {**config["train"], "seed": SEED, "deterministic": True, "imgsz": imgsz, "device": str(device)}
    metrics = {**valid, "evaluated_on": "valid", "test": test}
    extra = {
        "best_weights": str(best.relative_to(REPO_ROOT) if best.is_relative_to(REPO_ROOT) else best),
        "data": str(data),
        "sessions": sessions,
        "curves": read_curves(run_dir / "results.csv"),
    }
    if len(sessions) > 1:
        extra["resumed"] = True  # la corrida se retomó al menos una vez desde last.pt
    path = log_run(**common, hyperparams=hyperparams, metrics=metrics, notes=config["notes"], extra=extra, overwrite=overwrite)
    say(f"Registrada en {path.name}: {len(sessions)} sesión(es), mAP50 valid {valid['map50']:.3f}, test {test['map50']:.3f}.")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Entrena y evalúa un modelo YOLO a partir de un YAML de configs/.")
    parser.add_argument("--config", type=Path, required=True, help="YAML del experimento")
    parser.add_argument("--run-id", help="identificador de la corrida (por defecto, el run_id del YAML o su nombre)")
    parser.add_argument("--data", type=Path, help="data.yaml del split (por defecto, el del YAML o el split del proyecto)")
    parser.add_argument("--project-dir", type=Path, help="carpeta de salida en lugar de runs/ (por ejemplo, una de Drive)")
    parser.add_argument("--resume", action="store_true", help="retomar la corrida desde su último checkpoint, si existe")
    parser.add_argument("--log-every", type=int, default=1, metavar="N", help="imprimir el avance cada N épocas (por defecto 1)")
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
    if args.log_every < 1:
        print("--log-every tiene que ser 1 o más", file=sys.stderr)
        return 1
    data = (args.data or Path(config["data"])).resolve()
    if not data.is_file():
        hint = "src/build_yolo_seg_dataset.py" if "seg" in data.parent.name else "src/build_yolo_split.py"
        print(f"No existe {data}. Armalo con `python {hint}`.", file=sys.stderr)
        return 1

    overwrite = False
    target = REPO_ROOT / "results" / config["epic"] / f"{run_id}.json"
    if target.exists():
        failed = args.resume and json.loads(target.read_text(encoding="utf-8")).get("status") == "failed"
        if not failed:
            print(f"{target} ya existe: usá otro --run-id.", file=sys.stderr)
            return 1
        overwrite = True  # un registro fallido previo se reemplaza al retomar
    run_dir = ((args.project_dir or REPO_ROOT / RUNS_DIR) / config["epic"] / run_id).resolve()
    if run_dir.exists() and not args.resume:
        print(f"Ya existe {run_dir}: usá --resume para retomarla o elegí otro --run-id.", file=sys.stderr)
        return 1

    try:
        path = run(config, data, run_id, args.config.as_posix(), args.project_dir, args.resume, args.log_every, overwrite)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"La corrida falló y quedó registrada con status failed: {exc!r}", file=sys.stderr)
        return 2
    print(f"Corrida registrada en {path.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
