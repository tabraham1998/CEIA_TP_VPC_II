#!/usr/bin/env python3
"""Registro de corridas: el único punto de escritura de `results/`.

Cada corrida de entrenamiento, evaluación, benchmark o análisis se guarda como
`results/<épica>/<run_id>.json`, y el resumen de cierre de cada épica como
`results/snapshots/epica-NN.json`. El esquema está documentado en `results/README.md`.

Uso desde código (con `src/` en el path, como pasa al correr `python src/<script>.py`):

    from utils.log_run import log_run

    log_run(
        epic="E2", kind="train", run_id="baseline-yolo11n",
        model={"name": "yolo11n", "task": "detect", "weights_url": "https://..."},
        hyperparams={"epochs": 100, "imgsz": 416, "batch": 16},
        metrics={"map50": 0.71, "map50_95": 0.52, "per_class": {...}},
        config="configs/baseline-yolo11n.yaml",
    )

Validar los JSON ya escritos (lo usa el CI):

    python src/utils/log_run.py --validate results/

Solo usa la biblioteca estándar: validar no requiere torch ni el dataset.
Códigos de salida de --validate: 0 todo válido, 1 algún archivo no cumple el esquema.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

SCHEMA_VERSION = 1
SEED = 42  # AGENTS.md, regla 5: semilla fija en todo lo que tenga aleatoriedad.

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "results"
SPLITS_PATH = REPO_ROOT / "data" / "splits.json"

CLASSES = ("BIODEGRADABLE", "CARDBOARD", "GLASS", "METAL", "PAPER", "PLASTIC")
EPICS = ("E1", "E2", "E3", "E4", "E5")
KINDS = ("train", "eval", "benchmark", "analysis")
STATUSES = ("ok", "failed", "discarded")
TASKS = ("detect", "segment")

RUN_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,99}$")


class RunSchemaError(ValueError):
    """El registro no cumple el esquema. El mensaje lista todos los problemas, no solo el primero."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("El registro no cumple el esquema de results/README.md:\n" + "\n".join(f"  - {p}" for p in problems))


# --------------------------------------------------------------------------- contexto automático


def git_info(repo: Path = REPO_ROOT) -> dict[str, Any]:
    """Commit actual y si hay cambios sin commitear. Sin git disponible, commit = "unknown"."""

    def run(*args: str) -> str | None:
        try:
            out = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True, timeout=10)
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout.strip()

    commit = run("rev-parse", "HEAD")
    status = run("status", "--porcelain")
    return {"commit": commit or "unknown", "dirty": bool(status) if status is not None else None}


def split_hash(path: Path = SPLITS_PATH) -> str | None:
    """sha256 del manifiesto del split. Identifica con qué partición se midió. None si todavía no existe."""
    if not path.is_file():
        return None
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def hardware_info() -> dict[str, Any]:
    """Describe la máquina. torch es opcional: si no está instalado, el dispositivo queda como "unknown"."""
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "python": platform.python_version(),
        "device": "unknown",
        "torch": None,
    }
    try:
        import torch  # import tardío: validar no debe requerir torch
    except ImportError:
        return info
    info["torch"] = torch.__version__
    if torch.cuda.is_available():
        info["device"] = f"cuda:{torch.cuda.get_device_name(0)}"
    elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        info["device"] = "mps"
    else:
        info["device"] = "cpu"
    return info


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


# --------------------------------------------------------------------------- validación


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_score(problems: list[str], where: str, value: Any) -> None:
    if not _is_number(value) or not 0.0 <= value <= 1.0:
        problems.append(f"{where} tiene que ser un número entre 0 y 1 (es {value!r})")


def _check_positive(problems: list[str], where: str, value: Any) -> None:
    if not _is_number(value) or value <= 0:
        problems.append(f"{where} tiene que ser un número mayor que 0 (es {value!r})")


def _validate_common(record: Mapping[str, Any], problems: list[str]) -> None:
    if record.get("schema_version") != SCHEMA_VERSION:
        problems.append(f"schema_version tiene que ser {SCHEMA_VERSION} (es {record.get('schema_version')!r})")
    if record.get("epic") not in EPICS:
        problems.append(f"epic tiene que ser uno de {list(EPICS)} (es {record.get('epic')!r})")
    created = record.get("created_at")
    try:
        datetime.fromisoformat(str(created).replace("Z", "+00:00"))
    except ValueError:
        problems.append(f"created_at tiene que ser una fecha ISO 8601 (es {created!r})")
    if not isinstance(record.get("notes", ""), str):
        problems.append("notes tiene que ser texto")


def validate_run(record: Mapping[str, Any]) -> list[str]:
    """Devuelve la lista de problemas del registro de una corrida. Lista vacía = cumple el esquema."""
    problems: list[str] = []
    if not isinstance(record, Mapping):
        return ["el registro tiene que ser un objeto JSON"]
    _validate_common(record, problems)

    kind, status = record.get("kind"), record.get("status")
    if kind not in KINDS:
        problems.append(f"kind tiene que ser uno de {list(KINDS)} (es {kind!r})")
    if status not in STATUSES:
        problems.append(f"status tiene que ser uno de {list(STATUSES)} (es {status!r})")
    if not RUN_ID_RE.match(str(record.get("run_id", ""))):
        problems.append(f"run_id tiene que ser minúsculas, números, '.', '_' o '-' (es {record.get('run_id')!r})")
    if record.get("seed") != SEED:
        problems.append(f"seed tiene que ser {SEED} (AGENTS.md, regla 5); es {record.get('seed')!r}")

    git = record.get("git")
    if not isinstance(git, Mapping) or not isinstance(git.get("commit"), str) or not git.get("commit"):
        problems.append("falta git.commit")

    hw = record.get("hardware")
    if not isinstance(hw, Mapping) or not hw.get("device") or not hw.get("platform"):
        problems.append("faltan hardware.device o hardware.platform")

    config = record.get("config")
    if config is not None and not isinstance(config, str):
        problems.append("config tiene que ser la ruta al YAML de configs/ o null")

    sh = record.get("split_hash")
    if sh is not None and not (isinstance(sh, str) and sh.startswith("sha256:")):
        problems.append(f"split_hash tiene que ser 'sha256:…' o null (es {sh!r})")
    if kind in ("train", "eval") and sh is None:
        problems.append(f"una corrida '{kind}' necesita split_hash: falta data/splits.json (T1.3)")

    # Modelo: obligatorio salvo en los análisis (por ejemplo, el EDA).
    model = record.get("model")
    if kind in ("train", "eval", "benchmark"):
        if not isinstance(model, Mapping):
            problems.append(f"una corrida '{kind}' necesita model")
        else:
            if not isinstance(model.get("name"), str) or not model.get("name"):
                problems.append("falta model.name")
            if model.get("task") not in TASKS:
                problems.append(f"model.task tiene que ser uno de {list(TASKS)} (es {model.get('task')!r})")
            if "weights_url" not in model:
                problems.append("falta model.weights_url (enlace a los pesos fuera de git, o null si no se guardaron)")
    elif model is not None and not isinstance(model, Mapping):
        problems.append("model tiene que ser un objeto o null")

    hyper = record.get("hyperparams")
    if kind == "train" and (not isinstance(hyper, Mapping) or not hyper):
        problems.append("una corrida 'train' necesita hyperparams")
    elif hyper is not None and not isinstance(hyper, Mapping):
        problems.append("hyperparams tiene que ser un objeto")

    metrics = record.get("metrics")
    if not isinstance(metrics, Mapping):
        problems.append("metrics tiene que ser un objeto (puede estar vacío si la corrida falló)")
        return problems
    _validate_metrics(metrics, kind, status, problems)
    return problems


def _validate_metrics(metrics: Mapping[str, Any], kind: Any, status: Any, problems: list[str]) -> None:
    # Una corrida que falló o se descartó se registra igual (AGENTS.md, sección 6), sin exigir métricas.
    required_ok = status == "ok"

    if kind in ("train", "eval"):
        for key in ("map50", "map50_95"):
            if key in metrics:
                _check_score(problems, f"metrics.{key}", metrics[key])
            elif required_ok:
                problems.append(f"falta metrics.{key}")
        per_class = metrics.get("per_class")
        if per_class is None:
            if required_ok:
                problems.append("falta metrics.per_class")
        elif not isinstance(per_class, Mapping):
            problems.append("metrics.per_class tiene que ser un objeto {clase: {map50, map50_95}}")
        else:
            missing = [c for c in CLASSES if c not in per_class]
            extra = [c for c in per_class if c not in CLASSES]
            if missing:
                problems.append(f"metrics.per_class: faltan las clases {missing}")
            if extra:
                problems.append(f"metrics.per_class: clases desconocidas {extra}")
            for cls, values in per_class.items():
                if cls not in CLASSES:
                    continue
                if not isinstance(values, Mapping):
                    problems.append(f"metrics.per_class.{cls} tiene que ser un objeto")
                    continue
                for key in ("map50", "map50_95"):
                    if key not in values:
                        problems.append(f"falta metrics.per_class.{cls}.{key}")
                    else:
                        _check_score(problems, f"metrics.per_class.{cls}.{key}", values[key])

    for key in ("latency_ms", "fps"):
        if key in metrics:
            _check_positive(problems, f"metrics.{key}", metrics[key])
        elif kind == "benchmark" and required_ok:
            problems.append(f"una corrida 'benchmark' necesita metrics.{key}")


def validate_snapshot(record: Mapping[str, Any]) -> list[str]:
    """Problemas del snapshot de cierre de una épica. Lista vacía = cumple el esquema."""
    problems: list[str] = []
    if not isinstance(record, Mapping):
        return ["el snapshot tiene que ser un objeto JSON"]
    _validate_common(record, problems)
    if record.get("kind") != "snapshot":
        problems.append(f"kind tiene que ser 'snapshot' (es {record.get('kind')!r})")
    runs = record.get("runs")
    if not isinstance(runs, list) or not all(isinstance(r, str) and r for r in runs):
        problems.append("runs tiene que ser la lista de rutas a los JSON de corridas que resume")
    if not isinstance(record.get("metrics"), Mapping):
        problems.append("metrics tiene que ser un objeto con las métricas que resumen la épica")
    return problems


def validate_file(path: Path) -> list[str]:
    """Valida un JSON de results/. Decide el esquema por su ubicación: snapshots/ o <épica>/."""
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"no se puede leer como JSON: {exc}"]

    if path.parent.name == "snapshots":
        problems = validate_snapshot(record)
        expected = f"epica-{str(record.get('epic', ''))[1:].zfill(2)}.json"
        if path.name != expected:
            problems.append(f"el snapshot de {record.get('epic')!r} tiene que llamarse {expected}")
        return problems

    problems = validate_run(record)
    if isinstance(record, Mapping):
        if path.parent.name != record.get("epic"):
            problems.append(f"está en results/{path.parent.name}/ pero epic es {record.get('epic')!r}")
        if path.stem != record.get("run_id"):
            problems.append(f"el archivo se llama {path.name} pero run_id es {record.get('run_id')!r}")
    return problems


# --------------------------------------------------------------------------- escritura


def _write(record: dict[str, Any], target: Path, overwrite: bool) -> Path:
    if target.exists() and not overwrite:
        raise FileExistsError(f"{target} ya existe: cada corrida tiene un run_id único (o pasá overwrite=True)")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return target


def log_run(
    epic: str,
    kind: str,
    *,
    run_id: str | None = None,
    status: str = "ok",
    model: Mapping[str, Any] | None = None,
    hyperparams: Mapping[str, Any] | None = None,
    metrics: Mapping[str, Any] | None = None,
    config: str | None = None,
    notes: str = "",
    seed: int = SEED,
    hardware: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
    results_dir: Path = RESULTS_DIR,
    splits_path: Path = SPLITS_PATH,
    overwrite: bool = False,
) -> Path:
    """Arma el registro de una corrida, lo valida y lo escribe en results/<epic>/<run_id>.json.

    Completa solos el commit, el hash del split, el hardware y la fecha. `hardware` permite pisar
    campos detectados (por ejemplo, el nombre de la GPU de Colab). `extra` guarda datos libres
    que no entran en las métricas (por ejemplo, las curvas de entrenamiento).

    Lanza RunSchemaError con todos los problemas si el registro no cumple el esquema; en ese caso no escribe nada.
    Devuelve la ruta del JSON escrito.
    """
    created_at = _utc_now()
    if run_id is None:
        base = (model or {}).get("name") or kind
        run_id = re.sub(r"[^a-z0-9._-]+", "-", f"{base}-{created_at[:19].replace(':', '')}".lower())

    record: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "epic": epic,
        "kind": kind,
        "status": status,
        "created_at": created_at,
        "notes": notes,
        "git": git_info(),
        "seed": seed,
        "split_hash": split_hash(splits_path),
        "config": config,
        "model": dict(model) if model is not None else None,
        "hyperparams": dict(hyperparams) if hyperparams is not None else None,
        "metrics": dict(metrics or {}),
        "hardware": {**hardware_info(), **(hardware or {})},
    }
    if extra:
        record["extra"] = dict(extra)

    problems = validate_run(record)
    if problems:
        raise RunSchemaError(problems)
    return _write(record, Path(results_dir) / epic / f"{run_id}.json", overwrite)


def log_snapshot(
    epic: str,
    *,
    runs: list[str],
    metrics: Mapping[str, Any],
    notes: str = "",
    results_dir: Path = RESULTS_DIR,
    overwrite: bool = False,
) -> Path:
    """Escribe results/snapshots/epica-NN.json con las métricas que resumen la épica al cerrarla.

    `runs` son las rutas (relativas a la raíz del repo) de los JSON de corridas de los que salen las métricas.
    """
    record = {
        "schema_version": SCHEMA_VERSION,
        "epic": epic,
        "kind": "snapshot",
        "created_at": _utc_now(),
        "notes": notes,
        "git": git_info(),
        "runs": list(runs),
        "metrics": dict(metrics),
    }
    problems = validate_snapshot(record)
    if problems:
        raise RunSchemaError(problems)
    return _write(record, Path(results_dir) / "snapshots" / f"epica-{epic[1:].zfill(2)}.json", overwrite)


# --------------------------------------------------------------------------- CLI


def iter_result_files(paths: list[Path]) -> list[Path]:
    """Los JSON a validar: los archivos dados y, en las carpetas, todos los *.json que tengan adentro."""
    files: list[Path] = []
    for path in paths:
        files.extend(sorted(path.rglob("*.json")) if path.is_dir() else [path])
    return files


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Valida los JSON de results/ contra el esquema de corridas.")
    parser.add_argument("--validate", nargs="+", type=Path, required=True, metavar="RUTA",
                        help="archivos JSON o carpetas (por ejemplo results/)")
    args = parser.parse_args(argv)

    files = iter_result_files(args.validate)
    failed = 0
    for path in files:
        problems = validate_file(path)
        if problems:
            failed += 1
            print(f"✗ {path}", file=sys.stderr)
            for problem in problems:
                print(f"    - {problem}", file=sys.stderr)
    print(f"{len(files) - failed}/{len(files)} archivos cumplen el esquema.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
