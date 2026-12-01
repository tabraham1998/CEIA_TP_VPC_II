"""Tests de src/train.py que no entrenan: configuración, argumentos y conversión de métricas."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import train  # noqa: E402
from utils.log_run import CLASSES, validate_run  # noqa: E402

VALID_YAML = """
epic: E2
model: yolo11n.pt
train:
  epochs: 3
  imgsz: 416
"""


def write(tmp_path: Path, text: str, name: str = "exp-a.yaml") -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_load_config_defaults(tmp_path):
    config = train.load_config(write(tmp_path, VALID_YAML))
    assert config["run_id"] == "exp-a"
    assert config["task"] == "detect"
    assert config["data"] == str(train.DEFAULT_DATA)
    assert config["weights_url"] is None
    assert config["train"] == {"epochs": 3, "imgsz": 416}


def test_repo_training_configs_are_valid():
    # Solo los YAML de entrenamiento (con sección `train`); los de benchmark (T2.5) tienen otro formato.
    paths = sorted((Path(__file__).resolve().parents[1] / "configs").glob("*.yaml"))
    configs = [p for p in paths if "train" in (yaml.safe_load(p.read_text(encoding="utf-8")) or {})]
    assert configs
    for path in configs:
        train.load_config(path)


@pytest.mark.parametrize(
    "text, fragment",
    [
        ("model: yolo11n.pt\ntrain: {epochs: 1}\n", "epic"),
        ("epic: E2\ntrain: {epochs: 1}\n", "model"),
        ("epic: E2\nmodel: yolo11n.pt\n", "train.epochs"),
        ("epic: E2\nmodel: yolo11n.pt\ntask: classify\ntrain: {epochs: 1}\n", "task"),
        ("epic: E2\nmodel: yolo11n.pt\ntrain: {epochs: 1, seed: 7}\n", "seed"),
        ("epic: E2\nmodel: yolo11n.pt\nlr: 0.1\ntrain: {epochs: 1}\n", "desconocidas"),
        ("epic: E2\nmodel: yolo11n.pt\nrun_id: Mal ID\ntrain: {epochs: 1}\n", "run_id"),
    ],
)
def test_load_config_rejects(tmp_path, text, fragment):
    with pytest.raises(train.ConfigError, match=fragment):
        train.load_config(write(tmp_path, text))


def test_train_args_fix_seed_and_output(tmp_path):
    config = train.load_config(write(tmp_path, VALID_YAML))
    args = train.train_args(config, Path("/d/data.yaml"), "exp-b", device="cpu")  # sin torch: el CI no lo instala
    assert args["seed"] == 42 and args["deterministic"] is True
    assert args["data"] == "/d/data.yaml" and args["name"] == "exp-b" and args["exist_ok"] is False
    assert args["project"].endswith("runs/E2")
    assert args["epochs"] == 3 and args["device"] == "cpu"


def fake_results(ap_class_index):
    n = len(ap_class_index)
    box = SimpleNamespace(
        map50=0.6, map=0.4, mp=0.7, mr=0.5,
        ap50=[0.1 * (i + 1) for i in range(n)], ap=[0.05 * (i + 1) for i in range(n)],
    )
    return SimpleNamespace(box=box, ap_class_index=ap_class_index)


NAMES = dict(enumerate(CLASSES))


def test_metrics_from_results_maps_classes():
    metrics = train.metrics_from_results(fake_results([0, 2, 5]), NAMES)
    assert metrics["map50"] == 0.6 and metrics["map50_95"] == 0.4
    assert metrics["per_class"]["BIODEGRADABLE"] == {"map50": 0.1, "map50_95": 0.05}
    assert metrics["per_class"]["GLASS"]["map50"] == pytest.approx(0.2)
    assert metrics["per_class"]["PLASTIC"]["map50"] == pytest.approx(0.3)
    assert metrics["per_class"]["CARDBOARD"] == {"map50": 0.0, "map50_95": 0.0}  # sin instancias
    assert set(metrics["per_class"]) == set(CLASSES)


def test_metrics_from_results_adds_mask_metrics_for_segmentation():
    results = fake_results([0, 2, 5])
    results.seg = SimpleNamespace(map50=0.55, map=0.35, mp=0.65, mr=0.45, ap50=[0.2, 0.3, 0.4], ap=[0.1, 0.15, 0.2])
    metrics = train.metrics_from_results(results, NAMES)
    assert metrics["map50"] == 0.6  # las de primer nivel siguen siendo las de caja
    assert metrics["mask"]["map50"] == 0.55 and metrics["mask"]["map50_95"] == 0.35
    assert metrics["mask"]["per_class"]["GLASS"]["map50"] == pytest.approx(0.3)
    assert metrics["mask"]["per_class"]["CARDBOARD"] == {"map50": 0.0, "map50_95": 0.0}
    record_metrics = {**metrics, "test": metrics}
    assert "mask" in record_metrics["test"]


def test_metrics_from_results_detection_has_no_mask():
    assert "mask" not in train.metrics_from_results(fake_results([0, 2, 5]), NAMES)


def test_metrics_from_results_unknown_class():
    with pytest.raises(ValueError, match="clase desconocida"):
        train.metrics_from_results(fake_results([0]), {0: "PERRO"})


def test_metrics_pass_log_run_schema():
    metrics = train.metrics_from_results(fake_results(list(range(6))), NAMES)
    record = {
        "schema_version": 1, "run_id": "x", "epic": "E2", "kind": "train", "status": "ok", "created_at": "2026-01-01T00:00:00Z",
        "notes": "", "git": {"commit": "abc", "dirty": False}, "seed": 42, "split_hash": "sha256:" + "0" * 64, "config": None,
        "model": {"name": "yolo11n", "task": "detect", "weights_url": None}, "hyperparams": {"epochs": 1},
        "metrics": {**metrics, "test": metrics}, "hardware": {"platform": "test", "device": "cpu"},
    }
    assert validate_run(record) == []


def test_main_rejects_missing_data(tmp_path, capsys):
    cfg = write(tmp_path, VALID_YAML)
    assert train.main(["--config", str(cfg), "--data", str(tmp_path / "nope.yaml")]) == 1
    assert "build_yolo_split" in capsys.readouterr().err


def test_main_rejects_bad_config(tmp_path):
    assert train.main(["--config", str(write(tmp_path, "epic: E9\n"))]) == 1


# --- Corridas en varias sesiones y avance legible ---------------------------------------------------------------

from datetime import datetime  # noqa: E402


@pytest.mark.parametrize(
    "seconds, text",
    [(40, "40 s"), (95, "1 min 35 s"), (3720, "1 h 02 min"), (0, "0 s"), (-5, "0 s")],
)
def test_fmt_duration(seconds, text):
    assert train.fmt_duration(seconds) == text


def write_results_csv(run_dir: Path, epochs: int):
    run_dir.mkdir(parents=True, exist_ok=True)
    rows = ["epoch,metrics/mAP50(B)"] + [f"{i + 1},0.{i}" for i in range(epochs)]
    (run_dir / "results.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")


def test_completed_epochs(tmp_path):
    assert train.completed_epochs(tmp_path / "nada") == 0
    write_results_csv(tmp_path / "r", 0)
    assert train.completed_epochs(tmp_path / "r") == 0
    write_results_csv(tmp_path / "r", 14)
    assert train.completed_epochs(tmp_path / "r") == 14


def test_find_resume_point(tmp_path):
    run_dir = tmp_path / "r"
    assert train.find_resume_point(run_dir) is None
    write_results_csv(run_dir, 3)
    assert train.find_resume_point(run_dir) is None  # hay épocas pero no last.pt
    (run_dir / "weights").mkdir()
    (run_dir / "weights" / "last.pt").write_bytes(b"x")
    assert train.find_resume_point(run_dir) == (run_dir / "weights" / "last.pt", 3)


def test_resume_message_says_from_where_and_how_much_is_left():
    message = train.resume_message(14, 30, "mi-corrida")
    assert "época 15 de 30" in message and "14 completas" in message and "faltan 16" in message
    assert "nada que retomar" in train.resume_message(30, 30, "mi-corrida")


def test_format_progress_estimates_from_this_session():
    # Retomada tras 14 épocas: la sesión hizo las épocas 15 y 16 en 20 minutos (10 por época); faltan 14.
    line = train.format_progress(16, 30, 15, 1200, 600, 0.4321, datetime(2026, 11, 18, 10, 0))
    assert "Época 16/30 (53%)" in line and "mAP50 valid 0.432" in line
    assert "esta época 10 min 00 s (promedio 10 min 00 s)" in line
    assert "faltan 14 épocas ≈ 2 h 20 min" in line and "hacia las 12:20" in line
    assert "esta sesión: 20 min 00 s" in line


def test_format_progress_last_epoch_and_no_metric():
    line = train.format_progress(30, 30, 1, 3000, 90, None, datetime(2026, 11, 18, 10, 0))
    assert "mAP50" not in line and "faltan" not in line and "evaluación final" in line


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_progress_logger_prints_every_n_epochs_and_the_last(capsys):
    clock = FakeClock()
    logger = train.ProgressLogger(every=2, first_epoch=1, clock=clock)
    for epoch in range(5):  # trainer.epoch va de 0 a 4; son 5 épocas en total
        clock.now += 60
        logger(SimpleNamespace(epoch=epoch, epochs=5, metrics={"metrics/mAP50(B)": 0.5}))
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("[train]")]
    assert [("Época 2/5" in ln, "Época 4/5" in ln, "Época 5/5" in ln) for ln in lines] == [
        (True, False, False), (False, True, False), (False, False, True),
    ]


def test_progress_logger_survives_missing_metrics(capsys):
    train.ProgressLogger(clock=FakeClock())(SimpleNamespace(epoch=0, epochs=3, metrics=None))
    assert "Época 1/3" in capsys.readouterr().out


def test_progress_logger_ignores_the_final_validation_call(capsys):
    train.ProgressLogger(clock=FakeClock())(SimpleNamespace(epoch=3, epochs=3, metrics={}))  # Ultralytics: epoch == epochs
    assert capsys.readouterr().out == ""


def test_format_progress_singular():
    assert "falta 1 época ≈" in train.format_progress(29, 30, 1, 2900, 100, 0.5, datetime(2026, 11, 18, 10, 0))


def test_record_session_appends(tmp_path):
    run_dir = tmp_path / "r"
    assert [s["started_at_epoch"] for s in train.record_session(run_dir, 0)] == [0]
    assert [s["started_at_epoch"] for s in train.record_session(run_dir, 14)] == [0, 14]


def test_train_args_project_dir(tmp_path):
    config = train.load_config(write(tmp_path, VALID_YAML))
    args = train.train_args(config, Path("/d/data.yaml"), "exp-b", device="cpu", project_dir=tmp_path / "drive")
    assert args["project"] == str((tmp_path / "drive" / "E2").resolve())


def test_main_rejects_existing_run_dir_without_resume(tmp_path, capsys):
    cfg = write(tmp_path, VALID_YAML)
    data = tmp_path / "data.yaml"
    data.write_text("x: 1\n")
    (tmp_path / "out" / "E2" / "exp-a").mkdir(parents=True)
    code = train.main(["--config", str(cfg), "--data", str(data), "--project-dir", str(tmp_path / "out")])
    assert code == 1 and "--resume" in capsys.readouterr().err


def test_main_rejects_bad_log_every(tmp_path):
    assert train.main(["--config", str(write(tmp_path, VALID_YAML)), "--log-every", "0"]) == 1

def test_read_curves(tmp_path):
    csv_path = tmp_path / "results.csv"
    csv_path.write_text(
        "                  epoch,  metrics/mAP50(B),train/box_loss\n1,0.10,1.7\n2,0.25,1.5\n", encoding="utf-8"
    )
    curves = train.read_curves(csv_path)
    assert curves == {"epoch": [1.0, 2.0], "metrics/mAP50(B)": [0.10, 0.25], "train/box_loss": [1.7, 1.5]}
    assert train.read_curves(tmp_path / "nope.csv") == {}


def test_main_resume_without_checkpoint_starts_from_scratch(tmp_path, monkeypatch):
    """Con --resume y sin checkpoint, `run` arranca de cero (el mismo comando sirve en todas las sesiones)."""
    calls = []
    monkeypatch.setattr(train, "run", lambda *args: calls.append(args) or tmp_path / "x.json")
    monkeypatch.setattr(Path, "relative_to", lambda self, other: self)
    cfg = write(tmp_path, VALID_YAML, name="no-such-run-xyz.yaml")
    data = write(tmp_path, "names: []\n", name="data.yaml")
    assert train.main(["--config", str(cfg), "--data", str(data), "--project-dir", str(tmp_path / "out"), "--resume"]) == 0
    assert len(calls) == 1 and calls[0][5] is True  # resume=True
