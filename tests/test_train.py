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


def test_read_curves(tmp_path):
    csv_path = tmp_path / "results.csv"
    csv_path.write_text(
        "                  epoch,  metrics/mAP50(B),train/box_loss\n1,0.10,1.7\n2,0.25,1.5\n", encoding="utf-8"
    )
    curves = train.read_curves(csv_path)
    assert curves == {"epoch": [1.0, 2.0], "metrics/mAP50(B)": [0.10, 0.25], "train/box_loss": [1.7, 1.5]}
    assert train.read_curves(tmp_path / "nope.csv") == {}


def test_main_resume_requires_checkpoint(tmp_path, capsys):
    cfg = write(tmp_path, VALID_YAML, name="no-such-run-xyz.yaml")
    data = write(tmp_path, "names: []\n", name="data.yaml")
    assert train.main(["--config", str(cfg), "--data", str(data), "--resume"]) == 1
    assert "No hay checkpoint" in capsys.readouterr().err
