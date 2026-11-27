"""Tests de src/external_inference.py y src/download_external_images.py (T4.1): sin modelos ni imágenes."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import download_external_images as dl  # noqa: E402
import external_inference as ext  # noqa: E402


def pred(cls: str, conf: float, box=(0.1, 0.1, 0.3, 0.3)) -> dict:
    return {"class": cls, "conf": conf, "box_xyxyn": list(box)}


def test_outcome_cases():
    assert ext.outcome([], "GLASS") == "nada"
    assert ext.outcome([pred("GLASS", 0.9), pred("METAL", 0.4)], "GLASS") == "acierto"
    assert ext.outcome([pred("METAL", 0.9), pred("GLASS", 0.4)], "GLASS") == "detectada"
    assert ext.outcome([pred("METAL", 0.9), pred("PAPER", 0.4)], "GLASS") == "otra_clase"


def test_without_large_drops_boxes_covering_the_image():
    small, full = pred("GLASS", 0.5), pred("PAPER", 0.9, (0.0, 0.0, 1.0, 0.95))
    assert ext.without_large([small, full], 0.6) == [small]
    # Sin la caja de imagen entera, la de mayor confianza pasa a ser la correcta.
    assert ext.outcome([small, full], "GLASS") == "detectada"
    assert ext.outcome(ext.without_large([small, full], 0.6), "GLASS") == "acierto"


def record(expected: str, out: str, out_f: str, preds: list) -> dict:
    return {"expected_class": expected, "m": {"outcome": out, "outcome_filtrado": out_f, "predictions": preds}}


def test_summarize_counts_by_model_and_class():
    records = [
        record("GLASS", "acierto", "acierto", [pred("GLASS", 0.8)]),
        record("GLASS", "otra_clase", "nada", [pred("PAPER", 0.9)]),
        record("METAL", "nada", "nada", []),
    ]
    s = ext.summarize(records, ["m"])
    assert s["images"] == 3
    assert s["m"]["outcomes"] == {"acierto": 1, "detectada": 0, "otra_clase": 1, "nada": 1}
    assert s["m"]["outcomes_filtrado"] == {"acierto": 1, "detectada": 0, "otra_clase": 0, "nada": 2}
    assert s["m"]["hit_rate"] == pytest.approx(1 / 3)
    assert s["m"]["outcomes_by_class"]["GLASS"]["otra_clase"] == 1
    assert set(s["m"]["outcomes_by_class"]) == {"GLASS", "METAL"}  # las clases sin imágenes no aparecen
    assert s["m"]["predicted_classes"] == {"GLASS": 1, "PAPER": 1}
    assert s["m"]["predictions_per_image"] == pytest.approx(2 / 3)


def write_manifest(tmp_path: Path, images: list) -> Path:
    path = tmp_path / "m.json"
    path.write_text(json.dumps({"version": 1, "images": images}), encoding="utf-8")
    return path


def image(**overrides) -> dict:
    base = {"id": "a", "file": "a.jpg", "expected_class": "GLASS", "author": "x", "license": "y", "sha256": "0" * 64,
            "url": "https://example.com/a.jpg"}
    return {**base, **overrides}


def test_manifest_accepts_url_or_source(tmp_path):
    images = [image(), image(id="b", file="b.jpg", url=None, source="Drive del grupo")]
    assert len(dl.load_manifest(write_manifest(tmp_path, images))) == 2


@pytest.mark.parametrize("bad, message", [
    (image(expected_class="PERRO"), "expected_class"),
    (image(url=None), "necesita `url` o `source`"),
    ({"id": "a"}, "faltan"),
])
def test_manifest_rejects_bad_entries(tmp_path, bad, message):
    with pytest.raises(ValueError, match=message):
        dl.load_manifest(write_manifest(tmp_path, [bad]))


def test_repo_manifest_is_valid_and_covers_all_classes():
    images = dl.load_manifest()
    assert {i["expected_class"] for i in images} == set(ext.CLASSES)
