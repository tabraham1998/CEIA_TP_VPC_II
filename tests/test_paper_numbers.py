"""Tests de src/paper_numbers.py: formato de las cifras y que paper/generated/datos.tex esté al día."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import paper_numbers  # noqa: E402


def test_formatters_use_spanish_conventions():
    assert paper_numbers.fmt_int(10464) == "10{.}464"
    assert paper_numbers.fmt_int(42) == "42"
    assert paper_numbers.fmt_dec(0.95) == "0{,}95"
    assert paper_numbers.fmt_pct(0.6134) == r"61\,\%"
    assert paper_numbers.fmt_pct(0.6134, 1) == r"61{,}3\,\%"


def test_render_defines_one_macro_per_value():
    tex = paper_numbers.render({"Semilla": "42", "NumImagenes": "10{.}464"})
    assert r"\newcommand{\Semilla}{42}" in tex
    assert r"\newcommand{\NumImagenes}{10{.}464}" in tex
    assert tex.startswith("% Archivo generado")


def test_generated_file_is_up_to_date():
    # Si falla: corré `make paper-data` y commiteá paper/generated/datos.tex.
    assert paper_numbers.main(["--check"]) == 0


def test_macros_used_in_paper_are_defined():
    paper = Path(__file__).resolve().parents[1] / "paper"
    defined = set(re.findall(r"\\newcommand\{\\(\w+)\}", (paper / "generated" / "datos.tex").read_text(encoding="utf-8")))
    for name in ("resumen", "introduccion", "metodologia", "resultados", "conclusiones"):
        text = (paper / "secciones" / f"{name}.tex").read_text(encoding="utf-8")
        used = {m for m in re.findall(r"\\([A-Z][A-Za-z]+)\{\}", text)}
        assert used, f"{name}.tex debería usar las macros de cifras"
        assert used <= defined, f"macros sin definir en {name}.tex: {sorted(used - defined)}"


def test_errors_summary_splits_missed_and_confused():
    err = {"confusion_matrix": {
        "order": ["A", "B", "FONDO"],
        "rows_true_cols_pred": [[5, 1, 3], [2, 4, 6], [7, 8, 0]],
    }}
    # No detectadas: columna FONDO de las clases reales (3 + 6). Confundidas: fuera de la diagonal (1 + 2).
    assert paper_numbers.errors_summary(err) == {"missed": 9, "confused": 3, "wrong": 12}


def test_full_image_boxes_counts_images_with_a_large_box_of_the_class():
    def rec(*preds):
        return {"m": {"predictions": [{"class": c, "box_xyxyn": b} for c, b in preds]}}
    images = [
        rec(("PAPER", [0.0, 0.0, 1.0, 1.0]), ("PAPER", [0.0, 0.0, 1.0, 0.9])),  # cuenta una sola vez
        rec(("PAPER", [0.1, 0.1, 0.3, 0.3])),  # chica
        rec(("METAL", [0.0, 0.0, 1.0, 1.0])),  # otra clase
    ]
    assert paper_numbers.full_image_boxes(images, "m") == 1


def test_check_same_video_rejects_runs_on_other_clip_or_machine():
    def run(sha="a", frames=155, processor="cpu-x"):
        return {"extra": {"video_sha256": sha}, "metrics": {"frames": frames},
                "hardware": {"processor": processor, "device": "cpu"}}

    runs = {k: run() for k in paper_numbers.VIDEO_RUNS}
    paper_numbers.check_same_video(runs)
    for change in ({"sha": "b"}, {"frames": 100}, {"processor": "otra"}):
        with pytest.raises(ValueError, match="no son comparables"):
            paper_numbers.check_same_video({**runs, "video_sam": run(**change)})
