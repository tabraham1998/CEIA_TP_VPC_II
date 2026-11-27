"""Tests de src/paper_tables.py: formato de las tablas y que paper/generated/tabla_*.tex esté al día."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import paper_tables  # noqa: E402


def test_bold_max_marks_only_the_best_value():
    cells = paper_tables.bold_max([0.4, 0.6, 0.5], lambda v: f"{v:.1f}")
    assert cells == ["0.4", r"\textbf{0.6}", "0.5"]


def test_generated_tables_are_up_to_date():
    # Si falla: corré `make report` y commiteá paper/generated/tabla_*.tex.
    assert paper_tables.main(["--check"]) == 0


def test_tables_are_included_in_the_paper():
    paper = Path(__file__).resolve().parents[1] / "paper"
    text = (paper / "secciones" / "resultados.tex").read_text(encoding="utf-8")
    for name in paper_tables.TABLES:
        assert f"\\input{{generated/{Path(name).stem}}}" in text
