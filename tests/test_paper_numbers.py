"""Tests de src/paper_numbers.py: formato de las cifras y que paper/generated/datos.tex esté al día."""
from __future__ import annotations

import re
import sys
from pathlib import Path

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
    text = (paper / "secciones" / "metodologia.tex").read_text(encoding="utf-8")
    used = {m for m in re.findall(r"\\([A-Z][A-Za-z]+)\{\}", text)}
    assert used, "la metodología debería usar las macros de cifras"
    assert used <= defined, f"macros sin definir: {sorted(used - defined)}"
