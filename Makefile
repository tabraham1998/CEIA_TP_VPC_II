# make check: corre en local los mismos checks que el CI (ver README, sección «CI de consistencia»).
# Usa el Python de .venv si existe. BASE es contra qué rama se compara el diff (por defecto origin/main).

PY ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
BASE ?= origin/main

.PHONY: check test lint

check:
	$(PY) src/checks.py all --base $(BASE)

test:
	$(PY) -m pytest -q tests

lint:
	$(PY) -m ruff check src tests

# Paper (T5.2, T5.3): `make paper-data` regenera las cifras desde results/ y configs/; `make report` además
# regenera las tablas; `make paper` compila el PDF en paper/build/ con tectonic (brew install tectonic) o, si no
# está, con latexmk.
.PHONY: paper paper-data report

paper-data:
	$(PY) src/paper_numbers.py

report: paper-data
	$(PY) src/paper_tables.py

paper: report
	mkdir -p paper/build && cd paper && if command -v tectonic >/dev/null; then tectonic -X compile main.tex --outdir build; \
	else latexmk -pdf -interaction=nonstopmode -outdir=build main.tex; fi
	@echo "PDF en paper/build/main.pdf"
