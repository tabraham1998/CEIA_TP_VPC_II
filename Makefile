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
