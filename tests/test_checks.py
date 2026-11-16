"""Pruebas de src/checks.py: cada check tiene al menos un caso que lo hace fallar y uno que pasa.

Trabajan sobre carpetas temporales y datos de prueba: no dependen del estado del repo ni de la red.
Correr desde la raíz del repo:  python -m unittest discover -s tests -v
"""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import checks  # noqa: E402

PLANTILLA = (REPO / "docs" / "bitacoras" / "_plantilla.md").read_text(encoding="utf-8")

BITACORA_COMPLETA = """# Épica 1 · Fundaciones

**Fechas:** 14/11/2026 a 20/11/2026
**PRs:** #33, #36, #37

## 1. Backlog comprometido vs. completado

| Ticket | SP | Estado |
|---|---|---|
| T1.1 · Estructura del repo (#1) | 3 | ✅ Completado |

Total completado: 3/3 story points.

## 2. Objetivos modificados

O5: el repo es reproducible (`requirements.txt` con versiones fijadas).

## 3. Objetivos no modificados

O1, O2, O3, O4.

## 4. Experimentos

### T1.4 · EDA

- **Hipótesis:** el split nuevo tiene las seis clases en cada partición.
- **Resultado:** ver [eda.json](../../results/E1/eda.json).

## 5. Aspectos relevantes

Se agregó una verificación con correlación de píxeles a la detección de duplicados.<br>

## 6. Métricas clave

| Métrica | Valor | Fuente |
|---|---|---|
| Imágenes | 10.464 | <https://example.org/eda.json> |

## 7. Insumos para el paper

| Resultado o decisión | Sección del paper |
|---|---|
| Split estratificado | Metodología |

## 8. Pendientes y arrastres

Ninguno.
"""


class TmpCase(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, True)

    def write(self, rel, content="x"):
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            path.write_text(content, encoding="utf-8")
        return rel


# --------------------------------------------------------------------------- pr-meta


def fetcher(issues):
    return lambda n: issues.get(n)


ISSUE_6 = {"title": "T1.6 · Registro de corridas", "labels": [{"name": "epica: fundaciones"}]}


class PrMetaTest(unittest.TestCase):
    def test_pr_correcto(self):
        problems = checks.check_pr_meta("T1.6-registro-corridas", "T1.6: Helper log_run", "Closes #6\n\n## Qué cambia",
                                        fetcher({6: ISSUE_6}))
        self.assertEqual(problems, [])

    def test_en_local_solo_valida_la_rama(self):
        self.assertEqual(checks.check_pr_meta("T1.7-ci-consistencia"), [])
        self.assertTrue(checks.check_pr_meta("main"))

    def test_rama_invalida(self):
        for branch in ("feature/ci", "T1.7-ci", "T1.7-CI-Consistencia", "T9.1-algo-nuevo", "T1.7-a-b-c-d-e"):
            problems = checks.check_pr_meta(branch)
            self.assertTrue(any("la rama" in p for p in problems), branch)

    def test_titulo_invalido_o_de_otro_ticket(self):
        self.assertTrue(any("formato" in p for p in checks.check_pr_meta("T1.6-registro-corridas", "T1.6 · Helper", None)))
        self.assertTrue(any("es de T1.3" in p for p in checks.check_pr_meta("T1.6-registro-corridas", "T1.3: Helper", None)))

    def test_falta_closes_en_la_primera_linea(self):
        problems = checks.check_pr_meta("T1.6-registro-corridas", "T1.6: Helper", "Agrega el helper.\n\nCloses #6")
        self.assertTrue(any("Closes #" in p for p in problems))

    def test_issue_inexistente_de_otro_ticket_o_sin_etiqueta(self):
        args = ("T1.6-registro-corridas", "T1.6: Helper")
        self.assertIn("el issue #99 no existe", checks.check_pr_meta(*args, "Closes #99", fetcher({})))
        other = {"title": "T1.3 · Re-split", "labels": [{"name": "epica: fundaciones"}]}
        self.assertTrue(any("no el ticket T1.6" in p for p in checks.check_pr_meta(*args, "Closes #3", fetcher({3: other}))))
        unlabeled = {**ISSUE_6, "labels": [{"name": "epica: deteccion"}]}
        problems = checks.check_pr_meta(*args, "Closes #6", fetcher({6: unlabeled}))
        self.assertTrue(any("'epica: fundaciones'" in p for p in problems))
        pr = {**ISSUE_6, "pull_request": {"url": "x"}}
        self.assertTrue(any("es un PR" in p for p in checks.check_pr_meta(*args, "Closes #6", fetcher({6: pr}))))


# --------------------------------------------------------------------------- bitacora


class BitacoraTest(TmpCase):
    def test_bitacora_completa_pasa(self):
        self.assertEqual(checks.check_bitacora_complete(BITACORA_COMPLETA), [])

    def test_plantilla_sin_completar_falla(self):
        problems = checks.check_bitacora_complete(PLANTILLA)
        self.assertTrue(any("marcas de la plantilla" in p for p in problems))
        self.assertTrue(any("encabezado" in p for p in problems))

    def test_falta_seccion_seccion_vacia_y_todo(self):
        sin_seccion = BITACORA_COMPLETA.replace("## 6. Métricas clave", "## 6. Métricas")
        self.assertTrue(any("falta la sección '## 6. Métricas clave'" in p for p in checks.check_bitacora_complete(sin_seccion)))
        vacia = BITACORA_COMPLETA.replace("Ninguno.\n", "<!-- completar -->\n")
        self.assertTrue(any("está vacía" in p for p in checks.check_bitacora_complete(vacia)))
        todo = BITACORA_COMPLETA.replace("Ninguno.", "TODO")
        self.assertIn("quedó un TODO", checks.check_bitacora_complete(todo))

    def test_secciones_desordenadas(self):
        a, b = "## 2. Objetivos modificados", "## 3. Objetivos no modificados"
        swapped = BITACORA_COMPLETA.replace(a, "@@A@@").replace(b, a).replace("@@A@@", b)
        self.assertTrue(any("orden" in p for p in checks.check_bitacora_complete(swapped)))

    def test_corrida_sin_bitacora_falla(self):
        files = ["results/E2/baseline.json", "src/train.py"]
        problems = checks.check_bitacora(files, "T2.2-entrenamiento-baseline", root=self.root)
        self.assertTrue(any("docs/bitacoras/epica-02.md" in p for p in problems))
        self.assertEqual(checks.check_bitacora([*files, "docs/bitacoras/epica-02.md"], "T2.2-entrenamiento-baseline",
                                               root=self.root), [])

    def test_readme_de_results_no_cuenta_como_corrida(self):
        self.assertEqual(checks.check_bitacora(["results/README.md"], "T1.6-registro-corridas", root=self.root), [])
        self.assertEqual(checks.epics_with_results(["results/snapshots/epica-03.json"]), {3})

    def test_cierra_epica_exige_bitacora_completa(self):
        branch = "T1.4-eda-split-nuevo"
        problems = checks.check_bitacora([], branch, ["cierra-epica"], root=self.root)
        self.assertTrue(any("tiene que existir" in p for p in problems))
        self.write("docs/bitacoras/epica-01.md", PLANTILLA)
        self.assertTrue(checks.check_bitacora([], branch, ["cierra-epica"], root=self.root))
        self.write("docs/bitacoras/epica-01.md", BITACORA_COMPLETA)
        self.assertEqual(checks.check_bitacora([], branch, ["cierra-epica"], root=self.root), [])


# --------------------------------------------------------------------------- results


class ResultsTest(TmpCase):
    def setUp(self):
        super().setUp()
        shutil.copytree(REPO / "src" / "utils", self.root / "src" / "utils")

    def test_sin_corridas_pasa(self):
        self.write("results/README.md", "# Resultados")
        self.assertEqual(checks.check_results(self.root), [])

    def test_json_fuera_de_esquema_falla(self):
        self.write("results/E2/malo.json", json.dumps({"schema_version": 1, "epic": "E2"}))
        problems = checks.check_results(self.root)
        self.assertTrue(problems)
        self.assertTrue(all(p.startswith("results/E2/malo.json") for p in problems))


# --------------------------------------------------------------------------- splits


def manifest(splits, images=None):
    return {"dataset": {"images": images if images is not None else len({n for v in splits.values() for n in v})},
            "stats": {s: {"images": len(v)} for s, v in splits.items()},
            "splits": splits}


class SplitsTest(TmpCase):
    def test_sin_manifiesto_no_valida_nada(self):
        self.assertEqual(checks.check_splits(self.root), [])

    def test_manifiesto_valido(self):
        self.write("data/splits.json", json.dumps(manifest({"train": ["a.jpg", "b.jpg"], "valid": ["c.jpg"], "test": ["d.jpg"]})))
        self.assertEqual(checks.check_splits(self.root), [])

    def test_imagen_en_dos_particiones(self):
        self.write("data/splits.json", json.dumps(manifest({"train": ["a.jpg"], "valid": ["a.jpg"], "test": ["d.jpg"]})))
        self.assertTrue(any("está en train y en valid" in p for p in checks.check_splits(self.root)))

    def test_conteos_que_no_coinciden(self):
        m = manifest({"train": ["a.jpg", "b.jpg"], "valid": ["c.jpg"], "test": ["d.jpg"]})
        m["stats"]["train"]["images"] = 5
        self.write("data/splits.json", json.dumps(m))
        self.assertTrue(any("stats dicen 5" in p for p in checks.check_splits(self.root)))

    def test_manifiesto_roto(self):
        self.write("data/splits.json", "{")
        self.assertTrue(checks.check_splits(self.root)[0].startswith("data/splits.json no es"))


# --------------------------------------------------------------------------- higiene


class HigieneTest(TmpCase):
    def test_repo_limpio(self):
        files = [self.write("src/ok.py", 'API_KEY_ENV = "ROBOFLOW_API_KEY"\n'), self.write("docs/fig.png", b"\x89PNG"),
                 self.write(".env.example", "ROBOFLOW_API_KEY=\n")]
        self.assertEqual(checks.check_higiene(files, self.root), [])

    def test_archivo_grande(self):
        files = [self.write("paper/big.pdf", b"0" * (checks.MAX_FILE_BYTES + 1))]
        self.assertTrue(any("máximo 5 MB" in p for p in checks.check_higiene(files, self.root)))

    def test_pesos_runs_e_imagenes_del_dataset(self):
        files = [self.write("best.pt"), self.write("runs/detect/train/args.yaml"),
                 self.write("data/raw/x.jpg"), self.write("notebooks/glass1_jpg.rf." + "a" * 32 + ".jpg")]
        problems = checks.check_higiene(files, self.root)
        self.assertTrue(any("best.pt" in p for p in problems))
        self.assertTrue(any("runs/" in p for p in problems))
        self.assertEqual(sum("imágenes del dataset" in p for p in problems), 2)

    def test_env_versionado(self):
        files = [self.write(".env", "ROBOFLOW_API_KEY=\n")]
        self.assertTrue(any(".env no se versiona" in p for p in checks.check_higiene(files, self.root)))

    def test_clave_en_codigo_y_en_notebook(self):
        key = "Ab3dE9" * 3  # se arma acá para que este archivo no tenga una clave literal
        files = [self.write("src/train.py", f'rf = Roboflow(api_key="{key}")\n'),
                 self.write("notebooks/eda.ipynb", json.dumps({"cells": [{"source": [f'API_KEY = "{key}"']}]})),
                 self.write("src/gh.py", "token = 'ghp_" + "a1B2" * 9 + "'\n")]
        problems = checks.check_higiene(files, self.root)
        self.assertEqual(len(problems), 3, problems)

    def test_valores_de_prueba_y_excepcion_explicita(self):
        key = "Ab3dE9" * 3
        files = [self.write("tests/t.py", '{"GH_TOKEN": "ghp_secreto-123"}\n'),
                 self.write("src/doc.py", f'api_key = "{key}"  # noqa: secret\n')]
        self.assertEqual(checks.check_higiene(files, self.root), [])


# --------------------------------------------------------------------------- requirements


class RequirementsTest(TmpCase):
    def test_todo_fijado(self):
        self.write("requirements.txt", "# comentario\ntorch==2.15.0\nPyYAML==6.0.3  # yaml\n")
        self.write("requirements-ci.txt", "pyyaml==6.0.3\n")
        self.assertEqual(checks.check_requirements(self.root), [])

    def test_version_sin_fijar(self):
        self.write("requirements.txt", "torch>=2.0\nnumpy\nultralytics==8.4.213\n")
        problems = checks.check_requirements(self.root)
        self.assertEqual(len(problems), 2)
        self.assertTrue(all("versión fijada" in p for p in problems))

    def test_versiones_distintas_entre_archivos(self):
        self.write("requirements.txt", "numpy==2.4.6\n")
        self.write("requirements-ci.txt", "numpy==2.0.0\n")
        self.assertTrue(any("versiones distintas" in p for p in checks.check_requirements(self.root)))


# --------------------------------------------------------------------------- calidad


class CalidadTest(TmpCase):
    def setUp(self):
        super().setUp()
        self.write("tests/test_ok.py", "def test_ok():\n    assert True\n")

    def test_codigo_limpio_pasa(self):
        self.write("src/ok.py", "def f():\n    return 1\n")
        self.assertEqual(checks.check_calidad(self.root), [])

    def test_lint_o_test_fallido(self):
        self.write("src/bad.py", "import os\n")
        problems = checks.check_calidad(self.root)
        self.assertTrue(any(p.startswith("ruff falló") for p in problems))
        self.write("src/bad.py", "")
        self.write("tests/test_ok.py", "def test_ok():\n    assert False\n")
        self.assertTrue(any(p.startswith("pytest falló") for p in checks.check_calidad(self.root)))


if __name__ == "__main__":
    unittest.main()
