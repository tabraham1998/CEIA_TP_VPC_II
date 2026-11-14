"""Pruebas de src/download_dataset.py. No usan red ni la clave real: la descarga se reemplaza por un doble.

Correr desde la raíz del repo:  python -m unittest discover -s tests -v
"""
import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import download_dataset as dd  # noqa: E402

COUNTS = {"train": 3, "valid": 2, "test": 1}


def make_dataset(root: Path, counts=COUNTS, classes=dd.EXPECTED_CLASSES, skip_label=None) -> Path:
    """Arma un dataset YOLO mínimo y válido en `root`."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "data.yaml").write_text(f"nc: {len(classes)}\nnames: {classes}\n")
    for split, n in counts.items():
        (root / split / "images").mkdir(parents=True)
        (root / split / "labels").mkdir(parents=True)
        for i in range(n):
            (root / split / "images" / f"{split}{i}.jpg").write_bytes(b"x")
            if (split, i) != skip_label:
                (root / split / "labels" / f"{split}{i}.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    return root


def run_main(argv, **kwargs):
    # Hermético: por defecto NO lee el .env real del repo (podría tener una clave de verdad).
    kwargs.setdefault("env_file", Path("/nonexistent/.env"))
    err, out = io.StringIO(), io.StringIO()
    with contextlib.redirect_stderr(err), contextlib.redirect_stdout(out):
        code = dd.main(argv, expected_counts=COUNTS, **kwargs)
    return code, out.getvalue(), err.getvalue()


class VerifyDatasetTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, ignore_errors=True))

    def test_dataset_valido_no_tiene_problemas(self):
        make_dataset(self.tmp / "ds")
        self.assertEqual(dd.verify_dataset(self.tmp / "ds", COUNTS), [])

    def test_carpeta_inexistente(self):
        self.assertTrue(dd.verify_dataset(self.tmp / "no-existe", COUNTS))

    def test_detecta_conteo_distinto(self):
        make_dataset(self.tmp / "ds", counts={"train": 2, "valid": 2, "test": 1})
        problems = dd.verify_dataset(self.tmp / "ds", COUNTS)
        self.assertTrue(any("train" in p and "se esperaban 3" in p for p in problems))

    def test_detecta_imagen_sin_etiqueta(self):
        make_dataset(self.tmp / "ds", skip_label=("valid", 0))
        problems = dd.verify_dataset(self.tmp / "ds", COUNTS)
        self.assertTrue(any("sin etiqueta" in p for p in problems))

    def test_detecta_clases_distintas(self):
        make_dataset(self.tmp / "ds", classes=["A", "B"])
        problems = dd.verify_dataset(self.tmp / "ds", COUNTS)
        self.assertTrue(any("clases" in p for p in problems))

    def test_detecta_falta_de_data_yaml(self):
        make_dataset(self.tmp / "ds")
        (self.tmp / "ds" / "data.yaml").unlink()
        self.assertIn("falta data.yaml", dd.verify_dataset(self.tmp / "ds", COUNTS))


class MainTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, ignore_errors=True))
        self.dest = self.tmp / "raw" / "ds"
        env = mock.patch.dict(os.environ, {dd.API_KEY_ENV: "clave-de-prueba"})
        env.start()
        self.addCleanup(env.stop)

    def fake_downloader(self, calls):
        def _download(api_key, target):
            calls.append((api_key, target))
            make_dataset(target)
        return _download

    def test_descarga_y_verifica_cuando_no_existe(self):
        calls = []
        code, out, _ = run_main(["--dest", str(self.dest)], downloader=self.fake_downloader(calls))
        self.assertEqual(code, 0)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], "clave-de-prueba")
        self.assertEqual(dd.verify_dataset(self.dest, COUNTS), [])
        self.assertFalse(self.dest.with_name("ds.tmp").exists())

    def test_es_idempotente_si_ya_esta_bien(self):
        make_dataset(self.dest)
        calls = []
        code, out, _ = run_main(["--dest", str(self.dest)], downloader=self.fake_downloader(calls))
        self.assertEqual(code, 0)
        self.assertEqual(calls, [], "no debe descargar si ya está completo")
        self.assertIn("No se descarga nada", out)

    def test_idempotente_aunque_no_haya_clave(self):
        make_dataset(self.dest)
        with mock.patch.dict(os.environ, {}, clear=True):
            code, _, _ = run_main(["--dest", str(self.dest)], downloader=self.fake_downloader([]))
        self.assertEqual(code, 0)

    def test_sin_clave_falla_con_codigo_2_y_mensaje(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            code, _, err = run_main(["--dest", str(self.dest)], downloader=self.fake_downloader([]))
        self.assertEqual(code, 2)
        self.assertIn(dd.API_KEY_ENV, err)
        self.assertFalse(self.dest.exists())

    def test_carpeta_existente_incompleta_pide_force_y_no_la_toca(self):
        make_dataset(self.dest, counts={"train": 1, "valid": 1, "test": 1})
        calls = []
        code, _, err = run_main(["--dest", str(self.dest)], downloader=self.fake_downloader(calls))
        self.assertEqual(code, 1)
        self.assertEqual(calls, [])
        self.assertIn("--force", err)

    def test_force_reemplaza_solo_si_la_descarga_verifica(self):
        make_dataset(self.dest, counts={"train": 1, "valid": 1, "test": 1})
        code, _, _ = run_main(["--dest", str(self.dest), "--force"], downloader=self.fake_downloader([]))
        self.assertEqual(code, 0)
        self.assertEqual(dd.verify_dataset(self.dest, COUNTS), [])

    def test_descarga_invalida_no_se_instala_y_conserva_lo_anterior(self):
        make_dataset(self.dest)
        marker = self.dest / "marcador.txt"
        marker.write_text("original")

        def bad_download(api_key, target):
            make_dataset(target, counts={"train": 1, "valid": 1, "test": 1})

        code, _, err = run_main(["--dest", str(self.dest), "--force"], downloader=bad_download)
        self.assertEqual(code, 1)
        self.assertTrue(marker.exists(), "no debe borrar el dataset bueno si la descarga nueva falla")
        self.assertFalse(self.dest.with_name("ds.tmp").exists())

    def test_verify_only_no_descarga(self):
        make_dataset(self.dest)
        calls = []
        code, _, _ = run_main(["--verify-only", "--dest", str(self.dest)], downloader=self.fake_downloader(calls))
        self.assertEqual(code, 0)
        self.assertEqual(calls, [])

    def test_verify_only_con_problemas_devuelve_1(self):
        make_dataset(self.dest, counts={"train": 1, "valid": 1, "test": 1})
        code, _, _ = run_main(["--verify-only", "--dest", str(self.dest)], downloader=self.fake_downloader([]))
        self.assertEqual(code, 1)


class EnvFileTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, ignore_errors=True))
        self.env_file = self.tmp / ".env"

    def write_env(self, text):
        self.env_file.write_text(text, encoding="utf-8")

    def test_archivo_inexistente_devuelve_vacio(self):
        self.assertEqual(dd.read_env_file(self.tmp / "no-existe"), {})

    def test_lee_clave_valor_simple(self):
        self.write_env("ROBOFLOW_API_KEY=abc123\n")
        self.assertEqual(dd.read_env_file(self.env_file), {"ROBOFLOW_API_KEY": "abc123"})

    def test_ignora_comentarios_y_lineas_vacias_o_invalidas(self):
        self.write_env("# comentario\n\nsin_igual\n=sin_clave\nROBOFLOW_API_KEY=abc\n")
        self.assertEqual(dd.read_env_file(self.env_file), {"ROBOFLOW_API_KEY": "abc"})

    def test_acepta_export_espacios_y_comillas(self):
        self.write_env('export A = "uno"\nB=\'dos\'\nC=  tres  \n')
        self.assertEqual(dd.read_env_file(self.env_file), {"A": "uno", "B": "dos", "C": "tres"})

    def test_valor_con_signo_igual(self):
        self.write_env("K=a=b==\n")
        self.assertEqual(dd.read_env_file(self.env_file), {"K": "a=b=="})

    def test_get_api_key_desde_env_file(self):
        self.write_env("ROBOFLOW_API_KEY=desde-archivo\n")
        self.assertEqual(dd.get_api_key({}, self.env_file), "desde-archivo")

    def test_variable_de_entorno_tiene_prioridad_sobre_env_file(self):
        self.write_env("ROBOFLOW_API_KEY=desde-archivo\n")
        self.assertEqual(dd.get_api_key({"ROBOFLOW_API_KEY": "desde-entorno"}, self.env_file), "desde-entorno")

    def test_clave_vacia_en_env_file_cuenta_como_ausente(self):
        self.write_env("ROBOFLOW_API_KEY=\n")
        self.assertIsNone(dd.get_api_key({}, self.env_file))

    def test_sin_clave_en_ningun_lado(self):
        self.assertIsNone(dd.get_api_key({}, self.tmp / "no-existe"))

    def test_env_example_del_repo_no_trae_una_clave_real(self):
        example = Path(__file__).resolve().parents[1] / ".env.example"
        self.assertEqual(dd.read_env_file(example).get("ROBOFLOW_API_KEY"), "")


class MainConEnvFileTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, ignore_errors=True))
        self.dest = self.tmp / "raw" / "ds"
        self.env_file = self.tmp / ".env"
        env = mock.patch.dict(os.environ, {}, clear=True)
        env.start()
        self.addCleanup(env.stop)

    def test_descarga_usando_la_clave_del_env_file(self):
        self.env_file.write_text("ROBOFLOW_API_KEY=clave-del-archivo\n")
        calls = []

        def downloader(api_key, target):
            calls.append(api_key)
            make_dataset(target)

        code, out, err = run_main(["--dest", str(self.dest)], downloader=downloader, env_file=self.env_file)
        self.assertEqual(code, 0)
        self.assertEqual(calls, ["clave-del-archivo"])
        self.assertNotIn("clave-del-archivo", out + err, "la clave nunca debe imprimirse")

    def test_el_mensaje_de_error_explica_las_dos_opciones(self):
        code, _, err = run_main(["--dest", str(self.dest)], downloader=lambda *a: None, env_file=self.env_file)
        self.assertEqual(code, 2)
        self.assertIn(".env", err)
        self.assertIn("export", err)


if __name__ == "__main__":
    unittest.main()
