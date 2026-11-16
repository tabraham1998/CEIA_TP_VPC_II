"""Pruebas de src/utils/log_run.py. Escriben en carpetas temporales: nunca tocan results/ ni data/ del repo.

Correr desde la raíz del repo:  python -m unittest discover -s tests -v
"""
import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from utils import log_run as lr  # noqa: E402

FAKE_HW = {"platform": "test-os", "machine": "arm64", "processor": None, "python": "3.11.0", "device": "cpu", "torch": None}
PER_CLASS = {c: {"map50": 0.7, "map50_95": 0.5} for c in lr.CLASSES}
TRAIN_KW = dict(
    model={"name": "yolo11n", "task": "detect", "weights_url": None},
    hyperparams={"epochs": 1, "imgsz": 416},
    metrics={"map50": 0.71, "map50_95": 0.52, "per_class": PER_CLASS},
)


class LogRunTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.results = self.tmp / "results"
        self.splits = self.tmp / "splits.json"
        self.splits.write_text('{"train": ["a.jpg"], "valid": ["b.jpg"], "test": ["c.jpg"]}')
        # hardware_info importaría torch: se reemplaza para que las pruebas sean rápidas y deterministas.
        patcher = mock.patch.object(lr, "hardware_info", return_value=dict(FAKE_HW))
        patcher.start()
        self.addCleanup(patcher.stop)

    def log(self, epic="E2", kind="train", **kwargs):
        kwargs.setdefault("results_dir", self.results)
        kwargs.setdefault("splits_path", self.splits)
        return lr.log_run(epic, kind, **kwargs)


class CorridaDeEjemploTest(LogRunTestCase):
    def test_corrida_de_ejemplo_cumple_el_esquema(self):
        path = self.log(run_id="baseline-yolo11n", config="configs/baseline.yaml", **TRAIN_KW)
        self.assertEqual(path, self.results / "E2" / "baseline-yolo11n.json")
        record = json.loads(path.read_text())
        self.assertEqual(lr.validate_run(record), [])
        self.assertEqual(lr.validate_file(path), [])
        self.assertEqual(record["seed"], 42)
        self.assertEqual(record["hardware"]["device"], "cpu")
        self.assertTrue(record["split_hash"].startswith("sha256:"))
        self.assertTrue(record["git"]["commit"])

    def test_split_hash_cambia_si_cambia_el_manifiesto(self):
        before = lr.split_hash(self.splits)
        self.splits.write_text('{"train": ["otra.jpg"], "valid": [], "test": []}')
        self.assertNotEqual(before, lr.split_hash(self.splits))
        self.assertIsNone(lr.split_hash(self.tmp / "no-existe.json"))

    def test_run_id_por_defecto_es_valido(self):
        path = self.log(**TRAIN_KW)
        self.assertTrue(path.stem.startswith("yolo11n-"))
        self.assertEqual(lr.validate_file(path), [])

    def test_hardware_se_puede_pisar(self):
        path = self.log(run_id="colab", hardware={"device": "cuda:Tesla T4"}, **TRAIN_KW)
        self.assertEqual(json.loads(path.read_text())["hardware"]["device"], "cuda:Tesla T4")

    def test_analisis_no_requiere_modelo_ni_split(self):
        path = self.log(epic="E1", kind="analysis", run_id="eda", metrics={"instancias": {"GLASS": 120}},
                        splits_path=self.tmp / "no-existe.json")
        self.assertEqual(lr.validate_file(path), [])

    def test_benchmark_con_latencia(self):
        path = self.log(kind="benchmark", run_id="lat", model={"name": "yolo11n", "task": "detect", "weights_url": None},
                        metrics={"latency_ms": 12.5, "fps": 80.0})
        self.assertEqual(lr.validate_file(path), [])

    def test_corrida_fallida_se_registra_sin_metricas(self):
        path = self.log(run_id="oom", status="failed", notes="sin memoria en la GPU",
                        model=TRAIN_KW["model"], hyperparams=TRAIN_KW["hyperparams"])
        self.assertEqual(lr.validate_file(path), [])

    def test_no_pisa_una_corrida_existente(self):
        self.log(run_id="dup", **TRAIN_KW)
        with self.assertRaises(FileExistsError):
            self.log(run_id="dup", **TRAIN_KW)
        self.log(run_id="dup", overwrite=True, **TRAIN_KW)


class CampoFaltanteTest(LogRunTestCase):
    def assert_schema_error(self, fragment, **kwargs):
        with self.assertRaises(lr.RunSchemaError) as ctx:
            self.log(**kwargs)
        self.assertIn(fragment, str(ctx.exception))
        self.assertFalse((self.results / "E2").exists(), "no tiene que escribir nada si el registro es inválido")
        return ctx.exception

    def test_falta_map(self):
        metrics = {"map50_95": 0.5, "per_class": PER_CLASS}
        self.assert_schema_error("falta metrics.map50", **{**TRAIN_KW, "metrics": metrics})

    def test_falta_una_clase(self):
        per_class = {c: v for c, v in PER_CLASS.items() if c != "GLASS"}
        metrics = {**TRAIN_KW["metrics"], "per_class": per_class}
        self.assert_schema_error("faltan las clases ['GLASS']", **{**TRAIN_KW, "metrics": metrics})

    def test_falta_modelo(self):
        self.assert_schema_error("necesita model", hyperparams={"epochs": 1}, metrics=TRAIN_KW["metrics"])

    def test_falta_hyperparams(self):
        self.assert_schema_error("necesita hyperparams", model=TRAIN_KW["model"], metrics=TRAIN_KW["metrics"])

    def test_falta_weights_url(self):
        model = {"name": "yolo11n", "task": "detect"}
        self.assert_schema_error("falta model.weights_url", **{**TRAIN_KW, "model": model})

    def test_train_sin_split(self):
        self.assert_schema_error("necesita split_hash", splits_path=self.tmp / "no-existe.json", **TRAIN_KW)

    def test_benchmark_sin_latencia(self):
        self.assert_schema_error("necesita metrics.latency_ms", kind="benchmark",
                                 model=TRAIN_KW["model"], metrics={"fps": 10.0})

    def test_semilla_distinta_de_42(self):
        self.assert_schema_error("seed tiene que ser 42", seed=7, **TRAIN_KW)

    def test_map_fuera_de_rango(self):
        metrics = {**TRAIN_KW["metrics"], "map50": 71.0}
        self.assert_schema_error("entre 0 y 1", **{**TRAIN_KW, "metrics": metrics})

    def test_epica_y_tipo_invalidos(self):
        with self.assertRaises(lr.RunSchemaError) as ctx:
            self.log(epic="E9", kind="magia", **TRAIN_KW)
        self.assertIn("epic tiene que ser", str(ctx.exception))
        self.assertIn("kind tiene que ser", str(ctx.exception))

    def test_lista_todos_los_problemas_juntos(self):
        err = self.assert_schema_error("falta metrics.map50", kind="eval", metrics={})
        self.assertGreaterEqual(len(err.problems), 4)


class SnapshotTest(LogRunTestCase):
    def test_snapshot_valido(self):
        path = lr.log_snapshot("E1", runs=["results/E1/eda.json"], metrics={"imagenes": 10464}, results_dir=self.results)
        self.assertEqual(path, self.results / "snapshots" / "epica-01.json")
        self.assertEqual(lr.validate_file(path), [])

    def test_snapshot_con_runs_invalidos(self):
        with self.assertRaises(lr.RunSchemaError) as ctx:
            lr.log_snapshot("E1", runs=[""], metrics={}, results_dir=self.results)
        self.assertIn("runs tiene que ser", str(ctx.exception))


class ValidateFileTest(LogRunTestCase):
    def test_detecta_carpeta_y_nombre_inconsistentes(self):
        path = self.log(run_id="a", **TRAIN_KW)
        moved = self.results / "E3" / "b.json"
        moved.parent.mkdir()
        shutil.move(path, moved)
        problems = lr.validate_file(moved)
        self.assertTrue(any("results/E3/" in p for p in problems))
        self.assertTrue(any("run_id es 'a'" in p for p in problems))

    def test_json_roto(self):
        bad = self.tmp / "E2" / "roto.json"
        bad.parent.mkdir()
        bad.write_text("{no es json")
        self.assertTrue(lr.validate_file(bad)[0].startswith("no se puede leer"))

    def test_cli_valida_una_carpeta(self):
        self.log(run_id="ok", **TRAIN_KW)
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            self.assertEqual(lr.main(["--validate", str(self.results)]), 0)
        self.assertIn("1/1", out.getvalue())

        (self.results / "E2" / "malo.json").write_text('{"schema_version": 1}')
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            self.assertEqual(lr.main(["--validate", str(self.results)]), 1)
        self.assertIn("malo.json", err.getvalue())


if __name__ == "__main__":
    unittest.main()
