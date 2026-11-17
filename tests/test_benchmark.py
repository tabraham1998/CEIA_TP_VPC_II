"""Pruebas de src/benchmark.py. No cargan ultralytics ni torch: prueban la parte determinista del benchmark.

Correr desde la raíz del repo:  python -m unittest discover -s tests -v
"""
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import benchmark  # noqa: E402


class BenchmarkTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)


class SelectImagesTest(BenchmarkTestCase):
    def crear_imagenes(self, cuantas):
        for i in range(cuantas):
            (self.tmp / f"img{i:03d}.jpg").write_bytes(b"")

    def test_muestreo_reproducible(self):
        self.crear_imagenes(50)
        primera = benchmark.select_images(self.tmp, 10)
        segunda = benchmark.select_images(self.tmp, 10)
        self.assertEqual(primera, segunda)
        self.assertEqual(len(primera), 10)
        self.assertEqual(primera, sorted(primera))

    def test_devuelve_todas_si_no_alcanzan(self):
        self.crear_imagenes(5)
        self.assertEqual(len(benchmark.select_images(self.tmp, 100)), 5)

    def test_ignora_archivos_que_no_son_imagenes(self):
        self.crear_imagenes(3)
        (self.tmp / "labels.txt").write_text("no soy una imagen")
        (self.tmp / "data.yaml").write_text("tampoco")
        seleccion = benchmark.select_images(self.tmp, 100)
        self.assertEqual(len(seleccion), 3)
        self.assertTrue(all(p.suffix == ".jpg" for p in seleccion))

    def test_carpeta_sin_imagenes_falla_con_mensaje(self):
        with self.assertRaisesRegex(ValueError, "no hay imágenes"):
            benchmark.select_images(self.tmp, 10)


class PercentileTest(unittest.TestCase):
    def test_valores_conocidos(self):
        valores = [1.0, 2.0, 3.0, 4.0, 5.0]
        self.assertEqual(benchmark.percentile(valores, 0), 1.0)
        self.assertEqual(benchmark.percentile(valores, 50), 3.0)
        self.assertEqual(benchmark.percentile(valores, 100), 5.0)
        # Interpolación lineal, igual que numpy: p95 de [1..5] = 4.8.
        self.assertAlmostEqual(benchmark.percentile(valores, 95), 4.8)

    def test_no_depende_del_orden(self):
        self.assertAlmostEqual(benchmark.percentile([5.0, 1.0, 3.0, 2.0, 4.0], 95), 4.8)

    def test_lista_vacia_falla(self):
        with self.assertRaises(ValueError):
            benchmark.percentile([], 50)


class SummarizeTest(unittest.TestCase):
    def test_metricas_de_mediciones_conocidas(self):
        per_image = [
            {"preprocess": 1.0, "inference": 8.0, "postprocess": 1.0},   # total 10
            {"preprocess": 2.0, "inference": 16.0, "postprocess": 2.0},  # total 20
            {"preprocess": 3.0, "inference": 24.0, "postprocess": 3.0},  # total 30
        ]
        metrics = benchmark.summarize(per_image)
        self.assertEqual(metrics["latency_ms"], 20.0)
        self.assertEqual(metrics["n_images"], 3)
        self.assertAlmostEqual(metrics["fps"], 50.0)
        self.assertAlmostEqual(metrics["latency_mean_ms"], 20.0)
        self.assertAlmostEqual(metrics["latency_p95_ms"], 29.0)
        self.assertEqual(metrics["stages_ms"]["inference"], 16.0)

    def test_cumple_lo_que_exige_el_esquema_de_benchmark(self):
        metrics = benchmark.summarize([{"preprocess": 1.0, "inference": 5.0, "postprocess": 1.0}])
        self.assertGreater(metrics["latency_ms"], 0)
        self.assertGreater(metrics["fps"], 0)

    def test_sin_mediciones_falla(self):
        with self.assertRaises(ValueError):
            benchmark.summarize([])


class LoadConfigTest(BenchmarkTestCase):
    def test_lee_el_yaml(self):
        path = self.tmp / "bench.yaml"
        path.write_text("weights: yolo11s.pt\nn_images: 100\n", encoding="utf-8")
        config = benchmark.load_config(path)
        self.assertEqual(config["weights"], "yolo11s.pt")
        self.assertEqual(config["n_images"], 100)

    def test_yaml_que_no_es_objeto_falla(self):
        path = self.tmp / "malo.yaml"
        path.write_text("- una\n- lista\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "clave: valor"):
            benchmark.load_config(path)


if __name__ == "__main__":
    unittest.main()
