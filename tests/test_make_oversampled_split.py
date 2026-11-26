"""Pruebas de src/make_oversampled_split.py (T2.4). No usan el dataset real."""
import contextlib
import io
import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import make_oversampled_split as mo  # noqa: E402


class FactorsTest(unittest.TestCase):
    def test_la_clase_mas_frecuente_no_se_repite(self):
        f = mo.class_repeat_factors([900, 50, 50])
        self.assertEqual(f[0], 1.0)
        self.assertGreater(f[1], 1.0)

    def test_valor_conocido(self):
        # t = 1/3, f = 0,05 -> sqrt(0,3333 / 0,05) = 2,582
        self.assertAlmostEqual(mo.class_repeat_factors([900, 50, 50])[1], 2.5820, places=3)

    def test_clases_parejas_no_cambian(self):
        self.assertEqual(mo.class_repeat_factors([10, 10, 10, 10]), [1.0] * 4)

    def test_clase_sin_instancias(self):
        self.assertEqual(mo.class_repeat_factors([10, 0])[1], 1.0)

    def test_target_explicito(self):
        self.assertEqual(mo.class_repeat_factors([50, 50], target=0.1), [1.0, 1.0])

    def test_imagen_toma_el_factor_de_su_clase_mas_rara(self):
        self.assertEqual(mo.image_repeat_factor([0, 0, 2], [1.0, 1.5, 2.0]), 2.0)
        self.assertEqual(mo.image_repeat_factor([], [1.0, 1.5]), 1.0)


class ListTest(unittest.TestCase):
    def test_copias_enteras_y_fraccionarias(self):
        rng = random.Random(0)
        self.assertEqual(mo.copies(1.0, rng), 1)
        self.assertEqual(mo.copies(2.0, rng), 2)
        draws = [mo.copies(1.5, random.Random(i)) for i in range(2000)]
        self.assertTrue(set(draws) <= {1, 2})
        self.assertAlmostEqual(sum(draws) / len(draws), 1.5, delta=0.05)

    def test_lista_determinista_y_ordenada(self):
        images = {"b.jpg": [1], "a.jpg": [0, 0], "c.jpg": [1, 2]}
        factors = [1.0, 1.5, 2.2]
        first = mo.build_list(images, factors)
        self.assertEqual(first, mo.build_list(images, factors))
        self.assertEqual(first, sorted(first))
        self.assertEqual(first.count("a.jpg"), 1)
        self.assertGreaterEqual(first.count("c.jpg"), 2)

    def test_el_sobremuestreo_baja_el_peso_de_la_clase_dominante(self):
        images = {f"d{i}.jpg": [0] * 10 for i in range(10)} | {f"r{i}.jpg": [1] for i in range(10)}
        factors = mo.class_repeat_factors([100, 10])
        before = mo.instance_share(images, sorted(images))
        after = mo.instance_share(images, mo.build_list(images, factors))
        self.assertLess(after[0], before[0])


class MainTest(unittest.TestCase):
    def test_sin_split_devuelve_1(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(mo.main(["--source", d, "--dest", d + "/out"]), 1)

    def test_escribe_train_txt_y_data_yaml(self):
        import yaml
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "ds"
            (src / "train/images").mkdir(parents=True)
            (src / "train/labels").mkdir(parents=True)
            for i in range(10):
                (src / "train/images" / f"d{i}.jpg").write_bytes(b"x")
                (src / "train/labels" / f"d{i}.txt").write_text("0 0.5 0.5 0.1 0.1\n" * 10)
            for i in range(10):
                (src / "train/images" / f"r{i}.jpg").write_bytes(b"x")
                (src / "train/labels" / f"r{i}.txt").write_text("1 0.5 0.5 0.1 0.1\n")
            dest = Path(d) / "out"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(mo.main(["--source", str(src), "--dest", str(dest)]), 0)
            lines = (dest / "train.txt").read_text().split()
            self.assertGreater(len(lines), 20)  # las imágenes de la clase rara se repiten
            cfg = yaml.safe_load((dest / "data.yaml").read_text())
            self.assertEqual(cfg["train"], str(dest.resolve() / "train.txt"))
            self.assertTrue(cfg["val"].endswith("valid/images"))
            self.assertEqual(cfg["nc"], 6)


if __name__ == "__main__":
    unittest.main()
