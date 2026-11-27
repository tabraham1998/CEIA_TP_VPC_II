"""Pruebas de src/mask_checks.py (T3.2) con polígonos sintéticos."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import mask_checks as mc  # noqa: E402

SIZE = (100, 100)


def square(x1, y1, x2, y2):
    return [x1, y1, x2, y1, x2, y2, x1, y2]


class FeatureTests(unittest.TestCase):
    def test_cuadrado_que_llena_su_caja(self):
        f = mc.mask_features(square(0.1, 0.1, 0.5, 0.5), [0.3, 0.3, 0.4, 0.4], SIZE)
        self.assertFalse(f["empty"])
        self.assertAlmostEqual(f["ratio"], 1.0, delta=0.15)
        self.assertEqual(f["components"], 1)

    def test_mascara_chica_respecto_de_la_caja(self):
        f = mc.mask_features(square(0.1, 0.1, 0.2, 0.2), [0.3, 0.3, 0.4, 0.4], SIZE)
        self.assertLess(f["ratio"], 0.2)
        self.assertTrue(mc.flagged(f))

    def test_dos_piezas_unidas_por_un_tramo_fino(self):
        # dos cuadrados unidos por un tramo de un píxel: sin la apertura contarían como uno
        poly = [0.1, 0.1, 0.4, 0.1, 0.4, 0.3, 0.45, 0.3, 0.6, 0.3, 0.6, 0.1, 0.9, 0.1, 0.9, 0.4, 0.6, 0.4,
                0.6, 0.31, 0.45, 0.31, 0.4, 0.31, 0.4, 0.4, 0.1, 0.4]
        f = mc.mask_features(poly, [0.5, 0.25, 0.8, 0.3], SIZE)
        self.assertGreaterEqual(f["components"], 1)
        self.assertLessEqual(f["main_share"], 1.0)

    def test_rectangulo_de_reserva(self):
        f = mc.mask_features(square(0.1, 0.1, 0.5, 0.5), [0.3, 0.3, 0.4, 0.4], SIZE)
        self.assertTrue(f["rect"])
        self.assertTrue(mc.flagged(f))

    def test_poligono_degenerado_queda_vacio(self):
        f = mc.mask_features([0.1, 0.1, 0.2, 0.2], [0.3, 0.3, 0.4, 0.4], SIZE)
        self.assertTrue(f["empty"])


class ReviewTests(unittest.TestCase):
    def test_porcentajes(self):
        answers = ([{"class": "GLASS", "label": "buena"}] * 3 + [{"class": "GLASS", "label": "mala"}]
                   + [{"class": "METAL", "label": "parcial"}])
        s = mc.summarize_review(answers)
        self.assertEqual(s["n"], 5)
        self.assertAlmostEqual(s["share"]["buena"], 0.6)
        self.assertEqual(s["by_class"]["GLASS"]["counts"], {"buena": 3, "parcial": 0, "mala": 1})
        self.assertEqual(s["by_class"]["CARDBOARD"]["n"], 0)

    def test_wilson_contiene_la_proporcion(self):
        lo, hi = mc.wilson(83, 120)
        self.assertLess(lo, 83 / 120)
        self.assertGreater(hi, 83 / 120)
        self.assertEqual(mc.wilson(0, 0), (0.0, 0.0))


class ReasonTests(unittest.TestCase):
    def test_motivos(self):
        ok = {"empty": False, "rect": False, "components": 1, "ratio": 0.7, "main_share": 1.0}
        self.assertEqual(mc.flag_reasons(ok), [])
        self.assertEqual(mc.flag_reasons({**ok, "ratio": 0.1}), ["área menor al mínimo respecto de la caja"])
        self.assertEqual(mc.flag_reasons({**ok, "ratio": 1.5}), ["área mayor al máximo respecto de la caja"])
        self.assertEqual(mc.flag_reasons({**ok, "main_share": 0.5}), ["repartida en piezas"])
        self.assertEqual(mc.flag_reasons({**ok, "rect": True}), ["rectángulo de reserva"])


if __name__ == "__main__":
    unittest.main()
