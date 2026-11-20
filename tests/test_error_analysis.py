"""Pruebas de src/error_analysis.py con cajas sintéticas: no usan el dataset ni ultralytics."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import error_analysis as ea  # noqa: E402


def gt(*rows):  # (clase, x1, y1, x2, y2)
    return np.array(rows, dtype=float).reshape(-1, 5)


def pred(*rows):  # (clase, confianza, x1, y1, x2, y2)
    return np.array(rows, dtype=float).reshape(-1, 6)


A = (0.1, 0.1, 0.3, 0.3)
B = (0.6, 0.6, 0.9, 0.9)


class IouTest(unittest.TestCase):
    def test_cajas_iguales_y_disjuntas(self):
        a = np.array([A])
        self.assertAlmostEqual(ea.iou_matrix(a, a)[0, 0], 1.0)
        self.assertEqual(ea.iou_matrix(a, np.array([B]))[0, 0], 0.0)

    def test_vacio(self):
        self.assertEqual(ea.iou_matrix(np.zeros((0, 4)), np.array([A])).shape, (0, 1))

    def test_solapamiento_parcial(self):
        a, b = np.array([[0, 0, 0.2, 0.2]]), np.array([[0.1, 0, 0.3, 0.2]])
        self.assertAlmostEqual(ea.iou_matrix(a, b)[0, 0], 1 / 3)


class MatchTest(unittest.TestCase):
    def test_acierto(self):
        r = ea.match_image(gt((0, *A)), pred((0, 0.9, *A)), 0.25)
        self.assertEqual((r.pairs, r.fp, r.fn), ([(0, 0)], [], []))

    def test_confusion_es_fp_y_fn(self):
        r = ea.match_image(gt((0, *A)), pred((1, 0.9, *A)), 0.25)
        self.assertEqual((r.fp, r.fn), ([0], [0]))

    def test_deteccion_sin_etiqueta_es_fp(self):
        r = ea.match_image(gt((0, *A)), pred((0, 0.9, *A), (0, 0.8, *B)), 0.25)
        self.assertEqual((r.fp, r.fn), ([1], []))

    def test_etiqueta_sin_deteccion_es_fn(self):
        r = ea.match_image(gt((0, *A), (1, *B)), pred((0, 0.9, *A)), 0.25)
        self.assertEqual((r.fp, r.fn), ([], [1]))

    def test_umbral_de_confianza_descarta(self):
        r = ea.match_image(gt((0, *A)), pred((0, 0.2, *A)), 0.25)
        self.assertEqual((r.pairs, r.fp, r.fn), ([], [], [0]))

    def test_una_etiqueta_no_se_empareja_dos_veces(self):
        r = ea.match_image(gt((0, *A)), pred((0, 0.9, *A), (0, 0.8, *A)), 0.25)
        self.assertEqual(len(r.pairs), 1)
        self.assertEqual(r.fp, [1])

    def test_sin_nada(self):
        r = ea.match_image(gt(), pred(), 0.25)
        self.assertEqual((r.pairs, r.fp, r.fn), ([], [], []))


class ConfusionTest(unittest.TestCase):
    def test_matriz(self):
        gts = {"a": gt((0, *A), (1, *B)), "b": gt((2, *A))}
        preds = {"a": pred((0, 0.9, *A), (1, 0.9, 0.0, 0.0, 0.05, 0.05)), "b": pred((3, 0.9, *A))}
        m = ea.confusion_matrix(gts, preds, 0.25)
        n = len(ea.CLASSES)
        self.assertEqual(m[0, 0], 1)          # acierto
        self.assertEqual(m[1, n], 1)          # etiqueta de clase 1 sin detección
        self.assertEqual(m[n, 1], 1)          # detección de clase 1 sin etiqueta
        self.assertEqual(m[2, 3], 1)          # confusión 2 -> 3
        self.assertEqual(m.sum(), 4)

    def test_conteos_por_clase(self):
        gts = {"a": gt((0, *A), (0, *B))}
        preds = {"a": pred((0, 0.9, *A), (0, 0.9, 0.0, 0.0, 0.05, 0.05))}
        row = ea.per_class_counts(ea.confusion_matrix(gts, preds, 0.25))[0]
        self.assertEqual((row["etiquetas"], row["tp"], row["fp"], row["fn"]), (2, 1, 1, 1))
        self.assertAlmostEqual(row["precision"], 0.5)
        self.assertAlmostEqual(row["recall"], 0.5)


class PrCurveTest(unittest.TestCase):
    def test_detector_perfecto_da_ap_1(self):
        gts = {"a": gt((0, *A), (0, *B))}
        preds = {"a": pred((0, 0.9, *A), (0, 0.8, *B))}
        self.assertAlmostEqual(ea.pr_curve(gts, preds, 0)["ap50"], 1.0)

    def test_sin_detecciones_da_ap_0(self):
        self.assertEqual(ea.pr_curve({"a": gt((0, *A))}, {"a": pred()}, 0)["ap50"], 0.0)

    def test_clase_sin_etiquetas(self):
        self.assertEqual(ea.pr_curve({"a": gt((0, *A))}, {"a": pred((1, 0.9, *A))}, 1)["ap50"], 0.0)

    def test_un_fp_antes_del_acierto_baja_el_ap(self):
        gts = {"a": gt((0, *A))}
        preds = {"a": pred((0, 0.9, *B), (0, 0.5, *A))}
        self.assertAlmostEqual(ea.pr_curve(gts, preds, 0)["ap50"], 0.5)

    def test_ap_de_una_curva_simple(self):
        self.assertAlmostEqual(ea.average_precision(np.array([0.5, 1.0]), np.array([1.0, 1.0])), 1.0)


class BinsTest(unittest.TestCase):
    def test_tamano(self):
        side = lambda px: (0.0, 0.0, px / ea.IMAGE_SIZE, px / ea.IMAGE_SIZE)  # noqa: E731
        self.assertEqual(ea.size_bin(side(20)), "chico")
        self.assertEqual(ea.size_bin(side(60)), "mediano")
        self.assertEqual(ea.size_bin(side(200)), "grande")

    def test_densidad(self):
        self.assertEqual([ea.density_bin(n) for n in (1, 3, 4, 8, 9, 15, 16, 80)],
                         ["1-3", "1-3", "4-8", "4-8", "9-15", "9-15", "16+", "16+"])

    def test_recall_por_tamano(self):
        chico, grande = (0.1, 0.1, 0.15, 0.15), (0.3, 0.3, 0.8, 0.8)
        gts = {"a": gt((0, *chico), (0, *grande))}
        preds = {"a": pred((0, 0.9, *grande))}
        r = ea.recall_by(gts, preds, 0.25, "tamaño")
        self.assertEqual(r["chico"]["todas"], (0, 1))
        self.assertEqual(r["grande"]["BIODEGRADABLE"], (1, 1))

    def test_recall_y_precision_por_densidad(self):
        gts = {"a": gt((0, *A), (1, *B))}
        preds = {"a": pred((0, 0.9, *A), (2, 0.9, 0.0, 0.0, 0.05, 0.05))}
        self.assertEqual(ea.recall_by(gts, preds, 0.25, "densidad")["1-3"]["todas"], (1, 2))
        self.assertEqual(ea.precision_by_density(gts, preds, 0.25)["1-3"], (1, 2))


class WorstErrorsTest(unittest.TestCase):
    def test_ordena_fp_por_confianza_y_fn_por_area(self):
        small, big = (0.1, 0.1, 0.15, 0.15), (0.3, 0.3, 0.9, 0.9)
        gts = {"a": gt((0, *small), (0, *big))}
        preds = {"a": pred((1, 0.6, 0.0, 0.5, 0.1, 0.6), (1, 0.9, 0.5, 0.0, 0.6, 0.1))}
        w = ea.worst_errors(gts, preds, 0.25, k=10)
        self.assertEqual([round(e.score, 2) for e in w["fp"][1]], [0.9, 0.6])
        self.assertEqual(w["fn"][0][0].box, big)
        self.assertEqual(len(w["fn"][0]), 2)

    def test_limita_a_k_y_marca_la_confusion(self):
        gts = {"a": gt((2, *A))}
        preds = {"a": pred((3, 0.9, *A))}
        w = ea.worst_errors(gts, preds, 0.25, k=1)
        self.assertEqual(w["fp"][3][0].other_cls, 2)
        self.assertEqual(w["fn"][2][0].other_cls, 3)


class SummaryTest(unittest.TestCase):
    def test_umbral_f1_y_resumen_serializable(self):
        import json
        gts = {"a": gt((0, *A), (1, *B))}
        preds = {"a": pred((0, 0.9, *A), (1, 0.3, *B))}
        thr, scores = ea.best_f1_threshold(gts, preds, grid=(0.2, 0.5))
        self.assertEqual(thr, 0.2)
        self.assertGreater(scores[0.2], scores[0.5])
        s = ea.summarize(gts, preds, thr)
        json.dumps(s)
        self.assertEqual(s["n_labels"], 2)
        self.assertEqual(s["per_class"]["BIODEGRADABLE"]["tp"], 1)
        self.assertIsNone(s["median_label_area_px2"]["imagenes_16+"])  # sin imágenes densas
        self.assertIsNotNone(s["median_label_area_px2"]["resto"])


class ReadLabelsTest(unittest.TestCase):
    def test_lee_etiquetas_yolo(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "x.txt"
            f.write_text("2 0.5 0.5 0.2 0.4\n\n1 0.1 0.1 0.1 0.1\n")
            g = ea.read_labels(f)
        self.assertEqual(g.shape, (2, 5))
        np.testing.assert_allclose(g[0], [2, 0.4, 0.3, 0.6, 0.7])

    def test_archivo_inexistente(self):
        self.assertEqual(ea.read_labels(Path("/no/existe.txt")).shape, (0, 5))


if __name__ == "__main__":
    unittest.main()
