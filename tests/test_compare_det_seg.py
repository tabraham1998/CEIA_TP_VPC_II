"""Pruebas de src/compare_det_seg.py (T3.5): la tabla se arma solo desde los JSON."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import compare_det_seg as c  # noqa: E402


def scores(m50, m5095):
    return {"map50": m50, "map50_95": m5095, "per_class": {k: {"map50": m50, "map50_95": m5095} for k in c.CLASSES}}


def write(folder, name, metrics):
    (folder / f"{name}.json").write_text(json.dumps({"metrics": metrics}), encoding="utf-8")


class CollectTests(unittest.TestCase):
    def test_reune_cajas_mascaras_latencia_y_tamano(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            seg_test = {**scores(0.7, 0.5), "mask": scores(0.6, 0.4)}
            models = {"yolo11s": {"valid": scores(0.6, 0.4), "test": scores(0.6, 0.4), "params_m": 9.4, "weights_mb": 19.0},
                      "yolo11s-seg": {"valid": {**scores(0.7, 0.5), "mask": scores(0.6, 0.4)}, "test": seg_test,
                                      "params_m": 10.1, "weights_mb": 20.5}}
            write(d, c.RUN_ID, {"models": models})
            for name, ms in (("yolo11s", 20.0), ("yolo11s-seg", 27.0)):
                write(d, c.BENCH[name], {"latency_ms": ms, "latency_p95_ms": ms + 1, "fps": 1000 / ms,
                                         "stages_ms": {"postprocess": 1.0}})
            data = c.collect(d)
        self.assertEqual(data["yolo11s"]["mask_test"], None)
        self.assertAlmostEqual(data["yolo11s-seg"]["mask_test"]["map50_95"], 0.4)
        text = c.table(data)
        self.assertIn("| mAP50-95 de máscara, test | — | 0,400 |", text)
        self.assertIn("| Latencia mediana (ms) | 20,0 | 27,0 |", text)

    def test_f3_sin_dato(self):
        self.assertEqual(c.f3(None), "—")
        self.assertEqual(c.f3(0.5), "0,500")


if __name__ == "__main__":
    unittest.main()
