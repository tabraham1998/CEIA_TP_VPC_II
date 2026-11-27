import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import mask_review  # noqa: E402


def candidates(per_class: int = 30, images_shared: int = 0) -> dict[int, list[dict]]:
    out = {}
    for cls, name in enumerate(mask_review.CLASSES):
        items = [{"split": "train", "image": f"{name}_{i}.jpg", "index": 0, "class": name} for i in range(per_class)]
        items += [{"split": "train", "image": f"{name}_0.jpg", "index": k + 1, "class": name}
                  for k in range(images_shared)]
        out[cls] = items
    return out


class SampleTests(unittest.TestCase):
    def test_estratificado_y_con_ids(self):
        sample = mask_review.draw_sample(candidates(), 20)
        self.assertEqual(len(sample), 120)
        for name in mask_review.CLASSES:
            self.assertEqual(sum(1 for s in sample if s["class"] == name), 20)
        self.assertEqual(len({s["id"] for s in sample}), 120)

    def test_reproducible(self):
        a = mask_review.draw_sample(candidates(), 20)
        b = mask_review.draw_sample(candidates(), 20)
        self.assertEqual(a, b)

    def test_una_mascara_por_imagen(self):
        sample = mask_review.draw_sample(candidates(per_class=25, images_shared=10), 20)
        keys = [(s["split"], s["image"]) for s in sample]
        self.assertEqual(len(keys), len(set(keys)))

    def test_falla_si_no_alcanzan(self):
        with self.assertRaises(ValueError):
            mask_review.draw_sample(candidates(per_class=5), 20)


class CropTests(unittest.TestCase):
    def test_recorte_dentro_de_la_imagen_y_cuadrado(self):
        left, top, right, bottom = mask_review.crop_box((0, 0, 10, 10), (416, 416))
        self.assertGreaterEqual(left, 0)
        self.assertGreaterEqual(top, 0)
        self.assertEqual(right - left, bottom - top)
        self.assertGreaterEqual(right - left, mask_review.CROP_MIN_SIDE)

    def test_caja_grande_no_pasa_de_la_imagen(self):
        left, top, right, bottom = mask_review.crop_box((0, 0, 416, 416), (416, 416))
        self.assertEqual((left, top, right, bottom), (0, 0, 416, 416))


if __name__ == "__main__":
    unittest.main()
