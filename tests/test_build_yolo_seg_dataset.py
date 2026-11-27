"""Pruebas de src/build_yolo_seg_dataset.py (T3.3) con un dataset sintético."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import build_yolo_seg_dataset as bs  # noqa: E402

GOOD = "0 0.2 0.2 0.6 0.2 0.6 0.6 0.4 0.7 0.2 0.6"          # buena: cubre casi toda su caja
TINY = "1 0.40 0.40 0.42 0.40 0.42 0.42 0.40 0.42"          # muy chica respecto de su caja
BOX_GOOD = "0 0.4 0.4 0.4 0.4"
BOX_BIG = "1 0.41 0.41 0.5 0.5"


def make(root: Path, split: str, name: str, boxes: list[str], masks: list[str] | None, masks_dir: Path) -> None:
    from PIL import Image

    (root / split / "images").mkdir(parents=True, exist_ok=True)
    (root / split / "labels").mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (100, 100)).save(root / split / "images" / f"{name}.jpg")
    (root / split / "labels" / f"{name}.txt").write_text("\n".join(boxes) + "\n")
    if masks is not None:
        (masks_dir / split / "labels").mkdir(parents=True, exist_ok=True)
        (masks_dir / split / "labels" / f"{name}.txt").write_text("\n".join(masks) + "\n")


class BuildTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.dataset, self.masks, self.dest = self.root / "ds", self.root / "masks", self.root / "out"
        make(self.dataset, "train", "ok", [BOX_GOOD], [GOOD], self.masks)
        make(self.dataset, "train", "mixta", [BOX_GOOD, BOX_BIG], [GOOD, TINY], self.masks)
        make(self.dataset, "train", "solo_mala", [BOX_BIG], [TINY], self.masks)
        make(self.dataset, "train", "sin_mascara", [BOX_GOOD], None, self.masks)
        make(self.dataset, "valid", "v", [BOX_GOOD], [GOOD], self.masks)
        make(self.dataset, "test", "t", [BOX_GOOD], [GOOD], self.masks)
        (self.masks / "failures.json").write_text("[]")

    def tearDown(self):
        self.tmp.cleanup()

    def test_excluye_mascaras_descartadas_y_cuenta(self):
        stats = bs.build(self.dataset, self.masks, self.dest)
        self.assertEqual(stats["masks_in"], 7)
        self.assertEqual(stats["masks_out"], 4)
        self.assertEqual(stats["masks_dropped"], 3)
        self.assertEqual(stats["images_dropped_no_masks"], 1)      # solo_mala
        self.assertEqual(stats["images_dropped_failure"], 1)       # sin_mascara
        self.assertEqual(stats["images_with_fewer_masks"], 1)      # mixta
        names = {p.stem for p in (self.dest / "train" / "labels").glob("*.txt")}
        self.assertEqual(names, {"ok", "mixta"})
        self.assertEqual(len((self.dest / "train" / "labels" / "mixta.txt").read_text().splitlines()), 1)

    def test_data_yaml_y_enlaces(self):
        bs.build(self.dataset, self.masks, self.dest)
        text = (self.dest / "data.yaml").read_text()
        self.assertIn("nc: 6", text)
        self.assertIn("train: train/images", text)
        self.assertTrue((self.dest / "train" / "images" / "ok.jpg").is_symlink())

    def test_es_idempotente_y_determinista(self):
        a = bs.build(self.dataset, self.masks, self.dest)
        first = (self.dest / "train" / "labels" / "ok.txt").read_text()
        b = bs.build(self.dataset, self.masks, self.dest)
        self.assertEqual(a, b)
        self.assertEqual(first, (self.dest / "train" / "labels" / "ok.txt").read_text())

    def test_verify_labels(self):
        bs.build(self.dataset, self.masks, self.dest)
        self.assertEqual(bs.verify_labels(self.dest), [])
        (self.dest / "train" / "labels" / "ok.txt").write_text("0 0.1 0.2 0.3\n")
        self.assertEqual(len(bs.verify_labels(self.dest)), 1)
        (self.dest / "train" / "labels" / "ok.txt").write_text("0 0.1 0.2 0.3 0.4 0.5 1.5\n")
        self.assertEqual(len(bs.verify_labels(self.dest)), 1)

    def test_conteos_por_clase_coinciden(self):
        stats = bs.build(self.dataset, self.masks, self.dest)
        self.assertEqual(sum(stats["masks_out_by_class"].values()), stats["masks_out"])
        json.dumps({k: dict(v) if hasattr(v, "items") else v for k, v in stats.items()})


if __name__ == "__main__":
    unittest.main()
