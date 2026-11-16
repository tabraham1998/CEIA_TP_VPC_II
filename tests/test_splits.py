"""Pruebas de src/make_splits.py y src/build_yolo_split.py. Usan datasets sintéticos chicos, sin el dataset real.

Correr desde la raíz del repo:  python -m unittest discover -s tests -v
"""
import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import build_yolo_split as by  # noqa: E402
import make_splits as ms  # noqa: E402


def make_image(path: Path, seed: int, transform=None) -> np.ndarray:
    """Imagen RGB de 96x96 con bloques aleatorios: distintas semillas dan imágenes bien distintas."""
    from PIL import Image

    rng = np.random.default_rng(seed)
    small = rng.integers(0, 256, size=(6, 6, 3), dtype=np.uint8)
    arr = np.kron(small, np.ones((16, 16, 1), dtype=np.uint8))
    if transform is not None:
        arr = np.ascontiguousarray(transform(arr))
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)
    return arr


def make_dataset(root: Path, n_per_class: int = 10, dup_of: dict | None = None) -> Path:
    """Dataset YOLO sintético: cada imagen tiene una o dos clases. `dup_of` = {nombre: (semilla, transformación)}."""
    k = 0
    for split in ms.SOURCE_SPLITS:
        for cls in range(len(ms.CLASSES)):
            for i in range(n_per_class // 3 + 1):
                name = f"{split}_{cls}_{i}"
                seed, transform = (dup_of or {}).get(name, (1000 + k, None))
                make_image(root / split / "images" / f"{name}.jpg", seed, transform)
                classes = {cls, (cls + 1) % len(ms.CLASSES)} if i % 3 == 0 else {cls}
                label = "".join(f"{c} 0.5 0.5 0.2 0.2\n" for c in sorted(classes) for _ in range(40))
                (root / split / "labels").mkdir(parents=True, exist_ok=True)
                (root / split / "labels" / f"{name}.txt").write_text(label)
                k += 1
    return root


class TmpCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)


class HashTest(TmpCase):
    def test_dct_ortonormal(self):
        d = ms._dct_matrix(ms.HASH_IMG)
        np.testing.assert_allclose(d @ d.T, np.eye(ms.HASH_IMG), atol=1e-10)

    def test_hash_invariante_a_rotaciones_y_volteos(self):
        base = make_image(self.tmp / "a.jpg", 1)
        gray = ms.image_to_gray(self.tmp / "a.jpg")
        hashes = ms.dihedral_hashes(gray)
        for transform in (lambda a: np.rot90(a, 1), lambda a: a[:, ::-1], lambda a: np.rot90(a[::-1], 1)):
            make_image(self.tmp / "b.jpg", 1, transform)
            other = ms.dihedral_hashes(ms.image_to_gray(self.tmp / "b.jpg"))[0]
            self.assertLessEqual(int(np.bitwise_count(hashes ^ other).min()), 2)
        self.assertEqual(base.shape, (96, 96, 3))

    def test_ncc_reconoce_la_misma_imagen_rotada(self):
        make_image(self.tmp / "a.jpg", 1)
        make_image(self.tmp / "b.jpg", 1, lambda a: np.rot90(a, 3))
        make_image(self.tmp / "c.jpg", 2)
        a, b, c = (ms.image_to_thumb(self.tmp / f"{n}.jpg") for n in "abc")
        self.assertGreater(ms.max_dihedral_ncc(a, b), 0.98)
        self.assertLess(ms.max_dihedral_ncc(a, c), 0.9)

    def test_grupos_por_componentes_conexas(self):
        h = np.zeros((4, 8), dtype=np.uint64)
        h[:, 0] = [0b0, 0b1, 0b11, (1 << 40) - 1]  # 0-1 a distancia 1, 1-2 a distancia 1, 3 lejos de todos
        h[:, 1:] = h[:, :1]
        self.assertEqual(ms.near_duplicate_groups(h, 1), [[0, 1, 2], [3]])
        self.assertEqual(ms.near_duplicate_groups(h, 1, verify=lambda i, j: (i, j) != (1, 2)), [[0, 1], [2], [3]])


class StratificationTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.labels = [Counter({int(c): 1 for c in rng.choice(6, size=rng.integers(1, 3), replace=False)}) for _ in range(600)]
        self.sizes = [1] * 600

    def test_determinista(self):
        a = ms.iterative_stratification(self.labels, self.sizes, seed=42)
        b = ms.iterative_stratification(self.labels, self.sizes, seed=42)
        self.assertEqual(a, b)
        self.assertNotEqual(a, ms.iterative_stratification(self.labels, self.sizes, seed=7))

    def test_respeta_proporciones_por_clase(self):
        assignment = ms.iterative_stratification(self.labels, self.sizes)
        for cls in range(6):
            total = sum(1 for lab in self.labels if cls in lab)
            for split, ratio in ms.RATIOS.items():
                n = sum(1 for lab, s in zip(self.labels, assignment) if cls in lab and s == split)
                self.assertAlmostEqual(n / total, ratio, delta=0.03)

    def test_un_grupo_va_entero_a_una_particion(self):
        assignment = ms.iterative_stratification([Counter({0: 5}), Counter({1: 1})] * 20, [5, 1] * 20)
        self.assertEqual(len(assignment), 40)
        self.assertTrue(set(assignment) <= set(ms.RATIOS))


class ManifestTest(TmpCase):
    def test_manifiesto_reproducible_y_sin_fuga_de_duplicados(self):
        # test_0_0 es la misma imagen que train_0_1, rotada: tienen que caer en la misma partición.
        src = make_dataset(self.tmp / "raw", dup_of={"test_0_0": (1001, lambda a: np.rot90(a, 1))})
        m1 = ms.build_manifest(src)
        m2 = ms.build_manifest(src)
        self.assertEqual(ms.dumps(m1), ms.dumps(m2))
        self.assertIn(["test_0_0.jpg", "train_0_1.jpg"], m1["near_duplicate_groups"])
        where = {n: s for s, names in m1["splits"].items() for n in names}
        self.assertEqual(where["test_0_0.jpg"], where["train_0_1.jpg"])
        self.assertEqual(len(where), sum(len(v) for v in m1["splits"].values()))

    def test_check_detecta_manifiesto_distinto(self):
        src = make_dataset(self.tmp / "raw")
        out = self.tmp / "splits.json"
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            ms.main(["--source", str(src), "--out", str(out)])
            out.write_text(out.read_text().replace('"seed": 42', '"seed": 43'))
            self.assertEqual(ms.main(["--source", str(src), "--out", str(out), "--check"]), 1)

    def test_criterio_de_aceptacion(self):
        ok = {s: {"images": int(r * 1000), "instances_per_class": {c: 200 for c in ms.CLASSES}} for s, r in ms.RATIOS.items()}
        self.assertEqual(ms.check_criteria(ok), [])
        bad = json.loads(json.dumps(ok))
        bad["test"]["instances_per_class"]["GLASS"] = 0
        bad["train"]["images"] = 900
        problems = ms.check_criteria(bad)
        self.assertTrue(any("GLASS tiene 0" in p for p in problems))
        self.assertTrue(any(p.startswith("train:") and "± 2 %" in p for p in problems))


class BuildYoloTest(TmpCase):
    def setUp(self):
        super().setUp()
        self.src = make_dataset(self.tmp / "raw", n_per_class=3)
        self.manifest = ms.build_manifest(self.src)

    def test_arma_carpetas_y_data_yaml(self):
        for copy in (False, True):
            dest = self.tmp / ("copy" if copy else "link")
            counts = by.build(self.manifest, self.src, dest, copy=copy)
            for split, names in self.manifest["splits"].items():
                self.assertEqual(counts[split], len(names))
                self.assertEqual(sorted(p.name for p in (dest / split / "images").iterdir()), names)
                self.assertEqual(len(list((dest / split / "labels").iterdir())), len(names))
                self.assertEqual((dest / split / "images" / names[0]).is_symlink(), not copy)
            yaml_text = (dest / "data.yaml").read_text()
            self.assertIn("val: valid/images", yaml_text)
            self.assertIn('"PLASTIC"', yaml_text)

    def test_idempotente(self):
        dest = self.tmp / "out"
        by.build(self.manifest, self.src, dest)
        (dest / "basura.txt").write_text("x")
        by.build(self.manifest, self.src, dest)
        self.assertFalse((dest / "basura.txt").exists())

    def test_falla_si_falta_una_imagen(self):
        bad = json.loads(json.dumps(self.manifest))
        bad["splits"]["test"].append("no-existe.jpg")
        with self.assertRaises(ValueError) as ctx:
            by.build(bad, self.src, self.tmp / "out")
        self.assertIn("no-existe.jpg", str(ctx.exception))
        self.assertFalse((self.tmp / "out").exists())

    def test_falla_si_una_imagen_esta_en_dos_particiones(self):
        bad = json.loads(json.dumps(self.manifest))
        bad["splits"]["test"].append(bad["splits"]["train"][0])
        problems = by.check_manifest(bad, by.index_source(self.src))
        self.assertTrue(any("está en train y en test" in p for p in problems))


if __name__ == "__main__":
    unittest.main()
