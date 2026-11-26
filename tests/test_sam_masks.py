"""Tests de src/sam_masks.py que no necesitan torch, SAM ni el dataset."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import sam_masks as sm  # noqa: E402


def test_read_yolo_boxes_converts_to_pixels(tmp_path):
    label = tmp_path / "a.txt"
    label.write_text("2 0.5 0.5 0.5 0.25\n\n0 0.25 0.25 0.5 0.5\n", encoding="utf-8")
    boxes, classes = sm.read_yolo_boxes(label, width=400, height=200)
    assert classes == [2, 0]
    assert boxes[0] == pytest.approx([100, 75, 300, 125])
    assert boxes[1] == pytest.approx([0, 0, 200, 100])


def test_read_yolo_boxes_rejects_polygons(tmp_path):
    label = tmp_path / "a.txt"
    label.write_text("0 0.1 0.1 0.2 0.1 0.2 0.2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="5 columnas"):
        sm.read_yolo_boxes(label, 100, 100)


BOX = [[0.1, 0.1, 0.5, 0.5]]


def test_polygon_rows_one_row_per_box_and_clipped():
    square = np.array([[0.1, 0.1], [0.5, 0.1], [0.5, 1.2]])
    rows, fallbacks = sm.polygon_rows([3], [square], BOX)
    assert rows == ["3 0.100000 0.100000 0.500000 0.100000 0.500000 1.000000"]
    assert fallbacks == 0


def test_polygon_rows_uses_box_when_mask_is_empty():
    rows, fallbacks = sm.polygon_rows([1], [np.zeros((0, 2))], BOX)
    assert rows == ["1 0.100000 0.100000 0.500000 0.100000 0.500000 0.500000 0.100000 0.500000"]
    assert fallbacks == 1


def test_polygon_rows_fails_on_count_mismatch():
    triangle = np.array([[0.1, 0.1], [0.5, 0.1], [0.5, 0.5]])
    assert sm.polygon_rows([0, 1], [triangle], BOX * 2) is None


def test_out_inside_repo_is_rejected():
    with pytest.raises(SystemExit):
        sm.main(["--out", str(sm.REPO_ROOT / "tmp-masks")])
