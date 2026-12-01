"""Tests de src/build_demo_video.py sin videos: encuadre, composición y escenas del guion."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import build_demo_video as bd  # noqa: E402


def test_fit_keeps_aspect_and_size():
    frame = np.full((732, 1280, 3), 255, dtype=np.uint8)  # 1280x732 no es 16:9
    out = bd.fit(frame, bd.TILE)
    assert out.shape == (bd.TILE[1], bd.TILE[0], 3)
    assert out[0, 0].tolist() == [30, 30, 30] and out[bd.TILE[1] // 2, bd.TILE[0] // 2].tolist() == [255, 255, 255]


def test_compose_has_canvas_size_and_both_tiles():
    left = np.full((540, 960, 3), 100, dtype=np.uint8)
    right = np.full((540, 960, 3), 200, dtype=np.uint8)
    out = bd.compose("Escena de prueba", left, right)
    assert out.shape == (bd.CANVAS[1], bd.CANVAS[0], 3)
    y = bd.HEADER + (bd.CANVAS[1] - bd.HEADER - bd.TILE[1]) // 2 + 100
    assert out[y, 100].tolist() == [100, 100, 100] and out[y, bd.CANVAS[0] - 100].tolist() == [200, 200, 200]


def test_scenes_fit_in_two_minutes_and_use_real_video():
    assert sum(s["dur"] for s in bd.SCENES) <= 120
    assert sum(1 for s in bd.SCENES if s["name"] == bd.REAL) == 2
    assert all(s["start"] >= 0 and s["dur"] > 0 for s in bd.SCENES)


def test_build_fails_clearly_without_videos(tmp_path):
    try:
        bd.build(tmp_path, tmp_path / "x.mp4")
    except FileNotFoundError as exc:
        assert "falta" in str(exc)
    else:
        raise AssertionError("debía fallar sin los videos anotados")
