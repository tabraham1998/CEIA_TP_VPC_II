"""Tests de src/build_demo_video.py sin videos: encuadre, diapositiva y escenas de la demo."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import build_demo_video as bd  # noqa: E402


def test_fit_keeps_aspect_and_size():
    frame = np.full((732, 1280, 3), 255, dtype=np.uint8)  # 1280x732 no es 16:9
    out = bd.fit(frame, (893, 502))
    assert out.shape == (502, 893, 3)
    assert out[0, 0].tolist() == [30, 30, 30] and out[251, 446].tolist() == [255, 255, 255]


def test_slide_puts_each_video_in_its_tile():
    background = np.full((bd.CANVAS[1], bd.CANVAS[0], 3), 50, dtype=np.uint8)
    left = np.full((502, 893, 3), 100, dtype=np.uint8)
    right = np.full((502, 893, 3), 200, dtype=np.uint8)
    out = bd.slide(background, ["TITULO"], left, right)
    assert out.shape == (bd.CANVAS[1], bd.CANVAS[0], 3)
    (a, b, c, d), (e, f, g, h) = bd.TILES
    assert out[(b + d) // 2, (a + c) // 2].tolist() == [100, 100, 100]
    assert out[(f + h) // 2, (e + g) // 2].tolist() == [200, 200, 200]


def test_scenes_follow_tomas_demo_and_replace_the_single_product_scene():
    assert [s["kind"] for s in bd.SCENES] == ["tomas", "tiles", "tiles", "tiles"]
    assert bd.SCENES[1]["name"] == bd.REAL  # la cinta con un producto a la vez se reemplaza por el video real
    assert sum(s["dur"] for s in bd.SCENES) <= 120
    assert all(s["start"] >= 0 and s["dur"] > 0 and s["title"] for s in bd.SCENES)


def test_build_fails_clearly_without_videos(tmp_path):
    try:
        bd.build(tmp_path, tmp_path / "x.mp4")
    except FileNotFoundError as exc:
        assert "falta" in str(exc)
    else:
        raise AssertionError("debía fallar sin los videos anotados")


def test_background_asset_is_versioned_and_light():
    assert bd.BACKGROUND.is_file() and bd.BACKGROUND.stat().st_size < 5_000_000
