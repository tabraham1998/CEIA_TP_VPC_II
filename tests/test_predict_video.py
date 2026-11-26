"""Tests de src/predict_video.py sin modelo ni video: filtro de cajas, seguimiento y resolución de rutas."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import predict_video as pv  # noqa: E402


def det(x1, y1, x2, y2, cls=0, conf=0.9):
    return pv.Detection(np.array([x1, y1, x2, y2], dtype=float), cls, conf)


def test_iou_and_area():
    a = np.array([0, 0, 0.5, 0.5])
    assert pv.box_area(a) == 0.25
    assert pv.iou(a, a) == 1.0
    assert pv.iou(a, np.array([0.5, 0.5, 1, 1])) == 0.0


def test_filter_large_drops_full_frame_boxes():
    kept = pv.filter_large([det(0, 0, 1, 1), det(0.1, 0.1, 0.4, 0.4)], max_area=0.6)
    assert len(kept) == 1 and kept[0].box[2] == 0.4


def test_tracker_waits_min_hits_and_holds_lost_objects():
    tracker = pv.Tracker(min_hits=3, hold=2)
    assert tracker.update([det(0.1, 0.1, 0.3, 0.3)]) == []
    assert tracker.update([det(0.11, 0.1, 0.31, 0.3)]) == []
    shown = tracker.update([det(0.12, 0.1, 0.32, 0.3)])
    assert len(shown) == 1
    # El modelo lo pierde: se mantiene `hold` cuadros y después desaparece.
    assert len(tracker.update([])) == 1
    assert len(tracker.update([])) == 1
    assert tracker.update([]) == []


def test_tracker_class_is_majority_vote():
    tracker = pv.Tracker(min_hits=1)
    for cls, conf in [(5, 0.9), (2, 0.4), (5, 0.8)]:  # PLASTIC, GLASS, PLASTIC
        shown = tracker.update([det(0.1, 0.1, 0.3, 0.3, cls, conf)])
    assert shown[0].cls == 5


def test_tracker_keeps_separate_objects_apart():
    tracker = pv.Tracker(min_hits=1)
    shown = tracker.update([det(0.0, 0.0, 0.2, 0.2), det(0.6, 0.6, 0.9, 0.9)])
    assert len({t.track_id for t in shown}) == 2


def test_model_name_and_resolve_video(tmp_path):
    assert pv.model_name(Path("runs/E2/baseline-yolo11s/weights/best.pt")) == "baseline-yolo11s"
    assert pv.model_name(Path("weights/rtdetr-l-b50.pt")) == "rtdetr-l-b50"
    clip = tmp_path / "x.mp4"
    clip.write_bytes(b"")
    assert pv.resolve_video(str(clip)) == clip
    assert pv.resolve_video("propio-repasador-20261123").name == "propio-repasador-20261123.mp4"


def test_main_rejects_missing_video(capsys):
    assert pv.main(["--video", "no-existe.mp4", "--weights", "x.pt"]) == 1
    assert "download_video" in capsys.readouterr().err


def test_with_margin_keeps_size_and_centers_frame():
    frame = np.full((100, 200, 3), 255, dtype=np.uint8)
    out = pv.with_margin(frame, 200, 100, margin=0.1)
    assert out.shape == (100, 200, 3)
    assert (out[0, 0] == 30).all()  # borde
    assert (out[50, 100] == 255).all()  # centro: el video
    assert pv.with_margin(frame, 100, 50, margin=0).shape == (50, 100, 3)
